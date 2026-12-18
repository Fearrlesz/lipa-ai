# -*- coding: utf-8 -*-
"""
Интерактивный чат с Qwen2.5-1.5B-Instruct + LoRA-адаптером (4-bit, RTX 3050 6 ГБ).

Запуск:
    .\.venv\Scripts\python.exe -X utf8 chat.py
    .\.venv\Scripts\python.exe -X utf8 chat.py --adapter adapters\baseline_v1
    .\.venv\Scripts\python.exe -X utf8 chat.py --max-new-tokens 192 --temperature 0.7 --top-p 0.9
    .\.venv\Scripts\python.exe -X utf8 chat.py --greedy

Команды внутри чата:
    /clear, /reset  — очистить историю диалога
    /help           — подсказка
    /exit, /quit    — выход (также EOF / Ctrl+C)

История хранится только в памяти процесса и не записывается на диск.
"""

import os

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ["USE_HUB_KERNELS"] = "0"
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

import argparse
import sys

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import torch
from peft import PeftModel
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TextStreamer,
)

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_ADAPTER = os.path.join(BASE_DIR, "adapters", "baseline_v1")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Интерактивный чат с Qwen2.5-1.5B-Instruct + LoRA (4-bit)"
    )
    parser.add_argument(
        "--adapter",
        default=DEFAULT_ADAPTER,
        help="Путь к папке с LoRA-адаптером (по умолчанию adapters\\baseline_v1)",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=192,
        help="Сколько токенов максимум генерировать за ответ (по умолчанию 192)",
    )
    parser.add_argument(
        "--max-context-tokens",
        type=int,
        default=2048,
        help="Лимит контекста в токенах; старые пары сообщений обрезаются (по умолчанию 2048)",
    )
    parser.add_argument("--temperature", type=float, default=0.7,
                        help="Temperature при сэмплировании (по умолчанию 0.7)")
    parser.add_argument("--top-p", type=float, default=0.9,
                        help="Top-p при сэмплировании (по умолчанию 0.9)")
    parser.add_argument("--greedy", action="store_true",
                        help="Жадная генерация вместо сэмплирования")
    parser.add_argument("--no-stream", action="store_true",
                        help="Не печатать ответ по токенам, а вывести целиком")
    parser.add_argument("--system", default=None,
                        help="Необязательный system-промпт")
    return parser.parse_args()


def load_model(adapter_path: str):
    if not os.path.isdir(adapter_path):
        raise SystemExit(
            f"Папка адаптера не найдена: {adapter_path}\n"
            "Укажите другой путь через --adapter или сначала обучите адаптер."
        )

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    base = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        quantization_config=bnb_config,
        device_map={"": 0},
        dtype=torch.float16,
        trust_remote_code=True,
        use_kernels=False,
    )
    base.eval()
    model = PeftModel.from_pretrained(base, adapter_path)
    model.eval()
    model.config.use_cache = True
    return model, tokenizer


def build_prompt(history: list[dict], system_prompt: str | None) -> list[dict]:
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.extend(history)
    return messages


def tokenize_prompt(messages: list[dict], tokenizer):
    rendered = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    return tokenizer(rendered, return_tensors="pt", add_special_tokens=False)


def prepare_inputs(
    history: list[dict],
    user_text: str,
    system_prompt: str | None,
    tokenizer,
    max_context_tokens: int,
):
    """Готовит вход, при необходимости удаляя самые старые пары сообщений."""
    working_history = list(history)
    trimmed = False
    while True:
        messages = build_prompt(
            working_history + [{"role": "user", "content": user_text}],
            system_prompt,
        )
        inputs = tokenize_prompt(messages, tokenizer)
        total_tokens = int(inputs["input_ids"].shape[1])
        if total_tokens <= max_context_tokens:
            return working_history, inputs, trimmed, total_tokens
        if len(working_history) < 2:
            return None, None, trimmed, total_tokens
        # удаляем самую старую пару user+assistant; system-промпт остаётся
        working_history = working_history[2:]
        trimmed = True


@torch.no_grad()
def generate_reply(
    model,
    tokenizer,
    inputs,
    args: argparse.Namespace,
    stream: bool,
) -> str:
    inputs = inputs.to(model.device)
    prompt_len = inputs["input_ids"].shape[1]
    streamer = None
    if stream:
        streamer = TextStreamer(
            tokenizer,
            skip_prompt=True,
            skip_special_tokens=True,
        )

    gen_kwargs = dict(
        max_new_tokens=args.max_new_tokens,
        do_sample=not args.greedy,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
        use_cache=True,
    )
    if not args.greedy:
        gen_kwargs.update(temperature=args.temperature, top_p=args.top_p)
    if streamer is not None:
        gen_kwargs["streamer"] = streamer

    out = model.generate(**inputs, **gen_kwargs)
    return tokenizer.decode(
        out[0][prompt_len:], skip_special_tokens=True
    ).strip()


def print_help() -> None:
    print("Команды:")
    print("  /clear или /reset — очистить историю диалога")
    print("  /help             — эта подсказка")
    print("  /exit или /quit   — выйти из чата")
    print()


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise SystemExit(
            "CUDA недоступна: torch.cuda.is_available() == False.\n"
            "Проверьте nvidia-smi и драйвер."
        )

    adapter_path = os.path.abspath(args.adapter)
    print(f"Модель: {MODEL_ID} (4-bit) | адаптер: {adapter_path}")
    print("Загрузка модели (обычно 20–40 секунд)...", flush=True)
    model, tokenizer = load_model(adapter_path)
    print("Готово. Пишите сообщение; /help — команды, /exit — выход.")
    if not args.greedy:
        print(f"Режим: сэмплирование (temperature={args.temperature}, top_p={args.top_p})")
    else:
        print("Режим: жадная генерация")
    print(f"Ответ: до {args.max_new_tokens} токенов | контекст: до {args.max_context_tokens} токенов")
    print()

    history: list[dict] = []
    while True:
        try:
            user_text = input("Ты: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user_text:
            continue
        lowered = user_text.lower()
        if lowered in {"/exit", "/quit", "выход", "exit", "quit"}:
            break
        if lowered in {"/clear", "/reset", "/очистить"}:
            history.clear()
            print("История очищена.")
            print()
            continue
        if lowered in {"/help", "/помощь"}:
            print_help()
            continue

        prepared_history, inputs, trimmed, total_tokens = prepare_inputs(
            history,
            user_text,
            args.system,
            tokenizer,
            args.max_context_tokens,
        )
        if inputs is None:
            print(
                f"Сообщение слишком длинное для контекста "
                f"({total_tokens} ток. > {args.max_context_tokens}). "
                "Сократите его или увеличьте --max-context-tokens."
            )
            print()
            continue
        if trimmed:
            history = prepared_history
            print("(старые сообщения обрезаны, чтобы уложиться в лимит контекста)")

        stream = not args.no_stream
        if stream:
            print("Лепесток: ", end="", flush=True)
            try:
                reply = generate_reply(model, tokenizer, inputs, args, stream=True)
                print()
            except RuntimeError as exc:
                print()
                torch.cuda.empty_cache()
                print(f"Ошибка генерации (возможно, не хватило VRAM): {exc}")
                print("Попробуйте уменьшить --max-new-tokens или --max-context-tokens.")
                print()
                continue
        else:
            try:
                reply = generate_reply(model, tokenizer, inputs, args, stream=False)
            except RuntimeError as exc:
                torch.cuda.empty_cache()
                print(f"Ошибка генерации (возможно, не хватило VRAM): {exc}")
                print("Попробуйте уменьшить --max-new-tokens или --max-context-tokens.")
                print()
                continue
            print("Лепесток:", reply)

        if reply:
            history.append({"role": "user", "content": user_text})
            history.append({"role": "assistant", "content": reply})
        else:
            print("(пустой ответ; попробуйте ещё раз)")
        print()

    print("Чат завершён.")


if __name__ == "__main__":
    main()
