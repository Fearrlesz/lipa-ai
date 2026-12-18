# -*- coding: utf-8 -*-
"""
Сравнение ответов Qwen2.5-1.5B-Instruct без адаптера и с LoRA-адаптером (4-bit, ~1.2 ГБ VRAM).

Запуск:
    python infer.py
    python infer.py --prompt "Привет! Как дела?" --prompt "Что такое Python?"
    python infer.py --max-new-tokens 256 --do-sample
"""

import os

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ["USE_HUB_KERNELS"] = "0"
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import argparse
import sys

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_ADAPTER = os.path.join(BASE_DIR, "my_lora_adapter")

DEFAULT_PROMPTS = [
    "Привет! Как дела?",
    "Что такое список в Python?",
    "Как установить пакет через pip?",
    "Расскажи коротко, что такое Git.",
    "Сколько будет 2 + 2 * 2?",
    "Придумай один короткий совет для начинающего программиста.",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Сравнение ответов базовой модели и LoRA-адаптера")
    parser.add_argument("--adapter", default=DEFAULT_ADAPTER, help="Путь к папке с LoRA-адаптером")
    parser.add_argument("--prompt", action="append", default=None,
                        help="Свой промпт (можно указывать несколько раз)")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--do-sample", action="store_true",
                        help="Сэмплирование (temperature=0.7, top_p=0.9). По умолчанию жадная генерация")
    return parser.parse_args()


@torch.no_grad()
def generate(model, tokenizer, prompt: str, max_new_tokens: int, do_sample: bool) -> str:
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    gen_kwargs = dict(
        max_new_tokens=max_new_tokens,
        do_sample=do_sample,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
        use_cache=True,
    )
    if do_sample:
        gen_kwargs.update(temperature=0.7, top_p=0.9)
    out = model.generate(**inputs, **gen_kwargs)
    new_tokens = out[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def main() -> None:
    args = parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA недоступна: torch.cuda.is_available() == False")
    if not os.path.isdir(args.adapter):
        raise SystemExit(f"Папка адаптера не найдена: {args.adapter}\nСначала запустите train.py")

    prompts = args.prompt if args.prompt else DEFAULT_PROMPTS

    print(f"torch {torch.__version__} | GPU: {torch.cuda.get_device_name(0)}")
    print(f"Модель: {MODEL_ID} (4-bit) | Адаптер: {args.adapter}")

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
    model = PeftModel.from_pretrained(base, args.adapter)
    model.eval()

    for i, prompt in enumerate(prompts, 1):
        print("\n" + "=" * 80)
        print(f"[{i}/{len(prompts)}] Промпт: {prompt}")
        print("-" * 80)

        with model.disable_adapter():
            base_answer = generate(model, tokenizer, prompt, args.max_new_tokens, args.do_sample)
        print("БЕЗ адаптера:")
        print(base_answer)

        adapted_answer = generate(model, tokenizer, prompt, args.max_new_tokens, args.do_sample)
        print("\nС адаптером:")
        print(adapted_answer)

        allocated = torch.cuda.memory_allocated() / 1024**3
        reserved = torch.cuda.memory_reserved() / 1024**3
        print(f"\n[VRAM: allocated {allocated:.2f} ГБ, reserved {reserved:.2f} ГБ]")

    print("\n" + "=" * 80)
    print("Готово.")


if __name__ == "__main__":
    main()
