# -*- coding: utf-8 -*-
"""
QLoRA-дообучение Qwen2.5-1.5B-Instruct под 6 ГБ VRAM (Windows, RTX 3050 Laptop).

Запуск:
    python train.py                    # полный прогон: 1 эпоха по data.jsonl
    python train.py --max-steps 1      # сухой прогон (1 шаг оптимизатора)
    python train.py --epochs 3         # несколько эпох
    python train.py --max-length 512   # если 768 не хватает по VRAM
    python train.py --data-file data_train.jsonl --eval-file data_val.jsonl \
        --epochs 3 --eval-steps 20 --save-steps 20
    python train.py --resume-from-checkpoint my_lora_adapter/checkpoint-40

По умолчанию max_length=768. Каждый шаг печатается в консоль (loss, grad_norm, VRAM, время)
и пишется в train_metrics.jsonl. При наличии --eval-file включаются валидация, чекпоинты,
выбор лучшего адаптера по eval_loss и (опционально) ранняя остановка.
Loss считается только по токенам ответа ассистента: инструкция пользователя и служебные
токены chat template замаскированы (-100) через assistant_only_loss=True (TRL).
Во втором окне можно запустить monitor.ps1 — живые метрики + загрузка GPU.
"""

import os

# Должно быть выставлено ДО импорта torch.
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
# transformers 5.x по умолчанию пытается подгрузить liger-kernels с HF Hub (нужен triton,
# которого нет на Windows). Отключаем hub-kernels.
os.environ["USE_HUB_KERNELS"] = "0"

import argparse
import dataclasses
import hashlib
import inspect
import json
import sys
import time

# Windows: при перенаправлении вывода (лог в файл) консольная кодировка может быть cp1252.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import torch
from datasets import load_dataset
from peft import LoraConfig, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    EarlyStoppingCallback,
    TrainerCallback,
)
from trl import SFTConfig, SFTTrainer
from trl.chat_template_utils import get_training_chat_template

from scripts.build_instruction_sft import dialogue_token_count

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(BASE_DIR, "data.jsonl")
DEFAULT_OUTPUT_DIR = os.path.join(BASE_DIR, "my_lora_adapter")
DEFAULT_MAX_LENGTH = 768


class LiveMetricsCallback(TrainerCallback):
    """Печатает метрики по шагам в консоль и дописывает JSONL для monitor.ps1."""

    def __init__(self, metrics_file: str, resume: bool = False):
        self.metrics_file = metrics_file
        self.resume = resume
        self._start_time = None
        self._last_time = None
        try:
            os.makedirs(os.path.dirname(os.path.abspath(metrics_file)), exist_ok=True)
        except Exception:
            pass

    def _append(self, rec: dict) -> None:
        try:
            with open(self.metrics_file, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        except Exception as exc:
            print(f"[metrics] ошибка записи: {exc}", flush=True)

    def on_train_begin(self, args, state, control, **kwargs):
        if not state.is_world_process_zero:
            return
        self._start_time = time.monotonic()
        self._last_time = self._start_time
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        if self.resume:
            self._append({"event": "resume", "step": int(state.global_step)})
            return
        try:
            with open(self.metrics_file, "w", encoding="utf-8"):
                pass
        except Exception as exc:
            print(f"[metrics] не удалось открыть {self.metrics_file}: {exc}", flush=True)

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not state.is_world_process_zero or not logs:
            return
        is_eval = "eval_loss" in logs
        if not is_eval and "loss" not in logs:
            return
        now = time.monotonic()
        elapsed = now - (self._start_time or now)
        step_time = now - self._last_time if self._last_time is not None else elapsed
        self._last_time = now

        try:
            free, total = torch.cuda.mem_get_info()
            vram_used_gb = round((total - free) / 1024**3, 2)
        except Exception:
            vram_used_gb = None
        vram_alloc_gb = round(torch.cuda.memory_allocated() / 1024**3, 2)
        vram_peak_gb = round(torch.cuda.max_memory_allocated() / 1024**3, 2)

        loss = logs.get("loss", logs.get("eval_loss"))
        rec = {
            "phase": "eval" if is_eval else "train",
            "step": int(state.global_step),
            "total_steps": int(state.max_steps) if state.max_steps and state.max_steps > 0 else None,
            "epoch": round(float(state.epoch), 3) if state.epoch is not None else None,
            "loss": round(float(loss), 4) if loss is not None else None,
            "eval_loss": round(float(logs["eval_loss"]), 4) if logs.get("eval_loss") is not None else None,
            "eval_token_accuracy": round(float(logs["eval_mean_token_accuracy"]), 4)
            if logs.get("eval_mean_token_accuracy") is not None
            else None,
            "grad_norm": round(float(logs["grad_norm"]), 4) if logs.get("grad_norm") is not None else None,
            "lr": float(logs["learning_rate"]) if logs.get("learning_rate") is not None else None,
            "token_accuracy": round(float(logs["mean_token_accuracy"]), 4)
            if logs.get("mean_token_accuracy") is not None
            else None,
            "num_tokens": int(logs["num_tokens"]) if logs.get("num_tokens") is not None else None,
            "vram_alloc_gb": vram_alloc_gb,
            "vram_peak_gb": vram_peak_gb,
            "vram_used_gb": vram_used_gb,
            "step_time_sec": round(step_time, 2),
            "elapsed_sec": round(elapsed, 1),
        }
        total_steps = rec["total_steps"] or "?"
        if is_eval:
            print(
                f"[eval step {rec['step']}/{total_steps}] eval_loss={rec['eval_loss']} "
                f"eval_tok_acc={rec['eval_token_accuracy']} | VRAM alloc={rec['vram_alloc_gb']}GB "
                f"peak={rec['vram_peak_gb']}GB used={rec['vram_used_gb']}GB | "
                f"elapsed={rec['elapsed_sec']}s",
                flush=True,
            )
        else:
            print(
                f"[step {rec['step']}/{total_steps}] loss={rec['loss']} grad_norm={rec['grad_norm']} "
                f"lr={rec['lr']} tok_acc={rec['token_accuracy']} | VRAM alloc={rec['vram_alloc_gb']}GB "
                f"peak={rec['vram_peak_gb']}GB used={rec['vram_used_gb']}GB | "
                f"step_time={rec['step_time_sec']}s elapsed={rec['elapsed_sec']}s",
                flush=True,
            )
        self._append(rec)

    def on_save(self, args, state, control, **kwargs):
        if not state.is_world_process_zero:
            return
        rec = {
            "event": "checkpoint",
            "step": int(state.global_step),
            "epoch": round(float(state.epoch), 3) if state.epoch is not None else None,
            "checkpoint": f"checkpoint-{int(state.global_step)}",
        }
        print(
            f"[checkpoint] сохранён checkpoint-{int(state.global_step)} (epoch={rec['epoch']})",
            flush=True,
        )
        self._append(rec)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="4-bit QLoRA fine-tuning for Qwen2.5-1.5B-Instruct")
    parser.add_argument("--model-id", default=MODEL_ID,
                        help="Базовая модель (по умолчанию Qwen/Qwen2.5-1.5B-Instruct)")
    parser.add_argument("--model-revision", default=None,
                        help="Тег, ветка или commit базовой модели и токенизатора")
    parser.add_argument("--data-file", default=DATA_FILE,
                        help="JSONL с обучающими примерами в формате messages")
    parser.add_argument("--eval-file", default=None,
                        help="JSONL с валидационными примерами; включает eval и чекпоинты")
    parser.add_argument("--max-steps", type=int, default=-1,
                        help="Ограничить число шагов оптимизатора (для сухого прогона: 1)")
    parser.add_argument("--max-length", type=int, default=DEFAULT_MAX_LENGTH,
                        help="Максимальная длина последовательности (по умолчанию 768; при OOM — 512/384/256)")
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR,
                        help="Куда сохранить LoRA-адаптер и чекпоинты")
    parser.add_argument("--epochs", type=int, default=1,
                        help="Число эпох обучения (по умолчанию 1)")
    parser.add_argument("--eval-steps", type=int, default=0,
                        help="Валидация каждые N шагов; 0 = раз в эпоху")
    parser.add_argument("--save-steps", type=int, default=0,
                        help="Чекпоинт каждые N шагов; 0 = как eval_steps или раз в эпоху")
    parser.add_argument("--save-total-limit", type=int, default=3,
                        help="Сколько чекпоинтов хранить (по умолчанию 3)")
    parser.add_argument("--early-stopping-patience", type=int, default=0,
                        help="Ранняя остановка после N проверок без улучшения; 0 = выключено")
    parser.add_argument("--resume-from-checkpoint", default=None,
                        help="Путь к checkpoint-N для продолжения обучения")
    parser.add_argument("--seed", type=int, default=42,
                        help="Seed для воспроизводимости")
    parser.add_argument("--metrics-file", default=os.path.join(BASE_DIR, "train_metrics.jsonl"),
                        help="Файл с метриками по шагам (JSONL) для monitor.ps1")
    args = parser.parse_args()
    if args.max_length < 1:
        parser.error("--max-length должен быть положительным")
    if args.eval_steps < 0 or args.save_steps < 0:
        parser.error("--eval-steps и --save-steps не могут быть отрицательными")
    if args.eval_file and args.eval_steps and args.save_steps and args.save_steps % args.eval_steps:
        parser.error("--save-steps должен быть кратен --eval-steps при выборе лучшего чекпоинта")
    return args


def load_messages_dataset(path: str, split_name: str, tokenizer, template: str, max_length: int):
    """Загружает JSONL с messages, сохраняя диалоги для assistant-only лосса."""
    if not os.path.isfile(path):
        raise SystemExit(f"Файл {split_name} не найден: {path}")
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    raw = load_dataset("json", data_files=path, split="train")
    if "messages" not in raw.column_names:
        raise SystemExit(
            f"В файле {split_name} нет поля 'messages': нужен формат messages "
            "для расчёта лосса только по ответам ассистента."
        )
    dataset = raw.remove_columns([c for c in raw.column_names if c != "messages"])
    if not len(dataset):
        raise SystemExit(f"Датасет {split_name} пуст: {path}")
    max_tokens = 0
    for number, example in enumerate(dataset, 1):
        try:
            count = dialogue_token_count(
                example["messages"], tokenizer, template, max_length, f"{split_name} {path}, запись {number}"
            )
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
        max_tokens = max(max_tokens, count)
    print(f"{split_name}: {len(dataset)} примеров ({path}), максимум {max_tokens} токенов", flush=True)
    return dataset, digest.hexdigest()


def main() -> None:
    args = parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA недоступна: проверьте nvidia-smi и сборку PyTorch с CUDA.")

    print(f"torch {torch.__version__} | CUDA {torch.version.cuda} | GPU: {torch.cuda.get_device_name(0)}")
    free, total = torch.cuda.mem_get_info()
    print(f"VRAM: свободно {free / 1024**3:.2f} ГБ из {total / 1024**3:.2f} ГБ")

    # --- Токенизатор ---
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_id, revision=args.model_revision, trust_remote_code=True
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    # Проверяем полные диалоги до загрузки весов и обрезки в TRL.
    template = get_training_chat_template(tokenizer, require_prefix_preservation=False)
    dataset, data_sha256 = load_messages_dataset(
        args.data_file, "train", tokenizer, template, args.max_length
    )
    eval_dataset = None
    eval_sha256 = None
    if args.eval_file:
        eval_dataset, eval_sha256 = load_messages_dataset(
            args.eval_file, "eval", tokenizer, template, args.max_length
        )

    # --- 4-bit квантизация ---
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )

    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        revision=args.model_revision,
        quantization_config=bnb_config,
        device_map={"": 0},
        dtype=torch.float16,
        trust_remote_code=True,
        use_kernels=False,
    )
    resolved_revision = getattr(model.config, "_commit_hash", None) or args.model_revision
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model.config.use_cache = False

    # --- LoRA ---
    lora_config = LoraConfig(
        revision=resolved_revision,
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
    )

    eval_enabled = eval_dataset is not None
    if eval_enabled:
        if args.eval_steps > 0 or args.save_steps > 0:
            eval_strategy = "steps"
            save_strategy = "steps"
            eval_steps = args.eval_steps or args.save_steps
            save_steps = args.save_steps or eval_steps
        else:
            eval_strategy = "epoch"
            save_strategy = "epoch"
            eval_steps = None
            save_steps = None
        print(
            f"Валидация включена: eval_strategy={eval_strategy}, save_strategy={save_strategy}, "
            f"save_total_limit={args.save_total_limit}"
            + (f", eval_steps={eval_steps}, save_steps={save_steps}" if eval_steps else "")
            + (
                f", early_stopping_patience={args.early_stopping_patience}"
                if args.early_stopping_patience > 0
                else ""
            ),
            flush=True,
        )
    else:
        eval_strategy = "no"
        save_strategy = "steps" if args.save_steps else "no"
        eval_steps = None
        save_steps = args.save_steps or None

    # --- Аргументы обучения (совместимость с разными версиями TRL) ---
    fields = {f.name for f in dataclasses.fields(SFTConfig)}
    cfg = dict(
        output_dir=args.output_dir,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        optim="paged_adamw_8bit",
        num_train_epochs=args.epochs,
        learning_rate=2e-4,
        lr_scheduler_type="constant",
        warmup_steps=0,
        max_grad_norm=0.3,
        logging_steps=1,
        save_strategy=save_strategy,
        report_to="none",
        fp16=True,
        bf16=False,
        use_cache=False,
        dataset_text_field="text",
        packing=False,
        seed=args.seed,
        data_seed=args.seed,
    )
    if save_steps is not None:
        cfg["save_steps"] = save_steps
        cfg["save_total_limit"] = args.save_total_limit
    if eval_enabled:
        cfg.update(
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            greater_is_better=False,
            save_total_limit=args.save_total_limit,
            per_device_eval_batch_size=1,
            prediction_loss_only=True,
        )
        if "eval_strategy" in fields:
            cfg["eval_strategy"] = eval_strategy
        elif "evaluation_strategy" in fields:
            cfg["evaluation_strategy"] = eval_strategy
        if eval_strategy == "steps":
            cfg["eval_steps"] = eval_steps
    # В transformers 5.x gradient_checkpointing переименован в activation_checkpointing.
    if "activation_checkpointing" in fields:
        cfg["activation_checkpointing"] = True
        if "activation_checkpointing_kwargs" in fields:
            cfg["activation_checkpointing_kwargs"] = {"use_reentrant": False}
    else:
        cfg["gradient_checkpointing"] = True
        cfg["gradient_checkpointing_kwargs"] = {"use_reentrant": False}
    if "max_length" in fields:
        cfg["max_length"] = args.max_length
    elif "max_seq_length" in fields:
        cfg["max_seq_length"] = args.max_length
    if "assistant_only_loss" not in fields:
        raise SystemExit(
            "Установленная версия TRL не поддерживает SFTConfig.assistant_only_loss; "
            "нужна версия TRL с assistant_only_loss для расчёта лосса только по ответам."
        )
    cfg["assistant_only_loss"] = True
    if args.max_steps > 0:
        cfg["max_steps"] = args.max_steps
    cfg = {k: v for k, v in cfg.items() if k in fields}

    training_args = SFTConfig(**cfg)
    print(
        "Лосс: только по токенам ответа ассистента (assistant_only_loss=True); "
        "инструкция/промпт и служебные токены шаблона замаскированы (-100).",
        flush=True,
    )

    trainer_kwargs = dict(
        model=model,
        args=training_args,
        train_dataset=dataset,
        peft_config=lora_config,
        callbacks=[LiveMetricsCallback(args.metrics_file, resume=args.resume_from_checkpoint is not None)],
    )
    if eval_dataset is not None:
        trainer_kwargs["eval_dataset"] = eval_dataset
    if eval_enabled and args.early_stopping_patience > 0:
        trainer_kwargs["callbacks"].append(
            EarlyStoppingCallback(early_stopping_patience=args.early_stopping_patience)
        )
    trainer_params = inspect.signature(SFTTrainer.__init__).parameters
    if "processing_class" in trainer_params:
        trainer_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in trainer_params:
        trainer_kwargs["tokenizer"] = tokenizer

    trainer = SFTTrainer(**trainer_kwargs)

    print("Старт обучения...", flush=True)
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)

    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

    eval_metrics = None
    if eval_enabled:
        print("Финальная валидация...", flush=True)
        eval_metrics = trainer.evaluate()
        print(
            f"eval_loss={eval_metrics.get('eval_loss')} "
            f"eval_tok_acc={eval_metrics.get('eval_mean_token_accuracy')}",
            flush=True,
        )
        with open(os.path.join(args.output_dir, "eval_metrics.json"), "w", encoding="utf-8") as fh:
            json.dump(eval_metrics, fh, ensure_ascii=False, indent=2, default=str)

    summary = {
        "model_id": args.model_id,
        "model_revision": resolved_revision,
        "data_file": args.data_file,
        "data_sha256": data_sha256,
        "eval_file": args.eval_file,
        "eval_sha256": eval_sha256,
        "metrics_file": args.metrics_file,
        "training_args": training_args.to_dict(),
        "max_length": args.max_length,
        "epochs": args.epochs,
        "seed": args.seed,
        "output_dir": args.output_dir,
        "train_examples": len(dataset),
        "eval_examples": len(eval_dataset) if eval_dataset is not None else 0,
        "eval_enabled": eval_enabled,
        "assistant_only_loss": True,
        "early_stopping_patience": args.early_stopping_patience,
        "resume_from_checkpoint": args.resume_from_checkpoint,
        "best_checkpoint": getattr(trainer.state, "best_model_checkpoint", None),
        "eval_metrics": eval_metrics,
        "log_history": trainer.state.log_history,
    }
    with open(os.path.join(args.output_dir, "training_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2, default=str)
    print(f"Готово. Адаптер, чекпоинты и сводка сохранены в: {args.output_dir}")


if __name__ == "__main__":
    main()
