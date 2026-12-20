"""Build LOCAL instruction-only and optional legacy-mixed corpora, without training."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

from build_instruction_sft import (
    ROOT, MODEL_ID, load_prompt_bank, read_examples, render_records,
    dialogue_token_count,
)

LOCAL = ROOT / "data/instruction_data"
SFT = ROOT / "data/processed/sft"
# Keep each source's original group_key. Known overlapping texts must share a split.
FAMILIES = {
    "scenarios/in_yan_chernovik_clean": "work/in_yan",
    "scenarios/in_yan_redaktsiya_scena_1_clean": "work/in_yan",
    "scenarios/in_yan_redaktsiya_scena_2_clean": "work/in_yan",
    "music_reviews/skrytyi_podtekst_aquafina_clean": "work/heavy_metal_aquafina",
    "music_reviews/tainyi_smysl_clean": "work/heavy_metal_aquafina",
}


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")


def get_family(row: dict) -> str:
    return FAMILIES.get(row["group_key"], row["group_key"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", default=MODEL_ID, help="Модель или папка сохранённого токенизатора.")
    parser.add_argument("--training-template", type=Path, help="Опциональный точный training template TRL для офлайн-проверки.")
    parser.add_argument("--render-seed", type=int, default=42)
    parser.add_argument("--split-seed", type=int, default=677)
    parser.add_argument("--eval-count", type=int, default=6)
    parser.add_argument("--max-length", type=int, default=768)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.max_length <= 0 or args.eval_count <= 0:
        parser.error("Длина и число val-групп должны быть положительными.")
    files = [LOCAL / "examples.jsonl", LOCAL / "sft.jsonl"]
    for name in ("instruction", "instruction_plus_style"):
        files.extend(SFT / f"{name}_{kind}.jsonl" for kind in ("checked", "train", "val"))
    if not args.overwrite and any(p.exists() for p in files):
        parser.error("Выходные файлы существуют. Для пересборки укажите --overwrite.")

    bank = load_prompt_bank(ROOT / "instruction_data/prompts.json")
    base = read_examples(ROOT / "instruction_data/examples.jsonl", bank)
    new = read_examples(LOCAL / "new_examples.jsonl", bank)
    legacy = read_jsonl(SFT / "all.jsonl")
    legacy_public = {}
    for row in legacy:
        key = row["group_key"]
        if key in legacy_public and legacy_public[key] != row["public"]:
            raise ValueError(f"Несогласованная публичность: {key}")
        legacy_public[key] = row["public"]
    for row in new:
        key = row["group_key"]
        if key not in legacy_public or row.get("public") is not legacy_public[key]:
            raise ValueError(f"Неизвестная группа или несогласованная публичность: {row['id']}")
    examples = base + new
    if len({r["id"] for r in examples}) != len(examples):
        raise ValueError("Повтор ID в объединённом наборе примеров.")
    for row in examples:
        row["split_group_key"] = get_family(row)
    records = render_records(examples, bank, args.render_seed, "mixed")

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    if args.training_template:
        template = args.training_template.read_text(encoding="utf-8")
    else:
        from trl.chat_template_utils import get_training_chat_template
        template = get_training_chat_template(tokenizer, require_prefix_preservation=False)
    for row in records:
        row["total_tokens"] = dialogue_token_count(
            row["messages"], tokenizer, template, args.max_length, row["id"]
        )
    for row in legacy:
        row["id"] = f"legacy-style/{row['group_key']}/{row['chunk_index']}"
        row["task"] = "legacy_style"
        row["split_group_key"] = get_family(row)
        row["total_tokens"] = dialogue_token_count(
            row["messages"], tokenizer, template, args.max_length, row["id"]
        )

    combined = records + legacy
    if len({r["id"] for r in combined}) != len(combined):
        raise ValueError("Повтор ID в итоговом наборе.")
    if len({r["split_group_key"] for r in records}) <= args.eval_count:
        raise ValueError("Для выбранного количества val-групп недостаточно групп.")
    if {r["split_group_key"] for r in legacy} - {r["split_group_key"] for r in records}:
        raise ValueError("Сначала подготовьте инструкционные пары для всех групп старого корпуса, чтобы разбиения совпали.")
    write_jsonl(LOCAL / "examples.jsonl", examples)
    write_jsonl(LOCAL / "sft.jsonl", records)
    for name, dataset in (("instruction", records), ("instruction_plus_style", combined)):
        checked = SFT / f"{name}_checked.jsonl"
        train = SFT / f"{name}_train.jsonl"
        val = SFT / f"{name}_val.jsonl"
        write_jsonl(checked, dataset)
        subprocess.run([
            sys.executable, str(ROOT / "scripts/split_dataset.py"),
            "--input", str(checked), "--train-out", str(train), "--eval-out", str(val),
            "--group-key", "split_group_key", "--eval-count", str(args.eval_count),
            "--seed", str(args.split_seed), "--overwrite",
        ], check=True)
        tr, va = read_jsonl(train), read_jsonl(val)
        assert not ({r["group_key"] for r in tr} & {r["group_key"] for r in va})
        assert not ({r["split_group_key"] for r in tr} & {r["split_group_key"] for r in va})
        assert len(tr) + len(va) == len(dataset)
    print(f"Новых пар: {len(new)}; инструкционных: {len(records)}; с legacy: {len(combined)}.")
    print("Новые задачи:", dict(Counter(r["task"] for r in new)))
    print("Обучение не запускалось.")


if __name__ == "__main__":
    main()
