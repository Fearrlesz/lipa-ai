# -*- coding: utf-8 -*-
"""
Упаковка нарезанных фрагментов (data/processed/chunks/**/*.jsonl) в обучающие
messages-примеры для train.py:

    {"messages": [{"role": "user", "content": "<инструкция>"},
                  {"role": "assistant", "content": "<фрагмент>"}], ...}

Скрипт:
- читает JSONL-фрагменты из файла или папки (рекурсивно);
- подставляет инструкцию (можно использовать {title});
- проверяет длину примера после chat template токенизатором Qwen
  (по умолчанию <= --max-total-tokens 768);
- пишет JSONL для --data-file / --eval-file и поле group_key для
  разбиения train/val по целым документам (scripts/split_dataset.py --group-key group_key);
- печатает только статистику, содержимое текстов не выводит.

Пример:
    python scripts/chunks_to_sft.py \
        --input data/processed/chunks/reviews \
        --output data/processed/sft/reviews.jsonl
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path, PureWindowsPath

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_INPUT = BASE_DIR / "data" / "processed" / "chunks"
DEFAULT_OUTPUT = BASE_DIR / "data" / "processed" / "sft" / "dataset.jsonl"
DEFAULT_INSTRUCTION = "Напиши фрагмент текста в стиле проекта «Липа»."
DEFAULT_MAX_TOTAL_TOKENS = 768
DEFAULT_MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
MANIFEST_NAME = ".chunks-manifest.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert token-limited text chunks into chat messages JSONL"
    )
    parser.add_argument("--input", default=str(DEFAULT_INPUT),
                        help="Файл или папка с JSONL-фрагментами (по умолчанию data/processed/chunks)")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT),
                        help="Выходной JSONL с messages (по умолчанию data/processed/sft/dataset.jsonl)")
    parser.add_argument("--instruction", default=DEFAULT_INSTRUCTION,
                        help="Инструкция пользователя; можно использовать {title}")
    parser.add_argument("--system-prompt", default=None,
                        help="Необязательное system-сообщение (учитывается в лимите токенов)")
    parser.add_argument("--max-total-tokens", type=int, default=DEFAULT_MAX_TOTAL_TOKENS,
                        help="Максимум токенов одного примера после chat template (по умолчанию 768)")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID,
                        help="Токенизатор какой модели использовать")
    parser.add_argument("--public-only", action="store_true",
                        help="Включить только фрагменты с явным public: true")
    parser.add_argument("--overwrite", action="store_true",
                        help="Разрешить перезапись выходного файла")
    return parser.parse_args()


def collect_jsonl_files(input_path: Path) -> list[Path]:
    single_file = input_path.is_file()
    if not single_file and not input_path.is_dir():
        raise SystemExit(f"Входной путь не найден: {input_path}")
    directory = input_path.parent if single_file else input_path
    for root in (directory, *directory.parents):
        manifest = root / MANIFEST_NAME
        if not manifest.is_file():
            continue
        try:
            entries = json.loads(manifest.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise SystemExit(f"Не удалось прочитать список фрагментов {manifest}: {exc}") from exc
        if not isinstance(entries, list) or not all(isinstance(entry, str) for entry in entries):
            raise SystemExit(f"Некорректный список фрагментов: {manifest}")
        active = []
        for entry in entries:
            path = (root / entry).resolve()
            if not path.is_relative_to(root) or path.suffix != ".jsonl":
                raise SystemExit(f"Некорректный путь фрагмента в {manifest}: {entry}")
            if path == input_path or (not single_file and path.is_relative_to(input_path)):
                if not path.is_file():
                    raise SystemExit(f"Фрагмент из {manifest} не найден: {path}")
                active.append(path)
        return sorted(set(active))
    if single_file:
        return [input_path]
    return sorted(p for p in input_path.rglob("*.jsonl") if p.is_file())


def read_chunks(files: list[Path]) -> list[tuple[Path, int, dict]]:
    chunks = []
    for path in files:
        with open(path, "r", encoding="utf-8") as fh:
            for lineno, line in enumerate(fh, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise SystemExit(f"Некорректный JSON в {path}:{lineno}: {exc}") from exc
                if not isinstance(rec, dict) or not isinstance(rec.get("text"), str):
                    raise SystemExit(f"Запись {path}:{lineno} должна быть объектом с полем 'text'")
                text = rec["text"].strip()
                if not text:
                    continue
                chunks.append((path, lineno, rec))
    return chunks


def make_instruction(template: str, title: str | None) -> str:
    if "{title}" not in template:
        return template
    return template.replace("{title}", title or "без названия")


def build_messages(instruction: str, text: str, system_prompt: str | None) -> list[dict]:
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": instruction})
    messages.append({"role": "assistant", "content": text})
    return messages


def count_chat_tokens(messages: list[dict], tokenizer) -> int:
    rendered = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False
    )
    return len(tokenizer.encode(rendered, add_special_tokens=False))


def group_key_for(rec: dict) -> str:
    group_key = rec.get("group_key")
    if group_key is not None:
        if not isinstance(group_key, str) or not group_key.strip():
            raise ValueError("group_key должен быть непустой строкой")
        return group_key.strip()
    source_type = str(rec.get("source_type") or "other")
    source_file = rec.get("source_file")
    if source_file:
        name = PureWindowsPath(str(source_file)).stem
    else:
        name = str(rec.get("title") or "document")
    return f"{source_type}/{name}"


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = parse_args()

    input_path = Path(args.input).resolve()
    output_path = Path(args.output).resolve()
    files = collect_jsonl_files(input_path)
    if not files:
        raise SystemExit(f"JSONL-фрагменты не найдены: {input_path}")
    if any(path.resolve() == output_path or (output_path.exists() and path.samefile(output_path)) for path in files):
        raise SystemExit("--output не должен совпадать со входным файлом фрагментов")
    if output_path.exists() and not args.overwrite:
        raise SystemExit(f"Файл уже существует: {output_path} (добавьте --overwrite для перезаписи)")
    if args.max_total_tokens < 64:
        raise SystemExit("--max-total-tokens слишком мал (минимум 64)")

    print(f"Токенизатор: {args.model_id}", flush=True)
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)

    chunks = read_chunks(files)
    if args.public_only:
        chunks = [(path, lineno, rec) for path, lineno, rec in chunks if rec.get("public") is True]
    if not chunks:
        raise SystemExit("Во входных файлах нет непустых фрагментов после фильтрации")

    records = []
    overflow = []
    skipped = 0
    for path, lineno, rec in chunks:
        title = rec.get("title") or None
        instruction = make_instruction(args.instruction, title)
        text = rec["text"].strip()
        messages = build_messages(instruction, text, args.system_prompt)
        total_tokens = count_chat_tokens(messages, tokenizer)
        if total_tokens > args.max_total_tokens:
            overflow.append((path.name, lineno, total_tokens, rec.get("title")))
            continue
        if total_tokens < 2:
            skipped += 1
            continue
        try:
            group_key = group_key_for(rec)
        except ValueError as exc:
            raise SystemExit(f"Запись {path}:{lineno}: {exc}") from exc
        records.append(
            {
                "messages": messages,
                "group_key": group_key,
                "source_type": rec.get("source_type"),
                "source_file": rec.get("source_file"),
                "title": rec.get("title"),
                "public": rec.get("public"),
                "chunk_index": rec.get("chunk_index"),
                "num_chunks": rec.get("num_chunks"),
                "chunk_tokens": rec.get("tokens"),
                "total_tokens": total_tokens,
            }
        )

    if overflow:
        details = "; ".join(
            f"{name}:{line}={tokens} ток." for name, line, tokens, _ in overflow[:5]
        )
        more = f" и ещё {len(overflow) - 5}" if len(overflow) > 5 else ""
        raise SystemExit(
            f"Примеры превышают --max-total-tokens={args.max_total_tokens}: {len(overflow)} "
            f"({details}{more}). Уменьшите --max-tokens в prepare_texts.py или сократите инструкцию."
        )
    if not records:
        raise SystemExit("После проверки лимита не осталось примеров")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8", newline="\n") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    by_type = Counter(str(r.get("source_type") or "other") for r in records)
    groups = {r["group_key"] for r in records}
    token_values = [r["total_tokens"] for r in records]
    print(f"Фрагментов прочитано: {len(chunks)} | записей записано: {len(records)} | пропущено: {skipped}")
    print("По типам: " + ", ".join(f"{k}={v}" for k, v in sorted(by_type.items())))
    print(f"Документов (group_key): {len(groups)}")
    print(
        f"Токенов на пример после chat template: мин={min(token_values)}, "
        f"макс={max(token_values)}, лимит={args.max_total_tokens}"
    )
    print(f"Готово: {output_path}")


if __name__ == "__main__":
    main()
