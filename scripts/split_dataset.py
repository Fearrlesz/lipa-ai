# -*- coding: utf-8 -*-
"""
Разбиение JSONL-датасета ({"messages": [...]}) на train/val по целым записям или группам.

Скрипт печатает только статистику (количество записей/групп), содержимое не выводит.

Пример:
    python scripts/split_dataset.py --input data.jsonl --train-out data_train.jsonl \
        --eval-out data_val.jsonl --eval-count 4 --seed 42

Если указан --group-key (например, "document_id" или "scene_id"), все записи одной группы
попадают строго в train или в val. Это защищает от утечки фрагментов одного документа.
"""

import argparse
import json
import os
import random
import sys
from collections import Counter
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Split JSONL messages dataset into train/val")
    parser.add_argument("--input", required=True, help="Исходный JSONL")
    parser.add_argument("--train-out", required=True, help="Выходной train JSONL")
    parser.add_argument("--eval-out", required=True, help="Выходной val JSONL")
    parser.add_argument("--eval-count", type=int, default=4,
                        help="Сколько записей/групп отложить в val (по умолчанию 4)")
    parser.add_argument("--group-key", default=None,
                        help="Поле записи для группировки (например, document_id)")
    parser.add_argument("--seed", type=int, default=42, help="Seed перемешивания")
    parser.add_argument("--overwrite", action="store_true",
                        help="Разрешить перезапись выходных файлов")
    return parser.parse_args()


def read_jsonl(path: str, group_key: str | None) -> list[dict]:
    records = []
    with open(path, "r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as exc:
                raise SystemExit(f"Некорректный JSON в {path}:{lineno}: {exc}") from exc
            if not isinstance(rec, dict) or "messages" not in rec:
                raise SystemExit(f"Запись {path}:{lineno} должна быть объектом с полем 'messages'")
            if not isinstance(rec["messages"], list) or not rec["messages"]:
                raise SystemExit(f"Запись {path}:{lineno}: 'messages' должен быть непустым списком")
            if group_key is not None:
                value = rec.get(group_key)
                if type(value) not in (int, str) or not str(value).strip():
                    raise SystemExit(f"Запись {path}:{lineno}: поле {group_key!r} должно содержать ID группы")
            records.append(rec)
    return records


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = parse_args()

    if not os.path.isfile(args.input):
        raise SystemExit(f"Входной файл не найден: {args.input}")
    paths = [Path(path).resolve() for path in (args.input, args.train_out, args.eval_out)]
    if len(set(paths)) != 3 or any(
        left.exists() and right.exists() and left.samefile(right)
        for index, left in enumerate(paths)
        for right in paths[index + 1:]
    ):
        raise SystemExit("--input, --train-out и --eval-out должны указывать на разные файлы")
    for out_path in (args.train_out, args.eval_out):
        if os.path.exists(out_path) and not os.path.isfile(out_path):
            raise SystemExit(f"Путь вывода не является файлом: {out_path}")
        if os.path.exists(out_path) and not args.overwrite:
            raise SystemExit(f"Файл уже существует: {out_path} (добавьте --overwrite, если нужно перезаписать)")

    records = read_jsonl(args.input, args.group_key)
    if len(records) < 2:
        raise SystemExit("Нужно минимум 2 записи для разбиения на train/val.")

    rng = random.Random(args.seed)
    if args.group_key is not None:
        groups: dict[str, list[int]] = {}
        for idx, rec in enumerate(records):
            key = str(rec[args.group_key]).strip()
            groups.setdefault(key, []).append(idx)
        group_keys = list(groups)
        if len(group_keys) < 2:
            raise SystemExit("В датасете меньше 2 групп — разбиение по группам невозможно.")
        rng.shuffle(group_keys)
        eval_group_count = max(1, min(args.eval_count, len(group_keys) - 1))
        eval_groups = set(group_keys[:eval_group_count])
        eval_indices = {i for g in eval_groups for i in groups[g]}
        train_indices = set(range(len(records))) - eval_indices
        print(
            f"Групп: {len(group_keys)} | train-групп: {len(group_keys) - len(eval_groups)} | "
            f"val-групп: {len(eval_groups)}"
        )
    else:
        indices = list(range(len(records)))
        rng.shuffle(indices)
        eval_count = max(1, min(args.eval_count, len(records) - 1))
        eval_indices = set(indices[:eval_count])
        train_indices = set(indices[eval_count:])

    train_records = [records[i] for i in range(len(records)) if i in train_indices]
    eval_records = [records[i] for i in range(len(records)) if i in eval_indices]
    train_messages = {json.dumps(rec["messages"], sort_keys=True) for rec in train_records}
    if any(json.dumps(rec["messages"], sort_keys=True) in train_messages for rec in eval_records):
        raise SystemExit("Одинаковые диалоги попали в train и val. Удалите дубликаты или задайте им общую группу.")

    for path in paths[1:]:
        path.parent.mkdir(parents=True, exist_ok=True)
    with open(args.train_out, "w", encoding="utf-8", newline="\n") as fh:
        for rec in train_records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    with open(args.eval_out, "w", encoding="utf-8", newline="\n") as fh:
        for rec in eval_records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    roles = Counter(
        msg.get("role")
        for rec in eval_records
        for msg in rec.get("messages", [])
        if isinstance(msg, dict)
    )
    print(f"Итого записей: {len(records)}")
    print(f"train: {len(train_records)} -> {args.train_out}")
    print(f"val:   {len(eval_records)} -> {args.eval_out}")
    if roles:
        print("val roles: " + ", ".join(f"{k}={v}" for k, v in sorted(roles.items())))


if __name__ == "__main__":
    main()
