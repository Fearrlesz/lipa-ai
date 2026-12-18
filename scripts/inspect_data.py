# -*- coding: utf-8 -*-
"""
Локальный исследовательский просмотр JSONL-фрагментов и SFT-примеров.

Показывает:
- список записей (без текста): тип, public, group_key, chunk, токены, символы;
- одну запись целиком (текст/сообщения) по номеру (нумерация с 1);
- таблицу токенов Qwen: индекс, token_id, token, decoded;
- для SFT: отрендеренный chat template, токены по ролям и накладные токены шаблона.

Примеры (из C:\\ai-finetune):
    python scripts/inspect_data.py data/processed/chunks/scenarios/dogville_razbor_clean.jsonl --list
    python scripts/inspect_data.py data/processed/sft/all.jsonl --list
    python scripts/inspect_data.py data/processed/sft/all.jsonl --record 1
    python scripts/inspect_data.py data/processed/sft/all.jsonl --record 1 --render-chat
    python scripts/inspect_data.py data/processed/sft/all.jsonl --record 1 --tokens --start 0 --limit 40
    python scripts/inspect_data.py data/processed/sft/all.jsonl --record 1 --tokens --full-chat --limit 40
    python scripts/inspect_data.py data/processed/sft/all.jsonl --record 1 --tokens --out data/journal/inspection_01.txt

Важно: файлы с приватными текстами остаются в data/ (не в git).
Скрипт ничего не отправляет в сеть и никуда не пишет, кроме --out (если указан).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

DEFAULT_MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Просмотр внутрянки JSONL: записи, токены, chat template"
    )
    parser.add_argument("path", help="Путь к JSONL: chunks или SFT (all/train/val)")
    parser.add_argument("--list", action="store_true", help="Показать список записей без текста")
    parser.add_argument("--record", type=int, default=None,
                        help="Номер записи для показа (с 1)")
    parser.add_argument("--tokens", action="store_true",
                        help="Показать таблицу токенов (для SFT — assistant-сообщение)")
    parser.add_argument("--full-chat", action="store_true",
                        help="Для SFT: токенизировать весь chat template, а не только assistant")
    parser.add_argument("--role", choices=["system", "user", "assistant"], default="assistant",
                        help="Какое сообщение SFT токенизировать при --tokens (по умолчанию assistant)")
    parser.add_argument("--render-chat", action="store_true",
                        help="Для SFT: показать chat template и распределение токенов по ролям")
    parser.add_argument("--start", type=int, default=0, help="Начальный индекс токена (0-based)")
    parser.add_argument("--end", type=int, default=None, help="Конечный индекс токена (не включая)")
    parser.add_argument("--limit", type=int, default=None, help="Показать не более N токенов")
    parser.add_argument("--out", default=None, help="Сохранить отчёт в UTF-8 файл вместо stdout")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID, help="Токенизатор Qwen")
    return parser.parse_args()


def load_jsonl(path: Path) -> list[dict]:
    records: list[dict] = []
    with open(path, "r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as exc:
                raise SystemExit(f"Некорректный JSON в {path}:{lineno}: {exc}") from exc
            if not isinstance(rec, dict):
                raise SystemExit(f"Запись {path}:{lineno} должна быть объектом")
            records.append(rec)
    return records


def is_sft(rec: dict) -> bool:
    return isinstance(rec.get("messages"), list)


def content_text(rec: dict) -> str:
    """Текст ассистента (SFT) или фрагмент (chunk)."""
    if is_sft(rec):
        for msg in reversed(rec["messages"]):
            if isinstance(msg, dict) and msg.get("role") == "assistant":
                return str(msg.get("content") or "")
        return ""
    return str(rec.get("text") or "")


def esc(value: str) -> str:
    return value.replace("\\", "\\\\").replace("\n", "\\n").replace("\r", "\\r").replace("\t", "\\t")


def get_tokenizer(model_id: str):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)


def render_chat(tokenizer, messages: list[dict]) -> str:
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False
    )


def encode_ids(tokenizer, text: str) -> list[int]:
    return tokenizer.encode(text, add_special_tokens=False)


def token_table(tokenizer, text: str, start: int, end: int | None, limit: int | None) -> list[str]:
    ids = encode_ids(tokenizer, text)
    total = len(ids)
    start = max(0, min(start, total))
    stop = total if end is None else max(0, min(end, total))
    if limit is not None:
        if limit < 0:
            raise SystemExit("--limit не может быть отрицательным")
        stop = min(stop, start + limit)
    lines = [f"Токенов в выбранном тексте: {total} | показаны индексы [{start}:{stop})"]
    if start >= stop:
        lines.append("(пустой диапазон)")
        return lines

    rows = []
    for idx in range(start, stop):
        token_id = ids[idx]
        raw_piece = tokenizer.convert_ids_to_tokens([token_id])[0]
        # У Qwen байтовый BPE (Ġ, Ð...): показываем читаемый вид токена,
        # а не сырую vocab-строку.
        piece = tokenizer.convert_tokens_to_string([raw_piece])
        decoded = tokenizer.decode([token_id], clean_up_tokenization_spaces=False)
        rows.append((idx, str(token_id), esc(str(piece)), esc(decoded)))

    w_idx = max(3, max(len(str(r[0])) for r in rows))
    w_id = max(4, max(len(r[1]) for r in rows))
    w_tok = max(5, max(len(r[2]) for r in rows))
    lines.append(f"{'#':>{w_idx}}  {'id':>{w_id}}  {'token':<{w_tok}}  decoded")
    lines.append(f"{'-' * w_idx}  {'-' * w_id}  {'-' * w_tok}  {'-' * 12}")
    for idx, token_id, piece, decoded in rows:
        lines.append(f"{idx:>{w_idx}}  {token_id:>{w_id}}  {piece:<{w_tok}}  {decoded}")
    return lines


def summarize_file(path: Path, records: list[dict]) -> list[str]:
    lines = [f"Файл: {path}", f"Записей: {len(records)}"]
    if not records:
        return lines
    has_sft = any(is_sft(r) for r in records)
    if has_sft:
        lines.append(
            "SFT-файл: tokens = total_tokens после chat template; "
            "chunk = chunk_tokens (до шаблона/инструкции)"
        )
    else:
        lines.append("Chunks-файл: tokens = токены фрагмента (без chat template)")
    lines.append("")
    header = f"{'#':>3}  {'type':<18} {'pub':<5} {'chunk':<7} {'tokens':<14} {'chars':<6} group"
    lines.append(header)
    lines.append("-" * len(header))
    type_counts: dict[str, int] = {}
    for idx, rec in enumerate(records, 1):
        source_type = str(rec.get("source_type") or "other")
        public = rec.get("public")
        pub_s = "true" if public is True else ("false" if public is False else "?")
        chunk = f"{rec.get('chunk_index', '?')}/{rec.get('num_chunks', '?')}"
        if is_sft(rec):
            tokens = f"{rec.get('total_tokens', '?')} ({rec.get('chunk_tokens', '?')})"
            group = str(rec.get("group_key") or "")
        else:
            tokens = str(rec.get("tokens", "?"))
            stem = Path(str(rec.get("source_file") or "")).stem
            group = f"{source_type}/{stem}" if stem else source_type
        chars = len(content_text(rec))
        type_counts[source_type] = type_counts.get(source_type, 0) + 1
        lines.append(
            f"{idx:>3}  {source_type:<18} {pub_s:<5} {chunk:<7} {tokens:<14} {chars:<6} {group}"
        )
    lines.append("")
    lines.append(
        "По типам: " + ", ".join(f"{k}={v}" for k, v in sorted(type_counts.items()))
    )
    return lines


def show_record(rec: dict, idx: int, total: int, path: Path) -> list[str]:
    meta = {k: v for k, v in rec.items() if k not in ("messages", "text")}
    lines = [f"Запись {idx}/{total} | файл: {path}", "Метаданные:"]
    for k, v in meta.items():
        lines.append(f"  {k}: {v}")
    lines.append("")
    if is_sft(rec):
        lines.append("Сообщения:")
        for m_i, msg in enumerate(rec["messages"], 1):
            role = msg.get("role")
            content = str(msg.get("content") or "")
            lines.append(f"--- [{m_i}] role={role} | chars={len(content)} ---")
            lines.append(content)
            lines.append("")
    else:
        text = str(rec.get("text") or "")
        lines.append(f"Текст фрагмента | chars={len(text)}:")
        lines.append(text)
        lines.append("")
    return lines


def render_chat_report(tokenizer, messages: list[dict]) -> list[str]:
    rendered = render_chat(tokenizer, messages)
    chat_ids = encode_ids(tokenizer, rendered)
    lines = [f"Chat template целиком | chars={len(rendered)} | tokens={len(chat_ids)}", ""]
    lines.append(rendered)
    lines.append("")
    lines.append("Токены по содержимому сообщений (без служебных токенов шаблона):")
    content_sum = 0
    for i, msg in enumerate(messages, 1):
        role = msg.get("role")
        content = str(msg.get("content") or "")
        content_ids = encode_ids(tokenizer, content)
        content_sum += len(content_ids)
        lines.append(f"  [{i}] {role}: chars={len(content)} | tokens={len(content_ids)}")
    overhead = len(chat_ids) - content_sum
    lines.append(
        f"  Служебные токены шаблона/ролей (оценка): {overhead} "
        f"(chat_total={len(chat_ids)} - сумма content={content_sum})"
    )
    lines.append("")
    return lines


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = parse_args()

    path = Path(args.path).resolve()
    if not path.is_file():
        raise SystemExit(f"Файл не найден: {path}")
    records = load_jsonl(path)
    if not records:
        raise SystemExit(f"В файле нет записей: {path}")

    action_requested = (
        args.list or args.record is not None or args.tokens or args.render_chat
    )
    show_list = args.list or not action_requested
    if (args.tokens or args.render_chat) and args.record is None:
        raise SystemExit("Для --tokens/--render-chat укажи --record N")

    out: list[str] = []

    if show_list:
        out.extend(summarize_file(path, records))
        out.append("")

    if args.record is not None:
        if args.record < 1 or args.record > len(records):
            raise SystemExit(f"--record должен быть от 1 до {len(records)} (нумерация с 1)")
        rec = records[args.record - 1]
        out.extend(show_record(rec, args.record, len(records), path))
        out.append("")

        if args.render_chat:
            if not is_sft(rec):
                raise SystemExit("--render-chat доступен только для SFT-файлов с messages")
            tokenizer = get_tokenizer(args.model_id)
            out.extend(render_chat_report(tokenizer, rec["messages"]))

        if args.tokens:
            if args.full_chat:
                if not is_sft(rec):
                    raise SystemExit("--full-chat доступен только для SFT-файлов с messages")
                tokenizer = get_tokenizer(args.model_id)
                rendered = render_chat(tokenizer, rec["messages"])
                out.extend(token_table(tokenizer, rendered, args.start, args.end, args.limit))
            else:
                if is_sft(rec):
                    target = None
                    for msg in rec["messages"]:
                        if isinstance(msg, dict) and msg.get("role") == args.role:
                            target = str(msg.get("content") or "")
                            break
                    if target is None:
                        raise SystemExit(f"В записи нет сообщения с role={args.role}")
                    label = f"role={args.role}"
                else:
                    target = str(rec.get("text") or "")
                    label = "chunk text"
                tokenizer = get_tokenizer(args.model_id)
                out.append(f"Таблица токенов ({label}):")
                out.extend(token_table(tokenizer, target, args.start, args.end, args.limit))

    text = "\n".join(out) + "\n"
    if args.out:
        out_path = Path(args.out).resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text, encoding="utf-8", newline="\n")
        print(f"Отчёт сохранён (UTF-8): {out_path}")
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
