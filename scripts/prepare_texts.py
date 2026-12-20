# -*- coding: utf-8 -*-
"""
Подготовка очищенных текстов к обучению:
- читает .txt/.md из data/processed/<type>/ (рекурсивно);
- считает токены токенизатором Qwen;
- режет текст на логические фрагменты не длиннее --max-tokens;
- пишет data/processed/chunks/<type>/<stem>.jsonl;
- печатает только статистику, содержимое не выводит.

Пример:
    python scripts/prepare_texts.py --max-tokens 700
    python scripts/prepare_texts.py --input-dir data/processed/reviews --max-tokens 700

Метаданные (необязательно): рядом с текстом `<stem>_meta.json`:
    {"title": "...", "public": true, "source": "...", "group_key": "..."}
"""

import argparse
import json
import os
import re
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

DEFAULT_INPUT = Path(__file__).resolve().parent.parent / "data" / "processed"
DEFAULT_OUTPUT = Path(__file__).resolve().parent.parent / "data" / "processed" / "chunks"
DEFAULT_MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
TEXT_EXTENSIONS = {".txt", ".md", ".markdown"}
MANIFEST_NAME = ".chunks-manifest.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Split cleaned texts into token-limited JSONL chunks")
    parser.add_argument("--input-dir", default=str(DEFAULT_INPUT),
                        help="Папка с очищенными текстами (по умолчанию data/processed)")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT),
                        help="Куда писать JSONL с фрагментами (по умолчанию data/processed/chunks)")
    parser.add_argument("--max-tokens", type=int, default=700,
                        help="Максимум токенов на фрагмент (по умолчанию 700; запас под chat template и промпт)")
    parser.add_argument("--min-tokens", type=int, default=10,
                        help="Фрагменты короче этого числа токенов пропускаются (по умолчанию 10)")
    parser.add_argument("--exclude-dir", action="append", default=[],
                        help="Папка относительно --input-dir, которую пропустить (можно несколько раз)")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID,
                        help="Токенизатор какой модели использовать")
    return parser.parse_args()


def load_tokenizer(model_id: str):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    return tokenizer


def count_tokens(text: str, tokenizer) -> int:
    return len(tokenizer.encode(text, add_special_tokens=False))


def split_long_by_tokens(text: str, max_tokens: int, tokenizer) -> list[str]:
    ids = tokenizer.encode(text, add_special_tokens=False)
    parts = []
    for i in range(0, len(ids), max_tokens):
        part = tokenizer.decode(ids[i:i + max_tokens], skip_special_tokens=True).strip()
        if part:
            parts.append(part)
    return parts


def make_segments(text: str, max_tokens: int, tokenizer) -> list[tuple[str, str]]:
    """Возвращает список (текст, разделитель перед ним), сохраняя абзацы и предложения."""
    segments: list[tuple[str, str]] = []
    blocks = [b.strip() for b in re.split(r"\n\s*\n", text) if b.strip()]
    for block in blocks:
        if count_tokens(block, tokenizer) <= max_tokens:
            segments.append((block, "\n\n"))
            continue
        sentences = [s.strip() for s in re.split(r"(?<=[.!?…])\s+", block) if s.strip()]
        if not sentences:
            sentences = [block]
        for j, sentence in enumerate(sentences):
            joiner = "\n\n" if j == 0 else " "
            if count_tokens(sentence, tokenizer) <= max_tokens:
                segments.append((sentence, joiner))
            else:
                parts = split_long_by_tokens(sentence, max_tokens, tokenizer)
                for k, part in enumerate(parts):
                    segments.append((part, joiner if k == 0 else " "))
    return segments


def join_segments(segments: list[tuple[str, str]]) -> str:
    out = []
    for text, joiner in segments:
        if out:
            out.append(joiner)
        out.append(text)
    return "".join(out).strip()


def pack_segments(segments: list[tuple[str, str]], max_tokens: int, tokenizer) -> list[str]:
    chunks: list[str] = []
    current: list[tuple[str, str]] = []
    for text, joiner in segments:
        if not current:
            current = [(text, "")]
            continue
        candidate = join_segments(current + [(text, joiner)])
        if count_tokens(candidate, tokenizer) <= max_tokens:
            current.append((text, joiner))
        else:
            chunks.append(join_segments(current))
            current = [(text, "")]
    if current:
        chunks.append(join_segments(current))
    return [c for c in chunks if c.strip()]


def load_meta(path: Path) -> dict:
    for candidate in (
        path.with_name(path.stem + "_meta.json"),
        path.with_suffix(".json"),
    ):
        if candidate.is_file():
            try:
                data = json.loads(candidate.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data
            except Exception:
                pass
    return {}


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = parse_args()
    input_dir = Path(args.input_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    if not input_dir.is_dir():
        raise SystemExit(f"Папка с текстами не найдена: {input_dir}")
    if input_dir.is_relative_to(output_dir):
        raise SystemExit("--output-dir не должен совпадать с --input-dir или содержать его")
    if args.max_tokens < 32:
        raise SystemExit("--max-tokens слишком мал (минимум 32)")

    files = []
    excluded = {(input_dir / d).resolve() for d in args.exclude_dir}
    for path in sorted(input_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in TEXT_EXTENSIONS:
            continue
        if output_dir in path.parents or path == output_dir:
            continue
        resolved = path.resolve()
        if any(ex == resolved or ex in resolved.parents for ex in excluded):
            continue
        files.append(path)
    destinations = [path.relative_to(input_dir).with_suffix(".jsonl") for path in files]
    if len(set(destinations)) != len(destinations):
        raise SystemExit("Несколько исходников имеют одинаковое имя без расширения. Переименуйте их.")

    tokenizer = None
    if files:
        print(f"Токенизатор: {args.model_id}", flush=True)
        tokenizer = load_tokenizer(args.model_id)

    total_chars = 0
    total_tokens = 0
    total_chunks = 0
    active = []

    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".chunks-", dir=output_dir) as directory:
        staged = Path(directory)
        for path, destination in zip(files, destinations):
            rel = path.relative_to(input_dir)
            text = path.read_text(encoding="utf-8-sig").strip()
            if not text:
                print(f"  ПРОПУСК (пусто): {rel}")
                continue
            meta = load_meta(path)
            group_key = meta.get("group_key")
            if group_key is not None and (not isinstance(group_key, str) or not group_key.strip()):
                raise SystemExit(f"{rel}: group_key в метаданных должен быть непустой строкой")
            segments = make_segments(text, args.max_tokens, tokenizer)
            chunks = pack_segments(segments, args.max_tokens, tokenizer)
            chunk_data = [(chunk, count_tokens(chunk, tokenizer)) for chunk in chunks]
            chunk_data = [(chunk, tok) for chunk, tok in chunk_data if tok >= args.min_tokens]
            if not chunk_data:
                print(f"  ПРОПУСК (нет фрагментов >= {args.min_tokens} токенов): {rel}")
                continue

            staged_path = staged / destination
            staged_path.parent.mkdir(parents=True, exist_ok=True)
            with staged_path.open("w", encoding="utf-8", newline="\n") as fh:
                for idx, (chunk, tok) in enumerate(chunk_data, 1):
                    rec = {
                        "source_type": rel.parts[0] if len(rel.parts) > 1 else "other",
                        "source_file": str(path),
                        "title": meta.get("title", path.stem),
                        "public": meta.get("public"),
                        "author": meta.get("author"),
                        "chunk_index": idx,
                        "num_chunks": len(chunk_data),
                        "tokens": tok,
                        "text": chunk,
                    }
                    if group_key is not None:
                        rec["group_key"] = group_key.strip()
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            active.append(destination)

            chars = len(text)
            toks = count_tokens(text, tokenizer)
            total_chars += chars
            total_tokens += toks
            total_chunks += len(chunk_data)
            print(
                f"  {rel}: {chars} симв. | {toks} ток. | {len(chunk_data)} фрагм. "
                f"(макс. {max(t for _, t in chunk_data)} ток.) -> {output_dir / destination}"
            )

        manifest = staged / MANIFEST_NAME
        manifest.write_text(
            json.dumps([path.as_posix() for path in active], ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        for destination in active:
            out_path = output_dir / destination
            out_path.parent.mkdir(parents=True, exist_ok=True)
            os.replace(staged / destination, out_path)
        os.replace(manifest, output_dir / MANIFEST_NAME)

    print(
        f"Готово. Файлов: {len(files)} | символов: {total_chars} | токенов: {total_tokens} | "
        f"фрагментов: {total_chunks}",
        flush=True,
    )


if __name__ == "__main__":
    main()
