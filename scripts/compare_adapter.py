# -*- coding: utf-8 -*-
r"""Сравнение 4-bit base Qwen2.5-1.5B-Instruct и LoRA-адаптера на instruction_val.jsonl.

Что делает:
  1) считает assistant-only loss и token accuracy на эталонных ответах для base и адаптера;
  2) генерирует ответы (greedy) для base и адаптера по каждому примеру;
  3) пишет сводку и сходство с эталоном.

Результаты:
  <out>/progress.jsonl   — события для живого мониторинга
  <out>/comparison.jsonl — по строке на пример (эталон, base, adapter, метрики)
  <out>/comparison.md    — читаемая сводка (обновляется после каждого примера)
  <out>/summary.json     — итоговые агрегаты

Важно: comparison.md/jsonl содержат тексты примеров из val. Папку результатов
нельзя коммитить или публиковать; <adapter>/comparison уже покрыт .gitignore.

Пример запуска:
    .\.venv\Scripts\python.exe -X utf8 scripts\compare_adapter.py `
      --adapter adapters\instruction-test-20261220
"""

from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ["USE_HUB_KERNELS"] = "0"
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import argparse
import difflib
import json
import re
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

import torch
import torch.nn.functional as F

from adapter_loading import load_adapter


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Сравнить base и LoRA-адаптер на instruction_val.jsonl")
    p.add_argument("--adapter", required=True, help="папка LoRA-адаптера")
    p.add_argument("--val", default=str(PROJECT / "data" / "processed" / "sft" / "instruction_val.jsonl"))
    p.add_argument("--out", default="", help="папка результатов (по умолчанию <adapter>/comparison)")
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--limit", type=int, default=0, help="0 = все примеры")
    p.add_argument("--only", default="", help="id примеров через запятую (для быстрой проверки)")
    p.add_argument("--skip-existing", action="store_true", help="не перегенерировать уже готовые id")
    return p.parse_args()


def _as_ids(tok):
    if isinstance(tok, dict) or hasattr(tok, "keys"):
        tok = tok["input_ids"]
    if hasattr(tok, "tolist"):
        tok = tok.tolist()
    if tok and isinstance(tok[0], list):
        tok = tok[0]
    return list(tok)


def prompt_messages(messages: list[dict]) -> list[dict]:
    return [m for m in messages if m["role"] != "assistant"]


@torch.no_grad()
def score_example(model, tokenizer, messages: list[dict], max_length: int = 768):
    """Assistant-only NLL/accuracy на эталонном ответе (как в обучении)."""
    p_msgs = prompt_messages(messages)
    prompt_ids = _as_ids(tokenizer.apply_chat_template(p_msgs, tokenize=True, add_generation_prompt=True))
    full_ids = _as_ids(tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=False))
    if len(full_ids) > len(prompt_ids) and full_ids[: len(prompt_ids)] == prompt_ids:
        ans_ids = full_ids[len(prompt_ids):]
    else:
        # fallback: общий префикс
        n = 0
        while n < min(len(prompt_ids), len(full_ids)) and prompt_ids[n] == full_ids[n]:
            n += 1
        prompt_ids, ans_ids = full_ids[:n], full_ids[n:]
    if not ans_ids:
        return float("nan"), float("nan"), 0
    if len(full_ids) > max_length:
        full_ids = full_ids[:max_length]
        ans_ids = ans_ids[: max(0, max_length - len(prompt_ids))]
    if not ans_ids:
        return float("nan"), float("nan"), 0
    ids = torch.tensor([full_ids], device=model.device)
    logits = model(input_ids=ids).logits[0, len(prompt_ids) - 1: len(full_ids) - 1].float()
    labels = torch.tensor(ans_ids, device=model.device)
    logprobs = F.log_softmax(logits, dim=-1)
    nll = -logprobs.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    return float(nll.mean().item()), float((logits.argmax(-1) == labels).float().mean().item()), len(ans_ids)


@torch.no_grad()
def generate(model, tokenizer, messages: list[dict], max_new_tokens: int):
    p_msgs = prompt_messages(messages)
    text = tokenizer.apply_chat_template(p_msgs, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt", add_special_tokens=False).to(model.device)
    out = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        use_cache=True,
    )
    new = out[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new, skip_special_tokens=True).strip(), int(new.numel())


def norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", s.lower().replace("ё", "е")).strip()


def similarity(a: str, b: str) -> float:
    return round(difflib.SequenceMatcher(None, norm_text(a), norm_text(b)).ratio(), 4)


def main() -> None:
    args = parse_args()
    adapter_dir = Path(args.adapter)
    if not adapter_dir.is_dir():
        raise SystemExit(f"Нет папки адаптера: {adapter_dir}")
    out = Path(args.out) if args.out else adapter_dir / "comparison"
    out.mkdir(parents=True, exist_ok=True)

    rows = [json.loads(x) for x in Path(args.val).read_text(encoding="utf-8").splitlines() if x.strip()]
    if args.only:
        wanted = {x.strip() for x in args.only.split(",") if x.strip()}
        rows = [r for r in rows if r.get("id") in wanted]
    if args.limit > 0:
        rows = rows[: args.limit]

    done_ids: set[str] = set()
    if args.skip_existing and (out / "comparison.jsonl").exists():
        for line in (out / "comparison.jsonl").read_text(encoding="utf-8").splitlines():
            if line.strip():
                done_ids.add(json.loads(line).get("id"))
    if done_ids:
        rows = [r for r in rows if r.get("id") not in done_ids]
    print(f"К сравнению: {len(rows)} примеров; adapter={adapter_dir}", flush=True)

    prog = open(out / "progress.jsonl", "a", encoding="utf-8", buffering=1)

    def emit(**kw):
        kw.setdefault("ts", datetime.now().strftime("%H:%M:%S"))
        line = json.dumps(kw, ensure_ascii=False)
        prog.write(line + "\n")
        prog.flush()
        print(f"[{kw['ts']}] {line}", flush=True)

    t0 = time.time()
    emit(event="start", total=len(rows), adapter=str(adapter_dir), max_new_tokens=args.max_new_tokens, pid=os.getpid())

    t_load = time.time()
    model, tokenizer = load_adapter(str(adapter_dir))
    model.eval()
    load_sec = round(time.time() - t_load, 1)
    emit(event="loaded", load_sec=load_sec,
         vram_alloc_gb=round(torch.cuda.memory_allocated() / 1024**3, 2),
         vram_reserved_gb=round(torch.cuda.memory_reserved() / 1024**3, 2),
         gpu=torch.cuda.get_device_name(0))

    # --- 1) быстрая количественная оценка на эталоне: base vs adapter (assistant-only NLL) ---
    scored = []
    for i, r in enumerate(rows, 1):
        msgs = r["messages"]
        try:
            with model.disable_adapter():
                b_loss, b_acc, n_tok = score_example(model, tokenizer, msgs)
            a_loss, a_acc, _ = score_example(model, tokenizer, msgs)
        except Exception as exc:  # noqa: BLE001
            emit(event="score_error", index=i, total=len(rows), id=r.get("id"), error=repr(exc))
            continue
        rec = {
            "index": i, "id": r.get("id"), "task": r.get("task"),
            "base_loss": round(b_loss, 4), "adapter_loss": round(a_loss, 4),
            "base_acc": round(b_acc, 4), "adapter_acc": round(a_acc, 4),
            "answer_tokens": n_tok,
        }
        scored.append(rec)
        emit(event="score", **rec)
    if scored:
        summary_score = {
            "n": len(scored),
            "base_loss": round(sum(x["base_loss"] for x in scored) / len(scored), 4),
            "adapter_loss": round(sum(x["adapter_loss"] for x in scored) / len(scored), 4),
            "base_acc": round(sum(x["base_acc"] for x in scored) / len(scored), 4),
            "adapter_acc": round(sum(x["adapter_acc"] for x in scored) / len(scored), 4),
            "adapter_better_loss": sum(1 for x in scored if x["adapter_loss"] < x["base_loss"]),
            "adapter_better_acc": sum(1 for x in scored if x["adapter_acc"] > x["base_acc"]),
        }
        emit(event="score_done", elapsed_sec=round(time.time() - t0, 1), **summary_score)
    else:
        summary_score = None

    # --- 2) генерация base vs adapter по каждому примеру ---
    results = []
    jsonl_path = out / "comparison.jsonl"
    md_path = out / "comparison.md"
    for i, r in enumerate(rows, 1):
        msgs = r["messages"]
        ref = next((m["content"] for m in msgs if m["role"] == "assistant"), "")
        tg = time.time()
        with model.disable_adapter():
            base_ans, base_toks = generate(model, tokenizer, msgs, args.max_new_tokens)
        tb = time.time() - tg
        tg = time.time()
        adapt_ans, adapt_toks = generate(model, tokenizer, msgs, args.max_new_tokens)
        ta = time.time() - tg
        rec = {
            "index": i,
            "id": r.get("id"),
            "task": r.get("task"),
            "source_type": r.get("source_type"),
            "group_key": r.get("group_key"),
            "title": r.get("title"),
            "public": r.get("public"),
            "messages": msgs,
            "reference": ref,
            "base": base_ans,
            "adapter": adapt_ans,
            "base_tokens": base_toks,
            "adapter_tokens": adapt_toks,
            "base_sec": round(tb, 1),
            "adapter_sec": round(ta, 1),
            "sim_ref_base": similarity(ref, base_ans),
            "sim_ref_adapter": similarity(ref, adapt_ans),
            "base_chars": len(base_ans),
            "adapter_chars": len(adapt_ans),
            "ref_chars": len(ref),
        }
        results.append(rec)
        with open(jsonl_path, "a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        emit(
            event="gen", index=i, total=len(rows), id=rec["id"], task=rec["task"],
            base_tokens=base_toks, adapter_tokens=adapt_toks,
            base_sec=rec["base_sec"], adapter_sec=rec["adapter_sec"],
            sim_ref_base=rec["sim_ref_base"], sim_ref_adapter=rec["sim_ref_adapter"],
            elapsed_sec=round(time.time() - t0, 1),
            vram_alloc_gb=round(torch.cuda.memory_allocated() / 1024**3, 2),
        )
        write_markdown(md_path, results, summary_score, args, t0)

    # --- 3) итоги ---
    summary = {
        "adapter": str(adapter_dir),
        "val": args.val,
        "generated": len(results),
        "load_sec": load_sec,
        "total_sec": round(time.time() - t0, 1),
        "score": summary_score,
        "generation": None,
    }
    if results:
        by_task = defaultdict(list)
        for x in results:
            by_task[x["task"]].append(x)
        task_stats = {}
        for task, items in sorted(by_task.items()):
            task_stats[task] = {
                "n": len(items),
                "sim_base": round(sum(x["sim_ref_base"] for x in items) / len(items), 4),
                "sim_adapter": round(sum(x["sim_ref_adapter"] for x in items) / len(items), 4),
                "len_base": round(sum(x["base_chars"] for x in items) / len(items), 1),
                "len_adapter": round(sum(x["adapter_chars"] for x in items) / len(items), 1),
                "len_ref": round(sum(x["ref_chars"] for x in items) / len(items), 1),
                "adapter_closer": sum(1 for x in items if x["sim_ref_adapter"] > x["sim_ref_base"]),
                "base_closer": sum(1 for x in items if x["sim_ref_base"] > x["sim_ref_adapter"]),
                "tie": sum(1 for x in items if x["sim_ref_adapter"] == x["sim_ref_base"]),
            }
        summary["generation"] = {
            "sim_base": round(sum(x["sim_ref_base"] for x in results) / len(results), 4),
            "sim_adapter": round(sum(x["sim_ref_adapter"] for x in results) / len(results), 4),
            "adapter_closer": sum(1 for x in results if x["sim_ref_adapter"] > x["sim_ref_base"]),
            "base_closer": sum(1 for x in results if x["sim_ref_base"] > x["sim_ref_adapter"]),
            "tie": sum(1 for x in results if x["sim_ref_adapter"] == x["sim_ref_base"]),
            "mean_len_base": round(sum(x["base_chars"] for x in results) / len(results), 1),
            "mean_len_adapter": round(sum(x["adapter_chars"] for x in results) / len(results), 1),
            "mean_len_ref": round(sum(x["ref_chars"] for x in results) / len(results), 1),
            "by_task": task_stats,
        }
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
    write_markdown(md_path, results, summary_score, args, t0, final=True)
    emit(event="done", elapsed_sec=round(time.time() - t0, 1),
         sim_base=(summary["generation"] or {}).get("sim_base"),
         sim_adapter=(summary["generation"] or {}).get("sim_adapter"))


def write_markdown(path: Path, results: list[dict], summary_score, args, t0: float, final: bool = False) -> None:
    lines = []
    lines.append("# Сравнение base vs LoRA-адаптер на instruction_val.jsonl\n")
    lines.append(f"- Обновлено: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} (прошло {time.time() - t0:.0f} c)")
    lines.append(f"- Адаптер: `{args.adapter}`")
    lines.append(f"- Режим генерации: greedy, max_new_tokens={args.max_new_tokens}")
    lines.append(f"- Готово примеров: {len(results)}" + (" (ФИНАЛ)" if final else "") + "\n")
    if summary_score:
        s = summary_score
        lines.append("## Assistant-only NLL/accuracy на эталоне (4-bit)\n")
        lines.append("| Модель | loss | token_acc |")
        lines.append("|---|---|---|")
        lines.append(f"| base | {s['base_loss']:.4f} | {s['base_acc']:.2%} |")
        lines.append(f"| adapter | {s['adapter_loss']:.4f} | {s['adapter_acc']:.2%} |")
        lines.append(f"\nАдаптер лучше по loss в {s['adapter_better_loss']}/{s['n']} примерах, по token_acc — в {s['adapter_better_acc']}/{s['n']}.\n")
    if results:
        n = len(results)
        lines.append("## Сходство с эталоном (SequenceMatcher, 0..1) и длина\n")
        lines.append("| | base | adapter | эталон |")
        lines.append("|---|---|---|---|")
        lines.append(
            f"| среднее сходство | {sum(x['sim_ref_base'] for x in results) / n:.4f} | "
            f"{sum(x['sim_ref_adapter'] for x in results) / n:.4f} | — |"
        )
        lines.append(
            f"| средняя длина, символов | {sum(x['base_chars'] for x in results) / n:.1f} | "
            f"{sum(x['adapter_chars'] for x in results) / n:.1f} | {sum(x['ref_chars'] for x in results) / n:.1f} |"
        )
        lines.append(
            f"\nБлиже к эталону: adapter в {sum(1 for x in results if x['sim_ref_adapter'] > x['sim_ref_base'])} примерах, "
            f"base в {sum(1 for x in results if x['sim_ref_base'] > x['sim_ref_adapter'])}, "
            f"равно в {sum(1 for x in results if x['sim_ref_base'] == x['sim_ref_adapter'])}.\n"
        )
        per_task = defaultdict(list)
        for x in results:
            per_task[x.get("task") or "?"].append(x)
        lines.append("| задача | n | sim base | sim adapter | len ref | len base | len adapter |")
        lines.append("|---|---|---|---|---|---|---|")
        for task, items in sorted(per_task.items()):
            k = len(items)
            lines.append(
                f"| {task} | {k} | {sum(x['sim_ref_base'] for x in items) / k:.4f} | "
                f"{sum(x['sim_ref_adapter'] for x in items) / k:.4f} | "
                f"{sum(x['ref_chars'] for x in items) / k:.0f} | "
                f"{sum(x['base_chars'] for x in items) / k:.0f} | "
                f"{sum(x['adapter_chars'] for x in items) / k:.0f} |"
            )
        lines.append("")
    for x in results:
        lines.append("---\n")
        lines.append(f"## {x['index']}. `{x['id']}` — {x.get('task')} ({x.get('source_type')})\n")
        lines.append(
            f"`{x.get('title')}` | public={x.get('public')} | sim_ref: base={x['sim_ref_base']} adapter={x['sim_ref_adapter']} | "
            f"длина: эталон {x['ref_chars']}, base {x['base_chars']}, adapter {x['adapter_chars']}\n"
        )
        p = prompt_messages(x["messages"])
        for m in p:
            label = "SYSTEM" if m["role"] == "system" else "USER"
            lines.append(f"**{label}:**\n\n```text\n{m['content']}\n```\n")
        lines.append(f"**ЭТАЛОН:**\n\n```text\n{x['reference']}\n```\n")
        lines.append(f"**БЕЗ АДАПТЕРА (base):**\n\n```text\n{x['base']}\n```\n")
        lines.append(f"**С АДАПТЕРОМ:**\n\n```text\n{x['adapter']}\n```\n")
    tmp = path.with_suffix(".md.tmp")
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    os.replace(tmp, path)


if __name__ == "__main__":
    main()
