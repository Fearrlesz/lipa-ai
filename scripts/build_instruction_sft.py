"""Build conversational SFT records from curated instructions and answers."""

import argparse
import json
import random
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
PROMPTS = ROOT / "instruction_data" / "prompts.json"
EXAMPLES = ROOT / "instruction_data" / "examples.jsonl"
MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"


def load_prompt_bank(path: Path) -> dict:
    bank = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(bank, dict) or not bank:
        raise ValueError(f"{path}: ожидается непустой объект задач")
    for task, prompts in bank.items():
        if not isinstance(prompts, dict):
            raise ValueError(f"{path}: неверный формат задачи {task}")
        for field in ("instructions", "system_prompts"):
            items = prompts.get(field)
            if not isinstance(items, list) or not items or not all(
                isinstance(item, str) and item.strip() for item in items
            ):
                raise ValueError(f"{path}: {task}.{field} должен содержать непустые строки")
            if len({item.strip() for item in items}) != len(items):
                raise ValueError(f"{path}: повторы в {task}.{field}")
    return bank


def read_examples(path: Path, prompt_bank: dict) -> list[dict]:
    required = ("id", "group_key", "task", "brief", "context", "answer")
    records = []
    ids = set()
    with path.open(encoding="utf-8-sig") as source:
        for number, line in enumerate(source, 1):
            if not line.strip():
                continue
            location = f"{path}:{number}"
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{location}: {exc.msg}") from exc
            if not isinstance(record, dict):
                raise ValueError(f"{location}: ожидается объект JSON")
            for field in required:
                value = record.get(field)
                if not isinstance(value, str) or not value.strip():
                    raise ValueError(f"{location}: поле {field} должно быть непустой строкой")
                record[field] = value.strip()
            if record["id"] in ids:
                raise ValueError(f"{location}: повтор ID {record['id']}")
            if record["task"] not in prompt_bank:
                raise ValueError(f"{location}: неизвестная задача {record['task']}")
            if "public" in record and not isinstance(record["public"], bool):
                raise ValueError(f"{location}: public должен быть true или false")
            ids.add(record["id"])
            records.append(record)
    if not records:
        raise ValueError(f"{path}: нет примеров")
    return records


def render_records(examples: list[dict], bank: dict, seed: int, system_mode: str) -> list[dict]:
    rng = random.Random(seed)
    instruction_order = {}
    for task in sorted(bank):
        indices = list(range(len(bank[task]["instructions"])))
        rng.shuffle(indices)
        instruction_order[task] = indices

    task_counts = Counter()
    system_counts = Counter()
    records = []
    for example in examples:
        task = example["task"]
        index = task_counts[task]
        task_counts[task] += 1
        variants = instruction_order[task]
        variant = variants[index % len(variants)]
        prefix = bank[task]["instructions"][variant].strip()

        messages = []
        if system_mode == "with" or (system_mode == "mixed" and index % 2 == 0):
            options = bank[task]["system_prompts"]
            choice = system_counts[task] % len(options)
            system_counts[task] += 1
            messages.append({"role": "system", "content": options[choice].strip()})
        user_content = "\n\n".join((prefix, example["brief"], example["context"]))
        messages.append({"role": "user", "content": user_content})
        messages.append({"role": "assistant", "content": example["answer"]})

        record = {key: value for key, value in example.items() if key not in {"brief", "context", "answer"}}
        record["instruction_variant"] = variant + 1
        record["messages"] = messages
        records.append(record)
    return records


def dialogue_token_count(messages: list[dict], tokenizer, template: str, max_length: int, label: str) -> int:
    if not isinstance(messages, list) or not messages or any(
        not isinstance(message, dict)
        or not isinstance(message.get("role"), str)
        or not isinstance(message.get("content"), str)
        for message in messages
    ):
        raise ValueError(f"{label}: messages должен содержать сообщения с текстовыми role и content")
    if not any(message["role"] == "assistant" and message["content"].strip() for message in messages):
        raise ValueError(f"{label}: нужен непустой ответ ассистента")
    encoding = tokenizer.apply_chat_template(
        messages,
        chat_template=template,
        tokenize=True,
        return_dict=True,
        return_assistant_tokens_mask=True,
    )
    ids = encoding["input_ids"]
    mask = encoding.get("assistant_masks", [])
    if len(ids) > max_length:
        raise ValueError(f"{label}: {len(ids)} токенов при лимите {max_length}")
    if len(ids) != len(mask) or not any(mask):
        raise ValueError(f"{label}: пустая или некорректная маска ответа")
    return len(ids)


def check_tokens(records: list[dict], model_id: str, max_length: int) -> None:
    from transformers import AutoTokenizer
    from trl.chat_template_utils import get_training_chat_template

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    template = get_training_chat_template(tokenizer, require_prefix_preservation=False)
    for record in records:
        record["total_tokens"] = dialogue_token_count(
            record["messages"], tokenizer, template, max_length, record["id"]
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=EXAMPLES)
    parser.add_argument("--prompts", type=Path, default=PROMPTS)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--system", choices=("mixed", "with", "without"), default="mixed")
    parser.add_argument("--check-tokens", action="store_true")
    parser.add_argument("--model-id", default=MODEL_ID)
    parser.add_argument("--max-length", type=int, default=768)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.output.resolve() in {args.input.resolve(), args.prompts.resolve()}:
        parser.error("--output должен отличаться от входных файлов")
    if args.max_length <= 0:
        parser.error("--max-length должен быть положительным")
    try:
        bank = load_prompt_bank(args.prompts)
        examples = read_examples(args.input, bank)
        records = render_records(examples, bank, args.seed, args.system)
        if args.check_tokens:
            check_tokens(records, args.model_id, args.max_length)

        output = "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        mode = "w" if args.overwrite else "x"
        with args.output.open(mode, encoding="utf-8", newline="\n") as stream:
            stream.write(output)
    except (OSError, ValueError, ImportError) as exc:
        parser.exit(1, f"Ошибка сборки: {exc}\n")

    print(f"Examples: {len(records)}, groups: {len({record['group_key'] for record in records})}")
    print(f"By task: {dict(Counter(record['task'] for record in records))}")
    with_system = sum(record["messages"][0]["role"] == "system" for record in records)
    print(f"With system: {with_system}, without system: {len(records) - with_system}")


if __name__ == "__main__":
    main()
