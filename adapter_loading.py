"""Shared base-model and tokenizer loading for the chat and comparison CLIs."""

from pathlib import Path

import torch
from peft import PeftConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


def load_adapter(adapter_path: str):
    config = PeftConfig.from_pretrained(adapter_path)
    model_id = config.base_model_name_or_path
    if not model_id:
        raise SystemExit(f"В конфигурации адаптера {adapter_path} не указана базовая модель")
    revision = config.revision
    print(f"Модель: {model_id} (4-bit) | Ревизия: {revision or 'по умолчанию'} | Адаптер: {adapter_path}")

    tokenizer_dir = Path(adapter_path)
    if (tokenizer_dir / "tokenizer_config.json").is_file():
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir, trust_remote_code=True)
    else:
        tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    base = AutoModelForCausalLM.from_pretrained(
        model_id,
        revision=revision,
        quantization_config=quantization,
        device_map={"": 0},
        dtype=torch.float16,
        trust_remote_code=True,
        use_kernels=False,
    )
    model = PeftModel.from_pretrained(base, adapter_path)
    model.eval()
    return model, tokenizer
