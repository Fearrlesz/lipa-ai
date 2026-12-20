# Липа AI / Лепесток — QLoRA-дообучение Qwen2.5-1.5B-Instruct

Локальное окружение для дообучения `Qwen/Qwen2.5-1.5B-Instruct` на RTX 3050 Laptop 6 ГБ VRAM.
Проект: журнал/исследование **«Липа»**, модель — **«Лепесток»**, репозиторий с кодом — **`lipa-ai`**.

> Важно: сценарии, присланный текст и приватные данные остаются локально и не публикуются.
> Публичный адаптер (если будет) обучается только на разрешённых к публикации данных.
> Лицензия пока не выбрана.

Документация:

- [`docs/PROJECT_LOG.md`](docs/PROJECT_LOG.md) — журнал проекта, результаты и следующие шаги
- [`docs/HOWTO_ADD_TEXTS.md`](docs/HOWTO_ADD_TEXTS.md) — полный цикл добавления текстов, согласий, правок и приватного журнала
- [`docs/INSPECT_DATA.md`](docs/INSPECT_DATA.md) — как посмотреть токены, фрагменты, SFT-примеры и лог обучения
- [`docs/DECISIONS.md`](docs/DECISIONS.md) — журнал решений (ADR)
- [`docs/DATASET_PLAN.md`](docs/DATASET_PLAN.md) — план датасета и разбиения
- [`docs/TG_CHANNEL.md`](docs/TG_CHANNEL.md) — план и черновики постов для Telegram
- [`docs/PUBLICATION_CHECKLIST.md`](docs/PUBLICATION_CHECKLIST.md) — чек-лист публикации

## Быстрый старт

### 1) Активация окружения (PowerShell)

```powershell
Set-Location "C:\ai-finetune"
.\.venv\Scripts\Activate.ps1
```

Если PowerShell блокирует запуск скриптов (ExecutionPolicy), включите Bypass **только для текущей сессии**:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

Или запускайте без активации, напрямую через интерпретатор venv:

```powershell
C:\ai-finetune\.venv\Scripts\python.exe train.py
```

### 2) Сухой прогон (1 шаг, длина 768)

```powershell
.\.venv\Scripts\python.exe train.py --max-steps 1
```

По умолчанию `--max-length 768`.

### 3) Полное демо-обучение

```powershell
.\.venv\Scripts\python.exe train.py
.\.venv\Scripts\python.exe train.py --epochs 3
```

`data.jsonl` — 20 демо-диалогов. Текущий `my_lora_adapter` обучен на 3 эпохи (9 шагов).

### 4) Обучение с валидацией и чекпоинтами

Сначала разбейте данные на train/val (по целым записям или группам):

```powershell
.\.venv\Scripts\python.exe scripts\split_dataset.py --input data.jsonl `
  --train-out data_train.jsonl --eval-out data_val.jsonl --eval-count 4 --seed 42
```

Затем запуск:

```powershell
.\.venv\Scripts\python.exe train.py `
  --data-file data_train.jsonl `
  --eval-file data_val.jsonl `
  --epochs 3 `
  --eval-steps 20 `
  --save-steps 20 `
  --save-total-limit 3 `
  --early-stopping-patience 2 `
  --max-length 768
```

Если `--eval-steps` и `--save-steps` не заданы (0), валидация и чекпоинты выполняются раз в эпоху.
При `--eval-file` автоматически включаются:

- `load_best_model_at_end=True`
- `metric_for_best_model="eval_loss"` (`greater_is_better=False`)
- сохранение лучшего адаптера в конце
- `eval_metrics.json` и `training_summary.json` в `--output-dir`

Чекпоинты лежат в `--output-dir` (`checkpoint-N`). Продолжить обучение:

```powershell
.\.venv\Scripts\python.exe train.py `
  --data-file data_train.jsonl --eval-file data_val.jsonl `
  --resume-from-checkpoint C:\ai-finetune\my_lora_adapter\checkpoint-20
```

### 4.1) Как добавлять свои тексты и резать их под лимит токенов

Папки (всё в `data/` исключено из git):

```text
data/raw/reviews/              # оригиналы рецензий (как получили)
data/raw/scenarios/            # оригиналы сценариев
data/raw/external_consented/   # присланные тексты с согласия
data/raw/cinephilium/          # материалы Cinephilium
data/processed/reviews/        # очищенные рецензии (.txt/.md)
data/processed/scenarios/      # очищенные сценарии
data/processed/external_consented/  # очищенные присланные тексты (с согласия)
data/processed/chunks/         # нарезанные фрагменты JSONL (результат)
data/consent.md                # локальные записи согласий (в git не попадает)
```

Порядок:

1. Сохраните текст в UTF-8 как `.txt`/`.md` в `data/processed/<тип>/` (например, `data/processed/reviews/taina_reki_suchzhou_clean.txt`).
2. При желании положите рядом `<имя>_meta.json`: `{"title": "...", "public": true, "source": "..."}`. Для присланных чужих текстов по умолчанию `public: false`, а согласие фиксируйте в `data\consent.md`.
3. Нарежьте на фрагменты:

```powershell
.\.venv\Scripts\python.exe scripts\prepare_texts.py --max-tokens 700
```

Скрипт считает токены токенизатором Qwen, режет по абзацам/предложениям (длинные предложения — по токенам) и пишет `data/processed/chunks/<тип>/<имя>.jsonl`. В консоль выводится только статистика, без содержимого.

Пример: рецензия «Тайна реки Сучжоу» — 1224 токена, разбита на 2 фрагмента (635 и 589 токенов) при `--max-tokens 700`.

Важно: лимит `768` — это лимит **одного обучающего примера**, а не всего датасета. Один длинный текст режется на много фрагментов; модель видит их по очереди на разных шагах. Фрагменты `chunks/*.jsonl` — промежуточный формат; перед обучением из них делаются `messages`-примеры (промпт + ответ), которые и подаются в `--data-file`.

4. Упакуйте фрагменты в `messages`-примеры:

```powershell
.\.venv\Scripts\python.exe scripts\chunks_to_sft.py `
  --input data\processed\chunks\reviews `
  --output data\processed\sft\reviews.jsonl
```

По умолчанию инструкция — «Напиши фрагмент текста в стиле проекта «Липа».». Её можно заменить:

```powershell
.\.venv\Scripts\python.exe scripts\chunks_to_sft.py `
  --input data\processed\chunks\scenarios `
  --output data\processed\sft\scenarios.jsonl `
  --instruction "Продолжи сцену в стиле проекта «Липа»." `
  --system-prompt "Ты — помощник сценариста журнала «Липа»."
```

Скрипт проверяет каждый пример после применения chat template (по умолчанию `<= 768` токенов) и пишет поле `group_key` (идентификатор документа). Если пример не влезает, скрипт остановится с ошибкой, а не обрежет текст молча.

5. Train/val делите **по целым документам**, а не по фрагментам:

```powershell
.\.venv\Scripts\python.exe scripts\split_dataset.py `
  --input data\processed\sft\all.jsonl `
  --train-out data\processed\sft\train.jsonl `
  --eval-out data\processed\sft\val.jsonl `
  --group-key group_key --eval-count 1 --seed 42
```

При `--group-key` параметр `--eval-count` означает число **документов** (групп), а не записей. Для одного документа разбиение по группам невозможно — нужно минимум 2 документа. Дальше запускайте `train.py --data-file ... --eval-file ...`, как в разделе 4.

### 5) Наблюдение за обучением в реальном времени (два окна PowerShell)

Оба окна открываются в `C:\ai-finetune`. Чтобы монитор видел метрики, `--metrics-file` в `train.py` и `-MetricsFile` в `monitor.ps1` должны указывать на **один и тот же файл** — одинаковый полный путь. `monitor.ps1` не ищет файл сам, а читает только переданный в `-MetricsFile` (по умолчанию `C:\ai-finetune\train_metrics.jsonl`). Если `train.py` пишет метрики в папку запуска, передайте этот же путь в монитор; иначе монитор будет показывать только `nvidia-smi`, без шагов обучения и валидации.

Ниже — воспроизводимый проверочный запуск (1 шаг оптимизатора, демо-данные, `max_length=768`). Папку запуска можно взять любую; здесь она совпадает с фактическим прогоном 2026-12-20.

Окно 1 — обучение (метрики и консольный лог сохраняются в папке запуска):

```powershell
Set-Location C:\ai-finetune
$run = "C:\ai-finetune\adapters\cuda-smoke-20261220-152504"
New-Item -ItemType Directory -Path $run -Force | Out-Null
.\.venv\Scripts\python.exe -X utf8 train.py `
  --data-file data_train_demo.jsonl `
  --eval-file data_val_demo.jsonl `
  --max-steps 1 `
  --max-length 768 `
  --eval-steps 1 `
  --save-steps 1 `
  --output-dir "$run" `
  --metrics-file "$run\train_metrics.jsonl" *> "$run\train_console.log"
"Exit code: $LASTEXITCODE"
```

Окно 2 — живой монитор GPU и метрик (обновление каждые ~1.5 с; `-MetricsFile` указывает на тот же файл, что и `--metrics-file` в окне 1):

```powershell
powershell -ExecutionPolicy Bypass -File C:\ai-finetune\monitor.ps1 -MetricsFile "C:\ai-finetune\adapters\cuda-smoke-20261220-152504\train_metrics.jsonl"
```

Монитор работает до `Ctrl+C`: запустите его до старта обучения и остановите вручную после завершения `train.py`. Чтобы сохранить его вывод в файл:

```powershell
$run = "C:\ai-finetune\adapters\cuda-smoke-20261220-152504"
powershell -ExecutionPolicy Bypass -File C:\ai-finetune\monitor.ps1 -MetricsFile "$run\train_metrics.jsonl" *> "$run\monitor.log"
```

Монитор печатает:

- строки обучения: `loss`, `grad_norm`, `lr`, `tok_acc`, VRAM;
- строки валидации: `eval_loss`, `eval_tok_acc`;
- события сохранения чекпоинтов;
- загрузку GPU/VRAM/температуру/мощность из `nvidia-smi`.

Если в окне монитора кракозябры — выполните `chcp 65001` перед запуском.

#### Признаки успешного проверочного прогона

- `train.py` завершился с кодом `0` (`Exit code: 0` в окне 1; при необходимости сохраните код в `train_exit_code.txt`).
- В `train_console.log` есть строка `[step 1/1] loss=...` и финальная строка `Готово. Адаптер, чекпоинты и сводка сохранены в: ...`.
- В `monitor.log` есть строки `ОБУЧЕНИЕ step 1/1`, `ВАЛИДАЦИЯ step 1/1`, `ЧЕКПОИНТ step 1` и ещё одна `ВАЛИДАЦИЯ` после финальной проверки.
- В `train_metrics.jsonl` 4 записи: `phase="train"` (шаг 1/1), `phase="eval"` (валидация на шаге 1), `event="checkpoint"` (`checkpoint-1`) и ещё одна `phase="eval"` (финальная валидация); поля `loss` и `eval_loss` заполнены, `vram_peak_gb` — около `1.98`.
- В папке запуска лежат файлы адаптера: `adapter_config.json`, `adapter_model.safetensors`, `tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja`, `training_args.bin`, а также `eval_metrics.json` и `training_summary.json`.
- В `training_summary.json`: `max_length: 768`, `assistant_only_loss: true`, `best_checkpoint` указывает на `checkpoint-1`, в `log_history` ровно один шаг обучения.
- Папка `checkpoint-1` содержит `adapter_config.json`, `adapter_model.safetensors`, `optimizer.pt`, `scheduler.pt`, `rng_state.pth`, `scaler.pt`, `trainer_state.json` и файлы токенизатора.
- `infer.py --adapter <папка запуска> --prompt "Привет! Как дела?"` завершился с кодом `0`; в выводе есть блоки `БЕЗ адаптера:` и `С адаптером:`, строка `[VRAM: ...]` и `Готово.`. Подключение адаптера подтверждается тем, что ответы с адаптером и без него различаются.

### 6) Проверка адаптера: `infer.py`

Сравнивает ответы базовой Qwen2.5-1.5B-Instruct (4-bit) и модели с LoRA-адаптером:

```powershell
.\.venv\Scripts\python.exe infer.py
.\.venv\Scripts\python.exe infer.py --prompt "Привет! Как дела?" --prompt "Что такое список в Python?"
.\.venv\Scripts\python.exe infer.py --max-new-tokens 256 --do-sample
```

По умолчанию вывод жадный; `--do-sample` включает temperature=0.7/top_p=0.9.
Результат последнего запуска сохраняется в `infer_last.log`.

### 7) Интерактивный чат: `chat.py`

Диалог с базовой Qwen2.5-1.5B-Instruct (4-bit) и LoRA-адаптером, история хранится в памяти:

```powershell
Set-Location C:\ai-finetune
.\.venv\Scripts\python.exe -X utf8 chat.py --adapter .\adapters\baseline_v1
```

По умолчанию ответ печатается потоково, включено сэмплирование (`temperature=0.7`, `top_p=0.9`), лимит ответа — 192 токена, контекста — 2048 токенов. Полезные опции:

```powershell
.\.venv\Scripts\python.exe -X utf8 chat.py --max-new-tokens 256 --temperature 0.6
.\.venv\Scripts\python.exe -X utf8 chat.py --greedy
.\.venv\Scripts\python.exe -X utf8 chat.py --system "Ты — помощник сценариста проекта «Липа»."
```

Команды в чате: `/clear` (очистить историю), `/help`, `/exit` (или `/quit`). Путь к адаптеру можно сменить через `--adapter`; без него используется `adapters\baseline_v1`. История не сохраняется на диск.

### 8) Если не хватает VRAM (OOM)

```powershell
# закройте лишние браузеры/тяжёлые приложения (они держат ~1.5 ГБ VRAM)
nvidia-smi
.\.venv\Scripts\python.exe train.py --max-steps 1 --max-length 512
.\.venv\Scripts\python.exe train.py --max-steps 1 --max-length 384
.\.venv\Scripts\python.exe train.py --max-steps 1 --max-length 256
```

Проверочный прогон 2026-12-20 на `--max-length 768` (`assistant_only_loss=True`, 1 шаг) прошёл: peak `1.98 ГБ` allocated, `3.22 ГБ` занято процессом на GPU; `--max-length 512` не понадобился.

## Что делает `train.py`

- `MODEL_ID` по умолчанию `Qwen/Qwen2.5-1.5B-Instruct`; можно переопределить `--model-id`.
- `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` — уменьшение фрагментации VRAM.
- `USE_HUB_KERNELS=0` + `use_kernels=False` — отключает автозагрузку liger-kernels (на Windows нет `triton`).
- `BitsAndBytesConfig`: `load_in_4bit=True`, `nf4`, `double_quant=True`, `compute_dtype=float16`.
- `prepare_model_for_kbit_training` + `model.config.use_cache = False`.
- `LoraConfig`: `r=16`, `alpha=32`, `dropout=0.05`, target modules:
  `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`.
- `SFTConfig`/`SFTTrainer`: `batch_size=1`, `gradient_accumulation_steps=8`,
  gradient/activation checkpointing, `optim="paged_adamw_8bit"`, `max_length=768` по умолчанию,
  `fp16=True`, `bf16=False`, `use_cache=False`, `report_to="none"`, `seed=42`.
- Loss только по ответам ассистента: датасет подаётся как `messages`, включён
  `assistant_only_loss=True` (TRL training chat template Qwen2.5 с `{% generation %}`);
  инструкция/промпт и служебные токены шаблона замаскированы `-100` в train и eval.
- `--data-file` — JSONL с `{"messages":[...]}`; `--eval-file` — валидация.
- `training_summary.json` фиксирует `assistant_only_loss: true`.
- Адаптер сохраняется в `C:\ai-finetune\my_lora_adapter` (там же токенизатор).
- `LiveMetricsCallback` печатает метрики в консоль и пишет `train_metrics.jsonl`.
  Поля обучения: `phase, step, total_steps, epoch, loss, grad_norm, lr, token_accuracy,
  num_tokens, vram_alloc_gb, vram_peak_gb, vram_used_gb, step_time_sec, elapsed_sec`.
  Для валидации: `phase="eval"`, `eval_loss`, `eval_token_accuracy`.
  Для чекпоинтов: `event="checkpoint"`, `checkpoint`.
- `monitor.ps1` — отдельное окно с `nvidia-smi` + хвост файла из `-MetricsFile` (по умолчанию `C:\ai-finetune\train_metrics.jsonl`). Если в `train.py` задан другой `--metrics-file`, в монитор нужно передать тот же путь.
- `infer.py` загружает базу в 4-bit, подключает адаптер через `PeftModel` и сравнивает
  ответы с `model.disable_adapter()` (база) и с адаптером.
- `chat.py` — интерактивный чат с адаптером: потоковый вывод, история в памяти,
  `/clear` и `/exit`, обрезка контекста, `--greedy` / `--system` / `--adapter`.

## Текущие результаты (демо)

- Проверочный CUDA smoke-запуск 2026-12-20 (`assistant_only_loss=True`, 1 шаг, `max_length=768`,
  16 train / 4 val из `data_train_demo.jsonl` / `data_val_demo.jsonl`): train loss `1.1794`,
  eval loss `1.0254`, eval token accuracy `0.7755`, peak VRAM `1.98 ГБ` allocated
  (занято на GPU до `3.55 ГБ` из `6.0 ГБ`). Сохранены `checkpoint-1`, файлы адаптера,
  `eval_metrics.json` и `training_summary.json` в `adapters\cuda-smoke-20261220-152504\`.
  `infer.py` с этим адаптером на промпте «Привет! Как дела?» завершился с кодом 0: адаптер
  загружается, ответы с адаптером и без различаются. Логи прогона: `train_console.log`,
  `monitor.log`, `infer_smoke.log` в той же папке; подробности — в `docs/PROJECT_LOG.md`.
- 20 примеров, 3 эпохи = 9 шагов (лосс по всей последовательности, до перехода на
  `assistant_only_loss=True`): loss `3.1327 → 0.6892` (шаг 8) → `0.7672` (шаг 9),
  token accuracy до `0.8471`.
- VRAM: peak `2.0 ГБ` allocated, занято на GPU `~4.4–5.1 ГБ` (с браузерами).
- `max_length=512` для этого прогона; `768` проверено отдельным smoke-тестом с eval
  (до перехода на `assistant_only_loss=True`): train loss `3.2144`, eval loss `2.5014`,
  eval token accuracy `0.6138`, peak `1.98 ГБ` allocated.
- Resume с `checkpoint-1` проверен: продолжение до 2 шагов, `eval_loss=1.9772`,
  `eval_token_accuracy=0.6577`, чекпоинт `checkpoint-2` сохранён.
- Обычный путь без eval на 768 проверен: 1 шаг, loss `3.1327`, peak `1.98 ГБ` allocated.
- `infer.py`: адаптер подключается и меняет стиль/язык ответов; на 20 примерах это
  в основном подстройка стиля, а не содержательное обучение.

## Использование адаптера после обучения

```python
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base = "Qwen/Qwen2.5-1.5B-Instruct"
adapter = r"C:\ai-finetune\my_lora_adapter"

tokenizer = AutoTokenizer.from_pretrained(adapter)
model = AutoModelForCausalLM.from_pretrained(
    base, torch_dtype=torch.float16, device_map={"": 0}, use_kernels=False
)
model = PeftModel.from_pretrained(model, adapter)

messages = [{"role": "user", "content": "Привет! Как дела?"}]
inputs = tokenizer.apply_chat_template(
    messages, add_generation_prompt=True, return_tensors="pt"
).to(model.device)
out = model.generate(inputs, max_new_tokens=128, do_sample=True, temperature=0.7)
print(tokenizer.decode(out[0][inputs.shape[1]:], skip_special_tokens=True))
```

## Пересоздание окружения с нуля

```powershell
winget install --id Python.Python.3.11 -e --scope user --accept-source-agreements --accept-package-agreements
New-Item -ItemType Directory -Path C:\ai-finetune -Force | Out-Null
Set-Location C:\ai-finetune
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip setuptools wheel
.\.venv\Scripts\python.exe -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
.\.venv\Scripts\python.exe -m pip install transformers datasets peft accelerate bitsandbytes trl sentencepiece protobuf
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Проверка:

```powershell
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
.\.venv\Scripts\python.exe -c "import transformers, peft, bitsandbytes, trl, datasets; print('imports ok', bitsandbytes.__version__)"
```

## Диагностика проблем

- **`ModuleNotFoundError: No module named 'triton'`** — это не bitsandbytes.
  В transformers 5.x автоподгрузка hub-kernels (liger-kernels) требует triton.
  В `train.py` уже выключено: `USE_HUB_KERNELS=0` + `use_kernels=False`.
  Если запускаете свой скрипт — задайте `$env:USE_HUB_KERNELS="0"` до запуска.
- **`expandable_segments not supported on this platform`** — безобидное предупреждение
  PyTorch на Windows; на работу не влияет.
- **CUDA out of memory** — закройте браузеры (проверьте `nvidia-smi`), используйте
  `--max-length 512/384/256`, не запускайте другие GPU-приложения.
- **Ошибки bitsandbytes (DLL / `bitsandbytes` cuda)** — проверьте:
  `.\.venv\Scripts\python.exe -c "import bitsandbytes as bnb; print(bnb.__version__)"`
  и наличие `*.dll` в `C:\ai-finetune\.venv\Lib\site-packages\bitsandbytes\`.
  При необходимости переустановите: `.\.venv\Scripts\python.exe -m pip install --force-reinstall bitsandbytes==0.51.0`.
- **Кракозябры/UnicodeEncodeError в логах** — скрипт сам переключает stdout на UTF-8;
  при ручном запуске можно задать `$env:PYTHONUTF8="1"`.
- **Долгая загрузка модели** — первый запуск скачивает ~3 ГБ в `~/.cache/huggingface`.

## Заметки для Qwen2.5-3B (позже)

Для 3B в 4-bit веса занимают ~2 ГБ VRAM; на 6 ГБ реально с `batch_size=1`,
`gradient_accumulation_steps=8` и `--max-length 256–384`. Используйте `--model-id`,
следите за свободной VRAM (`nvidia-smi`) и при OOM уменьшайте длину.

## Публикация

- GitHub `lipa-ai`: только код и документация, без данных, весов, логов и `.venv`.
- HF: публичный адаптер (если будет) и model card; датасет — только статья/свои рецензии и только по решению.
- Перед публикацией — чек-лист `docs/PUBLICATION_CHECKLIST.md`.
