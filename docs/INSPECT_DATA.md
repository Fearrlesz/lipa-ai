# Как смотреть внутрянку пайплайна

Всё, что происходит с текстом, лежит локально в `data\` (папка в `.gitignore`).
Текст в публичный GitHub не попадает — туда идут только скрипты и документация.

## 1. Где что лежит

| Этап | Файл | Что внутри |
|---|---|---|
| Оригинал | `data\raw\<тип>\<slug>_raw.txt` | Текст как получен, без изменений |
| Чистовик | `data\processed\<тип>\<slug>_clean.txt` | Текст после минимальной чистки |
| Метаданные | `data\processed\<тип>\<slug>_clean_meta.json` | `public`, автор, тип, `document_id` |
| Журнал правок | `data\edits\<тип>\<slug>_edits.md` | Что и зачем изменено |
| Фрагменты | `data\processed\chunks\<тип>\<slug>_clean.jsonl` | Кусок текста ≤ 700 токенов + `chunk_index`, `num_chunks`, `tokens`, `text` |
| SFT-примеры | `data\processed\sft\all.jsonl` | `messages` (user + assistant), `total_tokens` после chat template, `chunk_tokens`, `group_key` |
| Train / val | `data\processed\sft\train.jsonl`, `val.jsonl` | То же, разбито по `group_key` (целые документы) |

## 2. Смотреть записи, токены и chat template

Для этого есть `scripts\inspect_data.py`. Запускать из `C:\ai-finetune`:

```powershell
Set-Location C:\ai-finetune
$py = ".\.venv\Scripts\python.exe"

# Список записей без текста: тип, public, фрагмент, токены, длина, group_key
& $py -X utf8 scripts\inspect_data.py data\processed\chunks\scenarios\dogville_razbor_clean.jsonl --list
& $py -X utf8 scripts\inspect_data.py data\processed\sft\all.jsonl --list

# Одна запись целиком (текст + метаданные), нумерация с 1
& $py -X utf8 scripts\inspect_data.py data\processed\sft\all.jsonl --record 5

# Как выглядит чат после шаблона Qwen и сколько токенов у user/assistant/служебных
& $py -X utf8 scripts\inspect_data.py data\processed\sft\all.jsonl --record 5 --render-chat

# Таблица токенов assistant-сообщения: индекс, token_id, кусочек текста, декод
& $py -X utf8 scripts\inspect_data.py data\processed\sft\all.jsonl --record 5 --tokens --limit 40

# Следующая порция токенов
& $py -X utf8 scripts\inspect_data.py data\processed\sft\all.jsonl --record 5 --tokens --start 40 --limit 40

# Токены всего chat template (видны и служебные токены ролей)
& $py -X utf8 scripts\inspect_data.py data\processed\sft\all.jsonl --record 5 --tokens --full-chat --limit 40

# Сохранить отчёт в файл (удобно открыть в редакторе)
& $py -X utf8 scripts\inspect_data.py data\processed\sft\all.jsonl --record 5 --render-chat `
  --out data\journal\inspect_record_05.txt
```

Полезные ключи:

- `--role user|assistant` — какое сообщение SFT токенизировать (по умолчанию `assistant`);
- `--start`, `--end`, `--limit` — диапазон токенов (0-based, `end` не включается);
- `--out <файл>` — писать отчёт в UTF-8-файл вместо консоли (если PowerShell портит кириллицу);
- `--list` — только метаданные, без текста.

Важно: у Qwen байтовый BPE, поэтому в таблице токенов колонка `token` показывает
читаемый вид кусочка (`РА`, `ЛЬ`, ` Ф`), а `decoded` — его декод. Сырые строки
словаря вроде `ÐłÐĲ` — это те же токены в байтовом представлении.

## 3. Как протекает обучение

`train.py` пишет файлы в `--output-dir` (и дублирует живой лог метрик в `train_metrics.jsonl`):

| Файл | Что внутри |
|---|---|
| `train_metrics.jsonl` (в корне проекта) | Живой JSONL: `step`, `loss`, `grad_norm`, `lr`, `token_accuracy`, `vram_*`, `step_time_sec`, `elapsed_sec` |
| `<output-dir>\metrics.jsonl` | То же для конкретного запуска |
| `<output-dir>\training_summary.json` | Итог: шаги, время, loss, память |
| `<output-dir>\eval_metrics.json` | `eval_loss`, `eval_accuracy` на val-файле |
| `<output-dir>\checkpoint-N\` | Состояние шага: адаптер, оптимизатор, `trainer_state.json` |
| `my_lora_adapter\` | Старый демо-адаптер (3 эпохи / 9 шагов), к реальным данным не относится |

Живой монитор GPU/метрик в отдельном окне:

```powershell
powershell -ExecutionPolicy Bypass -File C:\ai-finetune\monitor.ps1
```

Проверить адаптер после обучения можно через `infer.py` (см. `README.md`).

## 4. Что не выводить наружу

- Текст из `data\raw`, `data\processed` (кроме публичных материалов), `data\journal\PRIVATE_JOURNAL.md`, `data\consent.md`, `data\replacements.md`, `data\consents\`.
- Отчёты из `--out` по приватным записям. Это локальные файлы для исследования.
- В публичные docs/коммиты — только обезличенную статистику (числа, токены, типы).
