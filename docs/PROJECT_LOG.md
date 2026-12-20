# Журнал проекта «Липа» / модель «Лепесток»

Дата обновления: 2026-12-20
Статус: локальный QLoRA-пайплайн работает; собран инструкционный набор на реальных источниках (150 пар, 39 документов); проведён диагностический прогон 2 эпохи на 130/20 (лучший — `checkpoint-17`, eval loss 1.4410) и сравнение base vs адаптер на 20 val-примерах (loss 1.688 → 1.441); публичный адаптер пока не обучен.

## 1. Цель

Локальный помощник сценариста на базе `Qwen/Qwen2.5-1.5B-Instruct`:

- хорошо владеет русским языком;
- помогает сценаристу: продолжение сцен, диалоги, ремарки, разбор структуры, редактура;
- примерно **10%** обучения — материалы проекта Cinephilium (термины, логика критериев, «Кадрик», выводы из статьи);
- кинокритик как отдельная роль **не нужен**;
- сценарии и приватные данные **не публикуются**; публичный адаптер (если будет) обучается только на разрешённых к публикации данных.

## 2. Имена и площадки

| Сущность | Значение |
|---|---|
| Журнал / исследовательский проект | **Липа** |
| Модель | **Лепесток** |
| GitHub-репозиторий с кодом | `lipa-ai` (новый; существующий `lipa` — сайт журнала, его не трогаем) |
| HF-модель (план) | `Fearrlesz/lepestok-1.5b-lora` (проверить занятость имени) |
| HF-датасет (опционально) | `Fearrlesz/lipa-dataset` (только статья и свои рецензии, если решим публиковать) |
| Лицензия | пока не выбрана, решение отложено |

## 3. Окружение

- Рабочая папка: `C:\ai-finetune`
- Python: 3.11.9, виртуальное окружение `C:\ai-finetune\.venv`
- GPU: NVIDIA GeForce RTX 3050 Laptop, 6 ГБ VRAM
- Драйвер: 596.53, CUDA 13.2
- Стек: PyTorch 2.6.0+cu124, transformers 5.27.1, peft 0.22.0, bitsandbytes 0.51.0, trl 1.20.0, datasets 5.2.0, accelerate 1.16.0
- Проверено 2026-12-20 через `C:\lipa-ai-updated\lipa-ai-main\.venv\Scripts\python.exe` (junction на `C:\ai-finetune\.venv`): Python 3.11.9, PyTorch 2.6.0+cu124 (CUDA 12.4), `torch.cuda.is_available() == True`, GPU NVIDIA GeForce RTX 3050 6GB Laptop GPU (6144 MiB), transformers 5.27.1, trl 1.20.0, peft 0.22.0.
- Локальная рабочая копия с обновлениями: `C:\lipa-ai-updated\lipa-ai-main` (подключена к `origin/main` GitHub `Fearrlesz/lipa-ai`); `.venv` подключён junction'ом к `C:\ai-finetune\.venv`.
- `git` установлен (2.56.1)
- GitHub CLI (`gh`) 2.108.0 установлен per-user через winget; не авторизован (`gh auth status` → not logged in)
- `C:\ai-finetune` инициализирован как git-репозиторий, ветка `main`, первый коммит `28fccc6`
- GitHub: `gh auth` выполнен под аккаунтом `Fearrlesz`; создан публичный репозиторий `https://github.com/Fearrlesz/lipa-ai`, `origin/main` запушен

## 4. Хронология

1. Проверено железо и окружение, создан venv, установлен стек.
2. Созданы `data.jsonl` (20 демо-диалогов на русском), `train.py`, `monitor.ps1`, `infer.py`, `README.md`, `requirements.txt`.
3. Сухой прогон `--max-steps 1` прошёл: loss 3.133, адаптер сохранился.
4. Первый полный прогон (1 эпоха, 3 шага): loss 3.1327 → 2.377 → 2.1071, адаптер проверен через `infer.py`.
5. Позже выполнен прогон на 3 эпохи (9 шагов): loss 3.1327 → … → 0.6892 (шаг 8) → 0.7672 (шаг 9). Текущий `my_lora_adapter` — результат этого прогона.
6. По результатам `infer.py` подтверждено: адаптер подключается, `disable_adapter()` возвращает базовое поведение, меняются язык и стиль ответов.
7. Согласованы цель и нейминг: помощник сценариста, «Липа» / «Лепесток», репозиторий `lipa-ai`.
8. Согласована длина обучения **768 токенов** (вместо 512).
9. В `train.py` добавлены валидация, чекпоинты, early stopping, resume, `--model-id`, `--seed`, `--data-file`, `--eval-file`.
10. Добавлен `scripts/split_dataset.py` для разбиения train/val по записям или группам.
11. Проведён smoke-тест на 768 с валидацией: 16 train / 4 val, 1 шаг + eval, `eval_loss=2.5014`, peak VRAM 1.98 ГБ allocated / 3.22 ГБ занято на GPU. Чекпоинт `checkpoint-1` сохранён, `eval_metrics.json` и `training_summary.json` записаны.
12. Проверен resume с `checkpoint-1`: продолжение до 2 шагов, `eval_loss=1.9772`, `eval_token_accuracy=0.6577`, peak VRAM 2.02 ГБ allocated / 3.22 ГБ занято на GPU. Чекпоинт `checkpoint-2` сохранён.
13. Проверен обычный путь без eval на 768: 1 шаг, loss 3.1327, peak VRAM 1.98 ГБ allocated / 3.22 ГБ занято на GPU. Обратная совместимость сохранена.
14. Установлен GitHub CLI 2.108.0 (winget, per-user). Выполнена локальная инициализация git в `C:\ai-finetune` (ветка `main`), первый коммит `28fccc6` содержит код, документацию и демо-данные; `.venv`, адаптеры, логи и smoke-артефакты исключены через `.gitignore`.
15. Получена первая реальная рецензия: «Тайна реки Сучжоу» (режиссёр Лоу Е), публичная. Оригинал сохранён в `data/raw/reviews/taina_reki_suchzhou_raw.txt`, очищенная версия — в `data/processed/reviews/taina_reki_suchzhou_clean.txt` (493 слова, 3373 символа). Удалены UI-метки «Фотография»/«Цитата», рекламный блок BLACK FRIDAY, ссылка/футер «Синефилиум», карточка следующего фильма и служебная строка «67». Авторский текст, орфография и пунктуация не редактировались.
16. Создан публичный GitHub-репозиторий `Fearrlesz/lipa-ai` и запушена ветка `main` (первый публичный коммит `bc55a80`).
17. Добавлен `scripts/prepare_texts.py`: подсчёт токенов токенизатором Qwen и нарезка очищенных текстов на фрагменты JSONL `<= --max-tokens` (по умолчанию 700). Рецензия «Тайна реки Сучжоу»: 1224 токена, 2 фрагмента (635 и 589 токенов), результат в `data/processed/chunks/reviews/taina_reki_suchzhou_clean.jsonl`.
18. Добавлен `scripts/chunks_to_sft.py`: упаковка фрагментов в `messages`-примеры, проверка длины после chat template (по умолчанию `<= 768` токенов), поле `group_key` для разбиения train/val по документам. Для рецензии получены 2 примера: 686 и 640 токенов (с инструкцией), `group_key=reviews/taina_reki_suchzhou_clean`; файл `data/processed/sft/reviews.jsonl`.
19. Smoke-тест `train.py` на `data/processed/sft/reviews.jsonl`: 2 примера, 1 шаг оптимизатора, loss 2.8846, `grad_norm=1.8509`, `tok_acc=0.4346`, peak VRAM 2.48 ГБ allocated / 3.89 ГБ занято на GPU. Выход `_smoke_review_sft_768/`.
20. Подготовлен приём следующего внешнего текста «Как прошёл день студента» (с согласия): создана папка `data/processed/external_consented/`, локальный шаблон согласия `data/consent.md`; `consent.md` добавлен в `.gitignore`. Текст ещё не получен; публичность (`public`) не определена — по умолчанию `false`.
21. Добавлена инструкция `docs/HOWTO_ADD_TEXTS.md` — полный цикл добавления текста (оригинал → чистовик → согласие → правки → meta → chunks → SFT → split → train → журналы). Созданы локальные шаблоны: `data/journal/PRIVATE_JOURNAL.md`, `data/replacements.md`, `data/edits/<тип>/`; папка `adapters/` добавлена в `.gitignore`. Обнаружены файлы `data/raw/external_consented/kak_proshel_den_studenta_raw.txt` и `data/processed/external_consented/kak_proshel_den_studenta_clean.txt`; они ещё не зарегистрированы (нет meta, согласия, журнала правок, нарезки).
22. Внесена документация об изменениях в файлах, связанных с kak_proshel_den_studenta. Заменены реальное имя одного из студентов, некоторые опечатки, версия очищенна, для публичной публикации на момент 18/12/26 согласие не дано. 
23. Подготовка к обучению (без запуска `train.py`): `prepare_texts.py --max-tokens 700` обработал 2 файла — 2575 токенов, 4 фрагмента (`external_consented`: 1351 токен / 2 фрагмента, макс. 694; `reviews`: 1224 токена / 2 фрагмента, макс. 635). `chunks_to_sft.py` собрал `data/processed/sft/all.jsonl`: 4 примера, 2 документа, 640–745 токенов на пример (лимит 768). `split_dataset.py --group-key group_key --eval-count 1 --seed 42` дал smoke-разбиение: train — 2 записи одного документа (`external_consented`), val — 2 записи одного документа (`reviews`). Для реального обучения 2 документов мало; обучение не запускалось по договорённости.
24. Добавлен собственный публичный сценарий YouTube-разбора «Разбор фильма „Догвилль“» (`scenarios/dogville_razbor`, документ `scenario-001`, `public=true`): оригинал — `data/raw/scenarios/dogville_razbor_raw.txt`, чистовик — `data/processed/scenarios/dogville_razbor_clean.txt`, метаданные — `..._clean_meta.json`, журнал правок — `data/edits/scenarios/dogville_razbor_edits.md`. В чистовике снята только Markdown-разметка, ремарки переведены в скобки; текст, лексика и пунктуация сохранены. Нарезка: 10219 символов, 3942 токена, 7 фрагментов (макс. 697). `chunks_to_sft.py` пересобрал `all.jsonl`: 11 примеров, 3 документа, 352–748 токенов на пример (лимит 768); `scenarios`: 7 примеров, `group_key=scenarios/dogville_razbor_clean`. `split_dataset.py --group-key group_key --eval-count 1 --seed 42`: train — 9 записей / 2 документа (`external_consented` + `scenarios`), val — 2 записи / 1 документ (`reviews`). Это smoke-разбиение; `train.py` не запускался.
25. Добавлен `scripts/inspect_data.py` — локальный просмотр внутренностей пайплайна: список записей без текста (`--list`), запись целиком (`--record N`), таблица токенов Qwen (`--tokens`), отрендеренный chat template и токены по ролям (`--render-chat`), токены всего чата (`--tokens --full-chat`), вывод в UTF-8-файл (`--out`). Добавлена инструкция `docs/INSPECT_DATA.md` (где лежат raw/clean/chunks/SFT/метрики и как их смотреть), ссылки из `README.md` и `docs/HOWTO_ADD_TEXTS.md`. Приватные тексты остаются в `data/`.
26. Добавлена авторская публичная статья для Cinephilium «Что я нашёл в собственной базе за четыре месяца» (`cinephilium/chto_ya_nashel_v_baze`, документ `cinephilium-001`, `public=true`): оригинал — `data/raw/cinephilium/chto_ya_nashel_v_baze_raw.txt`, чистовик — `data/processed/cinephilium/chto_ya_nashel_v_baze_clean.txt`, метаданные — `..._clean_meta.json`, журнал правок — `data/edits/cinephilium/chto_ya_nashel_v_baze_edits.md`. Снята Markdown-разметка (заголовочные `#`, `**`/`*`, обратные кавычки, `---`, служебные строки выравнивания таблиц); слова, числа, таблицы и пунктуация сохранены. Нарезка: 23945 символов, 9299 токенов, 16 фрагментов (макс. 696). `chunks_to_sft.py` пересобрал `all.jsonl`: 27 примеров, 4 документа, 420–747 токенов на пример (лимит 768); `cinephilium`: 16 примеров, `group_key=cinephilium/chto_ya_nashel_v_baze_clean`. `split_dataset.py --group-key group_key --eval-count 1 --seed 42`: train — 25 записей / 3 документа (`cinephilium` + `external_consented` + `scenarios`), val — 2 записи / 1 документ (`reviews`). Текст содержит псевдонимы пользователей и агрегированную статистику (без email/IP); обучение не запускалось.
27. Добавлено авторское публичное эссе/рецензия о фильме «Сталкер» (`reviews/stalker_esse`, документ `review-002`, `public=true`): оригинал — `data/raw/reviews/stalker_esse_raw.txt`, чистовик — `data/processed/reviews/stalker_esse_clean.txt`, метаданные — `..._clean_meta.json`, журнал правок — `data/edits/reviews/stalker_esse_edits.md`. Убраны только UI-строки «Сталкер: —» и «05.»; заголовок-предупреждение о спойлерах, авторская пунктуация, строчные буквы и намеренно спорная трактовка сохранены. Нарезка: 4501 символ, 1533 токена, 3 фрагмента (макс. 699). `chunks_to_sft.py` пересобрал `all.jsonl`: 30 примеров, 5 документов, 214–750 токенов на пример (лимит 768); `reviews`: 5 примеров (3 — «Сталкер», 2 — «Тайна реки Сучжоу»), `group_key=reviews/stalker_esse_clean`. `split_dataset.py --group-key group_key --eval-count 1 --seed 42`: train — 28 записей / 4 документа (`cinephilium` + `external_consented` + `scenarios` + «Сталкер»), val — 2 записи / 1 документ (`reviews/taina_reki_suchzhou_clean`). Обучение не запускалось.
28. Запущен промежуточный baseline `adapters/baseline_v1` на `train.jsonl` (28 примеров / 4 документа) и `val.jsonl` (2 примера / 1 документ): 1 эпоха, 4 шага оптимизатора, `max_length=768`. Train loss: 2.7599 → 2.5964 → 2.3956 → 2.4882; eval_loss 2.6177, eval token accuracy 0.4701; peak VRAM 2.61 ГБ allocated, занято на GPU ~4.13 ГБ; время обучения 198.7 с. Сохранены `adapters/baseline_v1/checkpoint-4`, адаптер и `training_summary.json` (локально, `adapters/` в git не попадает). Лосс считается по всей последовательности chat template (инструкция + ответ + служебные токены), маскирование инструкции не включено: в train инструкция занимает 20 токенов, ответ — 163–699 токенов (~96% содержательных токенов). Сэмплы вывода для проверки сохранены локально в `adapters/baseline_v1/preview_prompt1.txt`.
29. Добавлен `chat.py` — интерактивный чат с базой Qwen2.5-1.5B-Instruct (4-bit) и LoRA-адаптером: потоковый вывод, история в памяти, `/clear`, `/help`, `/exit`, обрезка контекста, опции `--adapter`, `--max-new-tokens`, `--max-context-tokens`, `--temperature`, `--top-p`, `--greedy`, `--no-stream`, `--system`. По умолчанию используется `adapters/baseline_v1`. Добавлена инструкция в `README.md` (раздел 7), `.gitignore` дополнен `*_metrics*.jsonl`. Smoke-тест `chat.py` на `baseline_v1` (стриминг и `--no-stream`) прошёл с кодом 0.
30. Добавлены шесть авторских публичных постов из Telegram-канала Cinephilium (`cinephilium-002`–`cinephilium-007`, `public=true`): «Гарри Поттер» вернулся; 20 вопросов для создания персонажа; возвращение к написанию сценариев; короткий пост; разбор оценок «Закулисья реальности»; «Синефилиум 2.0». Оригиналы — `data/raw/cinephilium/`, чистовики — `data/processed/cinephilium/`, журналы правок — `data/edits/cinephilium/`. Удалены только URL, UI-строка, служебный блок канала (в новостном посте) и склеенные технические переносы; слова, эмодзи, авторская пунктуация и опечатки сохранены. Нарезка: 6 документов, 17 827 символов, 6 381 токен, 12 фрагментов (макс. 690). `chunks_to_sft.py` пересобрал `all.jsonl`: 42 примера, 11 документов, 84–750 токенов на пример (лимит 768); `split_dataset.py --group-key group_key --eval-count 1 --seed 42`: train — 40 записей / 10 документов, val — 2 записи / 1 документ (`external_consented`, `public=false`). В `scripts/prepare_texts.py` добавлен `--exclude-dir` для пропуска папок внутри `data/processed/`; обучение не запускалось.
31. Добавлены ещё шесть авторских публичных постов из Telegram-канала Cinephilium (`cinephilium-008`–`cinephilium-013`, `public=true`): «Аналитика проката | лето 2026»; «Немного пофилософствую»; разбор перестройки Фонда Кино; пост об альбоме «Shh...»; кинодайджест [1 - 4] о западном и российском рынке; объяснение системы оценивания «Мы Такие Одни». Оригиналы — `data/raw/cinephilium/`, чистовики — `data/processed/cinephilium/`, журналы правок — `data/edits/cinephilium/`. Удалены только URL в скобках (10 в аналитике проката, 5 в кинодайджесте), отдельные строки с адресом сайта (в кинодайджесте и в посте о системе оценивания), повтор российского блока в кинодайджесте (две копии совпали посимвольно, 3797 символов), строка выравнивания Markdown-таблицы `|---|`, концевая строка `/` в посте «Немного пофилософствую» и лишние пробелы; в названии «Майкл» восстановлено слово, разорванное вставленным URL. Слова, эмодзи, авторская пунктуация и опечатки сохранены. Нарезка: 6 документов, 25 397 символов, 9 699 токенов, 18 фрагментов (макс. 700; по документам: 2, 1, 3, 2, 7, 3). `chunks_to_sft.py` пересобрал `all.jsonl`: 60 примеров, 17 документов, 84–751 токенов на пример (лимит 768); `cinephilium` — 46 примеров, `external_consented` — 2, `reviews` — 5, `scenarios` — 7; `public=true` — 58 записей, `public=false` — 2. `split_dataset.py --group-key group_key --eval-count 1 --seed 42`: train — 53 записи / 16 документов, val — 7 записей / 1 документ (`cinephilium/kinodaydzhest_1_4_clean`, `public=true`). Из-за добавления новых групп при том же seed 42 валидационной группой стал кинодайджест, а `external_consented` (`public=false`, 2 записи) оказался в train; для публичного адаптера train нужно фильтровать по `public=true`. Обучение не запускалось.
32. По решению автора (чат, 18.12.2026): короткий англоязычный пост `korotkii_post_creative` (`cinephilium-005`) оставлен в датасете; в конце `dvadtsat_voprosov_dlya_geroya` (`cinephilium-003`) разделено склеенное слово `заполнялчиллируете` → `заполнял чиллируете` (вставлен только пробел; журнал правок обновлён). Документ пересчитан: 1927 символов, 666 токенов, 1 фрагмент, 1 SFT-пример (717 токенов). Датасет пересобран: `all.jsonl` — 60 примеров / 17 документов (84–751 токенов), `train` — 53 записи / 16 документов, `val` — 7 записей / 1 документ (`cinephilium/kinodaydzhest_1_4_clean`); состав не изменился. Обучение не запускалось.
33. Найдены и локально скачаны два внешних русскоязычных датасета для возможной общеязыковой смеси: `FierceLLM/ru-instruct-10k` (MIT в карточке, 9 905 диалогов, 22.5 МБ) и `kukunechka/russian-everyday-dialogues` (CC BY 4.0, 20 диалогов, 6.5 КБ). В обучение не включались. Проверка `FierceLLM`: смешанные источники (gpt4, tagengo, saiga, wildchat, oasst и др.), 212 диалогов с PII-подобными паттернами, 649 (6.6%) длиннее 768 токенов; нужны чистка, дедупликация и проверка лицензий источников. `kukunechka` — человеческие бытовые диалоги, безопасны, но малы для объёма. Рассмотренные альтернативы и причины отказа — в локальном `data/external/DATASETS.md`. Внешние данные пока не входят в `all.jsonl`; обучение не запускалось.
34. Тематический отбор по `FierceLLM/ru-instruct-10k` (кино, сценарий, драматургия): строгий фильтр дал 59 диалогов из 9 905 (тема в вопросе — 42, тема в ответе — 17; с PII-подобными паттернами — 2), широкий — 770. Результаты локально: `data/external/ru-instruct-10k/cinema_filtered.jsonl`, `cinema_answers.md`, `cinema_wide.jsonl`, скрипт `filter_cinema.py`. Для ручного разбора диалоги разложены на 4 партии в `data/external/ru-instruct-10k/review/` (сценарии — 14, разборы — 20, поиск/факты — 21, не по теме — 4). В датасет обучения и в HF не загружалось; `train.py` не запускался.
35. Добавлен авторский публичный пост-рецензия из Telegram-канала Cinephilium (`cinephilium-014`, `public=true`, «Обсессия» или театр одной актрисы 🎃). Оригинал — `data/raw/cinephilium/obsessiya_teatr_odnoi_aktrisy_raw.txt`, чистовик — `data/processed/cinephilium/obsessiya_teatr_odnoi_aktrisy_clean.txt`, журнал правок — `data/edits/cinephilium/obsessiya_teatr_odnoi_aktrisy_edits.md`. Удалён только URL страницы фильма в заголовке, убраны хвостовые/ведущие пробелы и пустые строки сверх одной; слова, эмодзи, заголовки, авторская пунктуация и опечатки сохранены. Нарезка: 4 484 символа, 1 720 токенов, 3 фрагмента (макс. 696 токенов), 3 SFT-примера (733/747/393 токена). `chunks_to_sft.py` пересобрал `all.jsonl`: 63 примера, 18 документов, 84–751 токен на пример (лимит 768); `cinephilium` — 49, `external_consented` — 2, `reviews` — 5, `scenarios` — 7; `public=true` — 61 запись, `public=false` — 2. `split_dataset.py --group-key group_key --eval-count 1 --seed 42`: train — 60 записей / 17 документов (58 `public=true` + 2 `public=false`), val — 3 записи / 1 документ (`cinephilium/zakulisye_realnosti_analiz_ocenok_clean`, `public=true`); из-за добавления группы валидационная группа снова сменилась, для публичного адаптера train нужно фильтровать по `public=true`. Обучение не запускалось.
36. Добавлены два авторских публичных фрагмента сценария «Инь-Ян» в редакции (`scenario-002`, `scenario-003`, тип `scenarios`, `public=true`): «сцена 1 (редакция)» — `data/raw/scenarios/in_yan_redaktsiya_scena_1_raw.txt` → `data/processed/scenarios/in_yan_redaktsiya_scena_1_clean.txt`; «сцена 2 (редакция)» — `data/raw/scenarios/in_yan_redaktsiya_scena_2_raw.txt` → `data/processed/scenarios/in_yan_redaktsiya_scena_2_clean.txt`; метаданные и журналы правок — в `data/processed/scenarios/` и `data/edits/scenarios/`. Удалены только служебные поля шапки (`Название`, `Автор`, `Тип`), хвостовые пробелы и лишние пустые строки; слова, реплики, ремарки, пунктуация и авторские особенности сохранены. Сцена 1: 2 810 символов, 1 259 токенов, 2 фрагмента (макс. 686) → 2 SFT-примера (737/624 токена). Сцена 2: 7 630 символов, 3 241 токен, 5 фрагментов (макс. 700) → 5 SFT-примеров (751/739/669/748/589 токенов). Дополнительно добавлен приватный документ `scenario-004` (`scenarios`, `public=false`, название и содержимое не раскрываются; технически убраны служебные поля титульного листа и номера страниц): 31 659 символов, 14 644 токена, 22 фрагмента (макс. 700) → 22 SFT-примера (277–751 токен). `chunks_to_sft.py` пересобрал `all.jsonl`: 92 примера, 21 документ, 84–751 токен (лимит 768); типы: `cinephilium` — 49, `scenarios` — 36, `reviews` — 5, `external_consented` — 2; `public=true` — 68 записей, `public=false` — 24. `split_dataset.py --group-key group_key --eval-count 1 --seed 42`: train — 90 записей / 20 документов (66 `public=true` + 24 `public=false`, включая приватный `scenario-004` и `external_consented`), val — 2 записи / 1 документ (`scenarios/in_yan_redaktsiya_scena_1_clean`, `public=true`). Для публичного адаптера train фильтровать по `public=true` (66 записей / 18 документов). Обучение не запускалось.
37. Локальный эксперимент на полном датасете (`adapters/local_v1`, только локально, не для публикации): создано отдельное разбиение `data/processed/sft/local_train.jsonl` (84 записи / 17 документов, включая приватные) и `local_val.jsonl` (8 записей / 4 документа, включая 2 приватные записи), seed 42, `--group-key group_key`, `--eval-count 4`; `train.jsonl`/`val.jsonl` для публичной ветки не менялись. Запуск: 3 эпохи, 33 шага, `max_length=768`, LoRA r=16/alpha=32/dropout=0.05, 4-bit, `paged_adamw_8bit`, lr 2e-4 constant. Train loss 2.6376 → 1.7458 (средний train_loss 2.1400), train_runtime 685.3 с (~11.4 мин), полный прогон с финальной валидацией 693.9 с; peak VRAM 2.62 ГБ allocated, занято ~3.98 ГБ. Валидация по эпохам: 1 — eval_loss 2.4019 / tok_acc 0.4973; 2 — 2.3915 / 0.5011; 3 — 2.4391 / 0.4966; выбран `checkpoint-22`, финальный eval 2.3915 / 0.5011. Сохранены `adapters/local_v1/checkpoint-11`, `checkpoint-22`, `checkpoint-33`, адаптер, `eval_metrics.json`, `training_summary.json`; метрики — `train_metrics_local_v1.jsonl` (40 записей), лог — `train_local_v1.log`. Адаптер содержит приватные данные, не публиковать; golden-промпты — в локальном `data/journal/local_golden_prompts.md`. Первый фоновый запуск оборвался до первого шага из-за `Shell.NotFoundError`; перезапуск прошёл штатно.
38. Добавлен приватный авторский текст типа `books` (`book-001`, `public=false`): оригинал, чистовик, метаданные и журнал правок — локально в `data/`; содержимое и название не раскрываются. Объём: 26 664 символа, 9546 токенов, 16 фрагментов `<=700` токенов (токены фрагментов 376–700), 16 SFT-примеров (427–751 токен после chat template); склейка фрагментов без пробелов совпадает с чистовиком. Правки только технические: сняты жёсткие переносы строк, восстановлены абзацы, сохранены авторские написания и пунктуация. После пересборки `all.jsonl` — 108 примеров / 22 документа (`books` 16, `cinephilium` 49, `scenarios` 36, `reviews` 5, `external_consented` 2; `public=true` 68, `public=false` 40); `train.jsonl` — 103 записи / 21 документ, `val.jsonl` — 5 записей / 1 документ (`scenario-003`). `local_train.jsonl`/`local_val.jsonl` из эксперимента `local_v1` не менялись.
39. Сравнение base vs `adapters/local_v1` на 12 golden-промптах (`infer.py --max-new-tokens 180`, `infer_local_v1.log`, 1039 с): адаптер перенял стиль корпуса, но инструкции соблюдает хуже базы; на части промптов — дегенеративные повторы и уход от темы. Вывод: `local_v1` — диагностический прогон, не рабочий помощник; следующие шаги — assistant-only loss, балансировка датасета, проверка чекпоинтов эпох 1–2, добавление инструкционных примеров.
40. Добавлены 17 собственных рецензий на музыку (тип `music_reviews`, документы `music_review-001` … `music_review-017`, `public=false` по умолчанию: публикация автором не подтверждалась; согласие третьих лиц не требуется). Оригиналы — `data/raw/music_reviews/`, чистовики и метаданные — `data/processed/music_reviews/`, журналы правок — `data/edits/music_reviews/`. Тексты присланы одной вставкой и разделены по заголовкам; два эпиграфа отнесены к следующим за ними рецензиям. Техническая чистка: удалены декоративные разделители из подчёркиваний/длинных тире, хвостовые пробелы и лишние пустые строки; авторские формулировки, опечатки, цензурированные замены, эмодзи, латиница и пунктуация сохранены. Итого: 17 документов, 55 394 символа (348 абзацев), 41 фрагмент `<=700` токенов (21 050 токенов по фрагментам, 26–700 на фрагмент). `chunks_to_sft.py` пересобрал `all.jsonl`: 149 примеров, 39 документов, 77–751 токен после chat template (лимит 768), дублей assistant-текстов нет; `music_reviews` — 41 пример; типы: `cinephilium` 49, `scenarios` 36, `music_reviews` 41, `reviews` 5, `books` 16, `external_consented` 2; `public=true` 68, `public=false` 81. `split_dataset.py --group-key group_key --eval-count 1 --seed 42`: train — 147 записей / 38 документов (68 `public=true` + 79 `public=false`), val — 2 записи / 1 документ (`music_reviews`, `public=false`). `local_train.jsonl`/`local_val.jsonl` не менялись. Обучение не запускалось.
41. Автор подтвердил публичность всех 17 рецензий на музыку (`music_reviews`, `public=true`); согласие третьих лиц не требуется, это собственные тексты автора. Обновлены метаданные, пересобраны фрагменты (41), `all.jsonl` и split теми же командами. Итого `all.jsonl`: 149 примеров / 39 документов, `public=true` — 109 записей / 36 документов, `public=false` — 40 записей / 3 документа (приватные `books`, `external_consented` и приватный `scenarios`); типы: `books` 16, `cinephilium` 49, `external_consented` 2, `music_reviews` 41, `reviews` 5, `scenarios` 36. Split (`--group-key group_key --eval-count 1 --seed 42`): train — 147 записей / 38 документов (107 `public=true` / 35 документов + 40 `public=false` / 3 документа), val — 2 записи / 1 документ (`music_reviews`, `public=true`). `train.py` переведён на assistant-only лосс: датасет подаётся как `messages` без предварительного `text`, включён `assistant_only_loss=True` (TRL использует training chat template Qwen2.5 с `{% generation %}`), поэтому loss и eval_loss считаются только по токенам ответа ассистента, а инструкция/промпт и служебные токены шаблона замаскированы `-100`. Проверка на всех 149 примерах: 92 482 токена, из них 85 181 токен ответа участвует в лоссе и 7 301 токен промпта/шаблона замаскирован (49 на пример, 7,89%); длины 77–751, пропусков assistant-токенов нет. `training_summary.json` теперь фиксирует `assistant_only_loss: true`. `local_train.jsonl`/`local_val.jsonl` и `adapters/local_v1` не менялись; обучение с новым лоссом не запускалось.
42. Обновлён пайплайн и добавлены инструкционные пары (локальная копия `C:\lipa-ai-updated\lipa-ai-main`). В `train.py`: предпроверка каждого train/eval-диалога (формат `messages`, непустой ответ ассистента, длина и маска ответа на обучающем шаблоне TRL) до загрузки весов; при превышении `--max-length` сообщение указывает датасет, номер записи и число токенов; `--model-revision`; SHA-256 train/eval, `metrics_file`, `training_args` и `model_revision` в `training_summary.json`; событие `resume` в `train_metrics.jsonl` (в мониторе — `ПРОДОЛЖЕНИЕ`); проверка `--save-steps` на кратность `--eval-steps`; независимые `eval_steps`/`save_steps` и `save_strategy="steps"` без eval; проверки `--max-length >= 1` и неотрицательных шагов. Добавлены `adapter_loading.py` (общий загрузчик базы, ревизии и токенизатора адаптера для `infer.py` и `chat.py`; при наличии сохранённого токенизатора берётся он) и `scripts/build_instruction_sft.py` (сборка `messages` из `examples.jsonl` и `prompts.json`, `--system mixed|with|without`, `--check-tokens` с TRL-шаблоном). Данные: `instruction_data/examples.jsonl` — 33 исходные пары, `prompts.json` — 6 задач × (6 формулировок + 2 system-промпта), `sft.jsonl` — 33 пары `messages` (17 с system, 16 без; `continue_scene` 6, `rewrite_dialogue` 6, `copyedit` 6, `scene_analysis` 6, `synopsis` 6, `cinephilium_qa` 3; 7 групп: 6 синтетических по 5 записей + `cinephilium` 3). Добавлена `docs/INSTRUCTION_SFT.md`. В скриптах: `chunks_to_sft.py` — `--public-only`, чтение `.chunks-manifest.json`, проверки `group_key` и `--output`; `split_dataset.py` — проверки непустого `group_key`, разных путей входа/выхода и дублей диалогов в train/val; `prepare_texts.py` — `group_key` из метаданных, атомарная запись через временную папку и `.chunks-manifest.json`, проверки пересечения `--output-dir` с `--input-dir` и совпадения имён. `build_instruction_sft.py --check-tokens --max-length 768` пересобрал 33 пары: длины 166–407 токенов, результат совпал с `instruction_data/sft.jsonl`.
43. Проведён проверочный smoke-запуск обновлённого пайплайна в локальной копии `C:\lipa-ai-updated\lipa-ai-main` (папка `adapters/cuda-smoke-20261220-153340`, затем `infer.py`). Сборка `build_instruction_sft.py --check-tokens --max-length 768`: код 0, `Examples: 33, groups: 7`, `With system: 17, without system: 16`, 166–407 токенов. `split_dataset.py --input instruction_data/sft.jsonl --train-out ...\data\instr_train.jsonl --eval-out ...\data\instr_val.jsonl --group-key group_key --eval-count 1 --seed 42`: код 0, `Групп: 7 | train-групп: 6 | val-групп: 1`, train 28 / val 5. `train.py --data-file adapters\cuda-smoke-20261220-153340\data\instr_train.jsonl --eval-file adapters\cuda-smoke-20261220-153340\data\instr_val.jsonl --max-steps 1 --max-length 768 --eval-steps 1 --save-steps 1 --output-dir C:\lipa-ai-updated\lipa-ai-main\adapters\cuda-smoke-20261220-153340 --metrics-file C:\lipa-ai-updated\lipa-ai-main\adapters\cuda-smoke-20261220-153340\train_metrics.jsonl`; монитор `monitor.ps1 -MetricsFile` на тот же файл, запущен до старта и остановлен после. Код возврата `train.py` — 0 (`train_exit_code.txt`), полное время запуска 85.9 с, `train_runtime` 25.01 с. Предпроверка: `train: 28 примеров ..., максимум 407 токенов`, `eval: 5 примеров ..., максимум 314 токенов`. 1 шаг оптимизатора: loss 2.1356 (`2.1356201172`), grad_norm 1.271, lr 0.0002, token accuracy 0.6405, 2149 токенов, epoch 0.2857; eval на шаге 1 и финальный eval: eval_loss 1.4422 (`1.4421798`), eval token accuracy 0.6886 (`0.6886110`), 2149 токенов. Пик VRAM 2.18 ГБ allocated (на шаге 1.61 ГБ allocated, 3.42 ГБ занято процессом на GPU; по `nvidia-smi` в мониторе всего до 3613 MiB из 6144 MiB, температура до 62 °C). Сохранены `checkpoint-1` (`adapter_config.json`, `adapter_model.safetensors`, `optimizer.pt`, `scheduler.pt`, `rng_state.pth`, `scaler.pt`, `trainer_state.json`, токенизатор), файлы адаптера в папке запуска, `eval_metrics.json`, `training_summary.json` (`data_sha256=47203f7c…`, `eval_sha256=78571560…`, `model_revision=null`, `assistant_only_loss=true`, `best_checkpoint` → `...\checkpoint-1`, `training_args`, `log_history`), `train_metrics.jsonl` (4 записи), `instr_sft_checked.jsonl`, `instr_build.log`, `monitor.log` (ОБУЧЕНИЕ, ВАЛИДАЦИЯ ×2, ЧЕКПОИНТ), `train_console.log`, `train_stderr.log`. `infer.py --adapter adapters\cuda-smoke-20261220-153340 --prompt "Привет! Как дела?"` (новая версия через `adapter_loading.py`): код 0, 39.5 с, в выводе `Модель: Qwen/Qwen2.5-1.5B-Instruct (4-bit) | Ревизия: по умолчанию | Адаптер: ...`; без адаптера — «…Я здесь, чтобы помочь вам.», с адаптером — тот же текст без последнего предложения (отличие есть, но после 1 шага адаптер почти не меняет ответ); VRAM infer: allocated 1.15 ГБ, reserved 1.26 ГБ; логи `infer_smoke.log`, `infer_smoke_stderr.log`, код в `infer_exit_code.txt`. `--max-length 512` не понадобился. Оговорка: это техническая проверка пайплайна на 1 шаге, не оценка качества.
44. Установлено обновление инструкционного датасета `lipa-ai-instruction-update-20261220(1).zip` (20 файлов, все SHA-256 совпали; `README_UPDATE.md` не коммитился и перенесён вне репозитория). Итог: 117 новых пар / 150 всего / 39 источников; 120 пар по реальным материалам и 30 синтетических; разбиение по `group_key`/`split_group_key`: 130 train / 20 val (42 группы), 6 val-групп; проверка Qwen2.5/TRL: 150 диалогов 166–670 токенов, все варианты инструкций ≤ 695, лимит 768, assistant-маска непустая. Документация и сборка закоммичены и запушены (`1335dfd`).
45. Проведён диагностический прогон обучения на `instruction_train.jsonl`/`instruction_val.jsonl` (130/20): `Qwen2.5-1.5B-Instruct` + LoRA r=16/alpha=32/dropout 0.05 по 7 проекциям (18.46 млн параметров, ~1.2%), `assistant_only_loss=True`, `max_length=768`, `bs=1`, `grad_accum=8`, `lr=2e-4` constant, `fp16`, `paged_adamw_8bit`, 2 эпохи = 34 шага, `seed=42`, `output-dir adapters/instruction-test-20261220` (локально, `adapters/` в git не попадает). `train_runtime` 644.1 с (~10 мин 44 с), пик VRAM 2.53 ГБ allocated. Эпоха 1 (шаг 17): `eval_loss=1.4410`, `eval_token_acc=0.6782`; эпоха 2 (шаг 34): `eval_loss=1.4834`, `eval_token_acc=0.6716`. `load_best_model_at_end=True` выбрал `checkpoint-17`; финальная валидация повторила эпоху 1 (`eval_loss=1.4409677`, `eval_token_acc=0.6781976`), средний `train_loss=1.3308`. `adapter_model.safetensors` (~70.5 МБ) побайтно равен `checkpoint-17` (`SHA-256 d0a4198c…`), `checkpoint-34` от него отличается (`d5ddf31c…`). Smoke-адаптер `cuda-smoke-20261220-153340` не тронут.
46. Добавлен `scripts/compare_adapter.py` и проведено сравнение base vs адаптер на 20 val-примерах (4-bit NF4, greedy, `max_new_tokens=256`, 20 мин 44 с). Assistant-only loss/token accuracy на эталоне: base 1.6880 / 64.48%, адаптер 1.4410 / 67.88%; адаптер лучше по loss в 20/20, по token accuracy — в 16/20. Генерация: среднее лексическое сходство с эталоном 0.1168 → 0.2716 (адаптер ближе в 16/20), средняя длина 584.3 → 178.4 символа (эталон 214.2), base упирался в лимит 256 токенов в 9/20, адаптер — в 0/20. Качественно: адаптер выучил короткий формат «только ответ» без вступлений и markdown-списков, но в `source_qa`/`cinephilium_qa` ещё искажает/теряет факты, в `copyedit` — неполная правка пунктуации, в `synopsis`/`scene_analysis` излишне краток. Результаты (`comparison.md/jsonl`, `summary.json`, `progress.jsonl`) — локально в `adapters/instruction-test-20261220/comparison/`, в git не попадают.

## 5. Текущие артефакты

| Файл / папка | Назначение |
|---|---|
| `train.py` | QLoRA-обучение: предпроверка токенов/маски, live-метрики, eval, чекпоинты, resume, SHA-256 и ревизия в сводке |
| `infer.py` | Сравнение base vs adapter на промптах (через `adapter_loading.py`) |
| `chat.py` | Интерактивный чат с адаптером (потоковый вывод, история в памяти; через `adapter_loading.py`) |
| `adapter_loading.py` | Общий загрузчик базы/ревизии/токенизатора адаптера для `infer.py` и `chat.py` |
| `monitor.ps1` | Живой монитор GPU + `train_metrics.jsonl` (обучение, валидация, чекпоинты, `ПРОДОЛЖЕНИЕ`) |
| `scripts/split_dataset.py` | Разбиение JSONL на train/val по записям или группам; проверки `group_key`, путей и дублей |
| `scripts/prepare_texts.py` | Подсчёт токенов и нарезка очищенных текстов на фрагменты JSONL; `group_key` из метаданных, `.chunks-manifest.json`, `--exclude-dir` |
| `scripts/chunks_to_sft.py` | Упаковка фрагментов в `messages`-примеры с проверкой лимита 768; `--public-only`, чтение `.chunks-manifest.json` |
| `scripts/build_instruction_sft.py` | Сборка инструкционных `messages` из `examples.jsonl` и `prompts.json`; `--check-tokens` проверяет длину и маску ответа |
| `scripts/compare_adapter.py` | Сравнение base vs LoRA-адаптера на `instruction_val.jsonl`: assistant-only loss/accuracy и генерация (greedy); результаты содержат тексты примеров и не коммитятся |
| `instruction_data/examples.jsonl`, `prompts.json`, `sft.jsonl` | 33 инструкционные пары (7 групп, 6 задач; 17 с system, 16 без; 166–407 токенов) и банк формулировок |
| `docs/INSTRUCTION_SFT.md` | Описание инструкционных пар, задач и сборки |
| `data.jsonl` | Демо-датасет, 20 диалогов |
| `data_train_demo.jsonl`, `data_val_demo.jsonl` | Демо-разбиение 16/4 для проверки eval |
| `my_lora_adapter/` | Текущий адаптер (демо, 3 эпохи / 9 шагов) |
| `train_metrics.jsonl` | Метрики последнего запуска (9 шагов) |
| `infer_last.log` | Лог последнего `infer.py` (для адаптера после 3 шагов) |
| `_smoke_eval_768/` | Результат smoke-теста 768 с eval и чекпоинтом |
| `_smoke_eval_768.log` | Лог smoke-теста |
| `_smoke_resume_768/` | Результат проверки resume с `checkpoint-1` |
| `_smoke_resume_768.log` | Лог проверки resume |
| `_smoke_noeval_768/` | Результат проверки обычного пути без eval |
| `_smoke_noeval_768.log` | Лог проверки без eval |
| `_smoke_review_sft_768/` | Результат smoke-теста обучения на SFT-примерах рецензии |
| `_smoke_review_sft_768.log` | Лог smoke-теста на SFT-примерах рецензии |
| `docs/HOWTO_ADD_TEXTS.md` | Полный цикл добавления текстов, согласий, правок и журналов |
| `docs/INSPECT_DATA.md` | Как смотреть токены, фрагменты, SFT-примеры и лог обучения |
| `scripts/inspect_data.py` | Локальный просмотр JSONL: записи, токены Qwen, chat template |
| `data/processed/scenarios/dogville_razbor_clean.txt` | Публичный сценарий разбора «Догвилль» (локально; оригинал в `data/raw/scenarios/`) |
| `data/processed/scenarios/in_yan_redaktsiya_scena_1_clean.txt`, `in_yan_redaktsiya_scena_2_clean.txt` | Публичные сцена 1 и сцена 2 «Инь-Ян» в редакции (локально; оригиналы в `data/raw/scenarios/`) |
| `data/processed/cinephilium/chto_ya_nashel_v_baze_clean.txt` | Публичная статья Cinephilium (локально; оригинал в `data/raw/cinephilium/`) |
| `data/processed/reviews/stalker_esse_clean.txt` | Публичное эссе о фильме «Сталкер» (локально; оригинал в `data/raw/reviews/`) |
| `data/processed/music_reviews/` | 17 документов типа `music_reviews` (`public=true`, публичность подтверждена автором); оригиналы в `data/raw/music_reviews/` (локально) |
| `data/processed/sft/all.jsonl` | 149 SFT-примеров по 39 документам (109 `public=true` / 36 документов, 40 `public=false` / 3 документа) (локально) |
| `data/processed/sft/train.jsonl`, `val.jsonl` | Разбиение по `group_key`: train — 147 записей / 38 документов (107 `public=true` / 35 документов + 40 `public=false` / 3 документа), val — 2 записи / 1 документ (`music_reviews`, `public=true`) (локально) |
| `data/processed/sft/local_train.jsonl`, `local_val.jsonl` | Локальное разбиение для `local_v1`: 84 записи / 17 документов в train, 8 записей / 4 документа в val (локально) |
| `adapters/local_v1/`, `train_metrics_local_v1.jsonl`, `train_local_v1.log` | Локальный адаптер (3 эпохи, с приватными данными), метрики и лог прогона; не публиковать |
| `adapters/cuda-smoke-20261220-153340/` | Smoke-запуск 2026-12-20 на инструкционных данных (1 шаг, 768): адаптер, `checkpoint-1`, `eval_metrics.json`, `training_summary.json`, `train_metrics.jsonl`, `train_console.log`, `train_stderr.log`, `monitor.log`, `instr_build.log`, `instr_sft_checked.jsonl`, `train_exit_code.txt`, `infer_smoke.log`, `infer_exit_code.txt` (локально; `adapters/` в git не попадает) |
| `adapters/instruction-test-20261220/` | Диагностический прогон на 130/20 (2 эпохи, `checkpoint-17`, `checkpoint-34`, `eval_metrics.json`, `training_summary.json`, `train_metrics.jsonl`, `train.log`) и `comparison/` (base vs адаптер на 20 val: `comparison.md/jsonl`, `summary.json`, `progress.jsonl`, `run.log`); локально, в git не попадает, не публиковать |
| `docs/` | Документация проекта |

## 6. Результаты обучений

### Демо, 1 эпоха (3 шага)

- loss: 3.1327 → 2.3770 → 2.1071
- token accuracy: 0.5746 → 0.6411 → 0.6366
- время: ~35.85 с
- VRAM: peak 2.0 ГБ allocated, занято на GPU ~3.2 ГБ
- `max_length=512`

### Демо, 3 эпохи (9 шагов, текущий `my_lora_adapter`)

| Шаг | Loss | Token acc |
|---:|---:|---:|
| 1 | 3.1327 | 0.5746 |
| 2 | 2.3770 | 0.6411 |
| 3 | 2.1071 | 0.6366 |
| 4 | 1.5434 | 0.7080 |
| 5 | 1.0677 | 0.7832 |
| 6 | 0.8666 | 0.8200 |
| 7 | 0.7178 | 0.8260 |
| 8 | 0.6892 | 0.8471 |
| 9 | 0.7672 | 0.8262 |

- VRAM: peak 2.0 ГБ allocated, занято на GPU ~4.4–5.1 ГБ (с браузерами)
- `max_length=512`

### Smoke-тест 768 с валидацией

- train 16 / val 4 (демо-разбиение)
- 1 шаг оптимизатора
- train loss 3.2144
- eval loss 2.5014, eval token accuracy 0.6138
- peak VRAM 1.98 ГБ allocated, занято на GPU 3.22 ГБ
- чекпоинт `checkpoint-1` сохранён
- `max_length=768` — работает, запас по VRAM есть

### Resume с `checkpoint-1` (768)

- продолжение до 2 шагов оптимизатора
- eval loss 1.9772, eval token accuracy 0.6577
- peak VRAM 2.02 ГБ allocated, занято на GPU 3.22 ГБ
- чекпоинт `checkpoint-2` сохранён
- resume работает

### Обычный путь без eval (768)

- 1 шаг оптимизатора
- loss 3.1327 (совпадает с прежним прогоном на 512 — seed и данные те же)
- peak VRAM 1.98 ГБ allocated, занято на GPU 3.22 ГБ
- обратная совместимость подтверждена

### Smoke-тест SFT-примеров рецензии (768)

- `data/processed/sft/reviews.jsonl`: 2 примера (686 и 640 токенов после chat template)
- 1 шаг оптимизатора
- loss 2.8846, grad_norm 1.8509, token accuracy 0.4346
- peak VRAM 2.48 ГБ allocated, занято на GPU 3.89 ГБ
- `train.py` принимает формат после `chunks_to_sft.py`

### Промежуточный baseline `adapters/baseline_v1` (768, 1 эпоха)

- train: 28 примеров / 4 документа, val: 2 примера / 1 документ (разбиение по `group_key`)
- 4 шага оптимизатора (batch 1 × grad accum 8), `max_length=768`
- train loss: 2.7599 → 2.5964 → 2.3956 → 2.4882
- eval loss 2.6177, eval token accuracy 0.4701
- peak VRAM 2.61 ГБ allocated, занято на GPU ~4.13 ГБ
- время обучения 198.7 с (~3 мин 20 с)
- сохранены `adapters/baseline_v1/checkpoint-4`, адаптер, `eval_metrics.json`, `training_summary.json`
- лосс считается по всей последовательности chat template (инструкция + ответ + служебные токены); маскирование ответа не включено. В train инструкция занимает 20 токенов, ответ — 163–699 токенов (~96% содержательных токенов)

### Локальный эксперимент `adapters/local_v1` (768, 3 эпохи)

- train: 84 записи / 17 документов, val: 8 записей / 4 документа (отдельное локальное разбиение `local_train.jsonl` / `local_val.jsonl`; полный датасет, включая приватные материалы)
- 33 шага оптимизатора (11 шагов × 3 эпохи), batch 1 × grad accum 8, `max_length=768`
- train loss: 2.6376 (шаг 1) → 1.7458 (шаг 33); средний `train_loss` 2.1400; token accuracy на последнем шаге 0.6281
- валидация: эпоха 1 — eval_loss 2.4019 / tok_acc 0.4973; эпоха 2 — 2.3915 / 0.5011; эпоха 3 — 2.4391 / 0.4966
- лучший `checkpoint-22`; после загрузки лучшей модели финальный eval_loss 2.3915, eval token accuracy 0.5011
- train_runtime 685.3 с; полный прогон с финальной валидацией 693.9 с (~11.6 мин)
- peak VRAM 2.62 ГБ allocated, занято на GPU ~3.98 ГБ
- сохранены `adapters/local_v1/checkpoint-11`, `checkpoint-22`, `checkpoint-33`, адаптер, `eval_metrics.json`, `training_summary.json`
- метрики: `train_metrics_local_v1.jsonl` (40 записей: 33 train, 4 eval, 3 checkpoint), лог: `train_local_v1.log`
- адаптер обучался с приватными данными: только локальное использование, не публиковать и не загружать в HF
- прямое сравнение с `baseline_v1` некорректно: другой train и другой val; для проверки качества — сравнение base vs adapter на локальных golden-промптах
- первый фоновый запуск оборвался до первого шага (`Shell.NotFoundError`); перезапуск через `cmd` прошёл штатно

### `infer.py` (адаптер после 3 шагов, 6 промптов)

- «Привет! Как дела?» — база дала несвязный ответ, адаптер — приветствие в стиле датасета.
- «Что такое список в Python?» — адаптер ближе к структуре датасета, но есть фактическая шероховатость («круглые скобки» вместо квадратных).
- «Как установить пакет через pip?» — адаптер короче и ближе к датасету.
- «Расскажи коротко, что такое Git» — база ответила по-английски, адаптер — по-русски.
- «Сколько будет 2 + 2 * 2?» — оба ответили верно (6), адаптер более многословен.
- «Придумай совет для начинающего программиста» — адаптер дал короткий ответ в стиле датасета.

Вывод: пайплайн рабочий, но на 20 примерах и 3–9 шагах адаптер в основном подстраивает стиль и язык. Для содержательного обучения нужен реальный датасет.

### Сравнение base vs `adapters/local_v1` на 12 golden-промптах

- Инструмент: `infer.py --adapter adapters\local_v1 --max-new-tokens 180` (greedy), локальный лог `infer_local_v1.log`, время 1039 с (~17 мин), 12 промптов × 2 генерации.
- Адаптер перенял внешние признаки корпуса: реплики с тире, ремарки, кино-лексику, попытки сценарного формата; отказов в стиле «я не могу» у адаптера не было (база отказалась на одном промпте).
- Но адаптер хуже следует инструкциям: в большинстве пар база связнее и ближе к задаче; у адаптера на части промптов — дегенеративные повторы и уход от темы (вплоть до посторонних монологов), на других — потеря формата (не сократил, не отредактировал, повторил исходный текст).
- Грубая оценка: адаптер выигрывает/смешанно примерно на 2 из 12 промптов (один — отсутствие отказа вместо сцены, другой — формат конкретных правок), на остальных лучше база.
- Вероятные причины: loss считается по всей последовательности, включая инструкцию (не assistant-only); мало данных (84 примера, 33 шага); литературный корпус без инструкционных пар; один длинный документ занимает ~26% train; 3 эпохи при постоянном lr 2e-4 (eval_loss лучший на эпохе 2, затем рост).
- Вывод: `local_v1` — диагностический прогон пайплайна, в текущем виде не рабочий помощник сценариста. Следующие шаги: assistant-only loss, балансировка/ограничение доли документа, проверка `checkpoint-11`/`checkpoint-22`, 1–2 эпохи/меньший lr, добавление инструкционных примеров (редактура/сокращение/разбор).

### Проверочный CUDA smoke-запуск на инструкционных данных (2026-12-20, 768, assistant-only loss, 1 шаг)

- Окружение: Python 3.11.9, PyTorch 2.6.0+cu124 (CUDA 12.4), NVIDIA GeForce RTX 3050 6GB Laptop GPU, 6.00 ГБ VRAM (на старте свободно 5.04 ГБ); transformers 5.27.1, trl 1.20.0, peft 0.22.0. Запуск из локальной копии `C:\lipa-ai-updated\lipa-ai-main` (`.venv` — junction на `C:\ai-finetune\.venv`).
- Данные: `instruction_data/sft.jsonl` (33 инструкционные пары, 7 групп, `max_length=768`). `build_instruction_sft.py --check-tokens --max-length 768`: код 0, длины 166–407 токенов. `split_dataset.py --group-key group_key --eval-count 1 --seed 42`: train 28 / val 5; val — группа `synthetic/kvitantsiya` (5 задач), максимум токенов в train 407, в val 314.
- Параметры: `--data-file adapters\cuda-smoke-20261220-153340\data\instr_train.jsonl --eval-file adapters\cuda-smoke-20261220-153340\data\instr_val.jsonl --max-steps 1 --max-length 768 --eval-steps 1 --save-steps 1 --output-dir C:\lipa-ai-updated\lipa-ai-main\adapters\cuda-smoke-20261220-153340 --metrics-file C:\lipa-ai-updated\lipa-ai-main\adapters\cuda-smoke-20261220-153340\train_metrics.jsonl`.
- Монитор: `monitor.ps1 -MetricsFile` на тот же файл; запущен до старта обучения и остановлен после завершения.
- Код завершения `train.py`: 0 (`train_exit_code.txt`); полное время запуска 85.9 с, `train_runtime` 25.01 с.
- Предпроверка до загрузки весов: `train: 28 примеров, максимум 407 токенов`; `eval: 5 примеров, максимум 314 токенов`.
- Один шаг оптимизатора: train loss 2.1356 (`2.1356201172`), grad_norm 1.271, lr 0.0002, token accuracy 0.6405, 2149 токенов, epoch 0.2857.
- Eval на шаге 1 и финальный eval: eval_loss 1.4422 (`1.4421798`), eval token accuracy 0.6886 (`0.6886110`), 2149 токенов.
- Пиковая VRAM: 2.18 ГБ allocated (на шаге 1.61 ГБ allocated, 3.42 ГБ занято процессом на GPU; по `nvidia-smi` в мониторе всего до 3613 MiB из 6144 MiB, температура до 62 °C).
- Чекпоинт: `adapters\cuda-smoke-20261220-153340\checkpoint-1` (`adapter_config.json`, `adapter_model.safetensors`, `optimizer.pt`, `scheduler.pt`, `rng_state.pth`, `scaler.pt`, `trainer_state.json`, файлы токенизатора).
- Файлы адаптера в папке запуска: `adapter_config.json`, `adapter_model.safetensors`, `tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja`, `training_args.bin`; также `eval_metrics.json` и `training_summary.json` (`data_sha256` и `eval_sha256` заполнены, `model_revision=null`, `assistant_only_loss=true`, `metrics_file` указывает на общий файл, `best_checkpoint` → `checkpoint-1`, `training_args` и `log_history` с одним шагом обучения).
- Логи и метрики: `train_metrics.jsonl` (4 записи: train, eval, checkpoint, финальный eval), `train_console.log`, `train_stderr.log`, `monitor.log` (строки ОБУЧЕНИЕ, ВАЛИДАЦИЯ ×2, ЧЕКПОИНТ), `instr_build.log`, `instr_sft_checked.jsonl`, `train_exit_code.txt` (= 0).
- `infer.py --adapter adapters\cuda-smoke-20261220-153340 --prompt "Привет! Как дела?"` (новая версия через `adapter_loading.py`): код 0, 39.5 с; в выводе `Модель: Qwen/Qwen2.5-1.5B-Instruct (4-bit) | Ревизия: по умолчанию | Адаптер: ...`. Без адаптера ответ заканчивается «…Я здесь, чтобы помочь вам.», с адаптером — тот же текст без последнего предложения: адаптер загружается и меняет ответ, но после 1 шага различие минимальное. VRAM infer: allocated 1.15 ГБ, reserved 1.26 ГБ. Логи: `infer_smoke.log`, `infer_smoke_stderr.log`, `infer_exit_code.txt` (= 0).
- `max_length=768` сработал, запас по VRAM есть; отдельная попытка с `--max-length 512` не потребовалась.
- Ограничение соблюдено: только 1 проверочный шаг на инструкционных данных. Адаптер — технический smoke-артефакт, не для оценки качества.

### Диагностический инструкционный прогон (2026-12-20, 130/20, 2 эпохи)

- Данные: `data/processed/sft/instruction_train.jsonl` (130) и `instruction_val.jsonl` (20), 42 группы разбиения, `max_length=768`, `assistant_only_loss=True`.
- Параметры: `Qwen/Qwen2.5-1.5B-Instruct` + LoRA r=16 / alpha=32 / dropout=0.05 по 7 проекциям, 18.46 млн обучаемых параметров (~1.2% базы); `bs=1`, `grad_accum=8`, `lr=2e-4` constant, `fp16`, `paged_adamw_8bit`, 2 эпохи = 34 шага, `seed=42`; `eval_strategy`/`save_strategy` по эпохам.
- Время: `train_runtime` 644.1 с (~10 мин 44 с), пик VRAM 2.53 ГБ allocated.
- Эпоха 1 (шаг 17): `eval_loss=1.4410`, `eval_token_acc=0.6782`.
- Эпоха 2 (шаг 34): `eval_loss=1.4834`, `eval_token_acc=0.6716` — хуже; `load_best_model_at_end=True` выбрал `checkpoint-17`.
- Финальная валидация повторила эпоху 1: `eval_loss=1.4409677`, `eval_token_acc=0.6781976`; средний `train_loss=1.3308`.
- `adapter_model.safetensors` (~70.5 МБ) побайтно совпадает с `checkpoint-17`; `checkpoint-34` отличается.
- Вывод: на этом наборе вторая эпоха не улучшает обобщение; для следующего прогона достаточно 1 эпохи, приоритет — качество данных, а не число эпох.

### Сравнение base vs адаптер на 20 val-примерах (2026-12-20)

- Инструмент: `scripts/compare_adapter.py`; 4-bit NF4, greedy, `max_new_tokens=256`, все 20 val-примеров (7 задач, 6 групп); полное время 1243.8 с.
- Assistant-only loss / token accuracy на эталонных ответах: base `1.6880` / `64.48%`; адаптер `1.4410` / `67.88%`. Адаптер лучше по loss в 20/20, по token accuracy — в 16/20.
- Свободная генерация: среднее лексическое сходство с эталоном (SequenceMatcher, 0..1) base `0.1168`, адаптер `0.2716`; адаптер ближе в 16/20, base — в 4/20.
- Длина ответа: эталон в среднем `214.2` символа, base `584.3`, адаптер `178.4`; base упирался в лимит 256 токенов в 9/20, адаптер — в 0/20.
- По задачам (среднее сходство, base → адаптер): `copyedit` (n=1) 0.820 → 0.922; `rewrite_dialogue` (2) 0.145 → 0.441; `synopsis` (1) 0.055 → 0.415; `cinephilium_qa` (7) 0.059 → 0.220; `source_qa` (4) 0.132 → 0.216; `continue_scene` (1) 0.012 → 0.185; `scene_analysis` (4) 0.056 → 0.156.
- Качественно: адаптер перестал писать вступления, markdown-списки и длинные эссе, держит формат «только ответ» и диалоговый формат; слабые места — фактические неточности и потеря деталей в `source_qa`/`cinephilium_qa`, неполная правка пунктуации в `copyedit`, излишняя краткость в `synopsis`/`scene_analysis`.
- Ограничения: 20 примеров, greedy, 4-bit, лексическое сходство не равно фактической правильности; выводы по задачам с n=1–2 — ориентировочные. Результаты с текстами примеров лежат локально в `adapters/instruction-test-20261220/comparison/` и в git не попадают.

## 7. Что реализовано в `train.py`

- `--max-length` по умолчанию **768** (было 512); проверяется `--max-length >= 1`.
- `--data-file`, `--eval-file`; проверяются на непустоту и формат `messages` с непустым ответом ассистента.
- До загрузки весов каждый train/eval-диалог проверяется на длину и маску ответа на обучающем шаблоне TRL (`dialogue_token_count`); при превышении `--max-length` сообщение указывает датасет, номер записи и число токенов.
- `--model-revision`: ревизия базовой модели передаётся в загрузку весов и `LoraConfig`; сохраняется в `training_summary.json` как `model_revision` (`null`, если не задана и не определена).
- Лосс только по ответам ассистента: датасет подаётся как `messages`, `assistant_only_loss=True` (TRL training chat template Qwen2.5 с `{% generation %}`); инструкция/промпт и служебные токены шаблона маскируются `-100` и в train, и в eval; `training_summary.json` фиксирует `assistant_only_loss: true`.
- При заданном `--eval-file`:
  - `eval_strategy="steps"` при `--eval-steps > 0`, иначе `"epoch"`;
  - `save_strategy` синхронизирована с eval; при валидации по шагам `--save-steps` должен быть кратен `--eval-steps`;
  - без eval `save_strategy="steps"` работает по `--save-steps` независимо;
  - `load_best_model_at_end=True`, `metric_for_best_model="eval_loss"`, `greater_is_better=False`;
  - `save_total_limit=3` по умолчанию;
  - `--early-stopping-patience N` (0 = выключено);
  - `eval_metrics.json` и `training_summary.json` в `--output-dir`.
- `training_summary.json` пишет параметры запуска, `data_sha256`/`eval_sha256`, `metrics_file`, `training_args`, `model_revision`, `best_checkpoint` и `log_history`.
- `--resume-from-checkpoint <путь>`; при возобновлении в `train_metrics.jsonl` добавляется событие `resume` (в мониторе — `ПРОДОЛЖЕНИЕ`), журнал метрик дополняется.
- `--model-id`, `--seed`.
- `LiveMetricsCallback` пишет в `train_metrics.jsonl` (при `--resume-from-checkpoint` — дополняет файл):
  - шаги обучения (`phase="train"`);
  - валидацию (`phase="eval"`, `eval_loss`, `eval_token_accuracy`);
  - события чекпоинтов (`event="checkpoint"`);
  - событие возобновления (`event="resume"`).
- `monitor.ps1` отображает обучение, валидацию, чекпоинты и `ПРОДОЛЖЕНИЕ`; читает только файл из `-MetricsFile` (по умолчанию `C:\ai-finetune\train_metrics.jsonl`), поэтому путь должен совпадать с `--metrics-file` в `train.py`.
- `infer.py` и `chat.py` используют `adapter_loading.py`: читают базовую модель, ревизию и токенизатор из папки адаптера (если сохранённого токенизатора нет — загружают токенизатор базы).

## 8. Известные ограничения и замечания

- Лосс считается только по ответам ассистента (`assistant_only_loss=True`); инструкция/промпт и служебные токены шаблона не участвуют в loss. `adapters/local_v1` обучался со старым режимом (loss по всему диалогу); сравнение с новым прогоном ещё не делалось.
- `expandable_segments not supported on this platform` — безобидное предупреждение PyTorch на Windows, на работу не влияет.
- `Qwen2.5-1.5B-Instruct` имеет контекст 32k токенов, но обучение ограничено `max_length` (сейчас 768) из-за 6 ГБ VRAM.
- Длинные сцены/рецензии нужно резать на логические фрагменты; при валидации делить по целым документам/сценам.
- Текущий `train_metrics.jsonl` и `my_lora_adapter` относятся к демо-данным, не к реальному датасету.
- `infer_last.log` относится к адаптеру после 3 шагов; текущий адаптер после 9 шагов может давать другие ответы.
- Проверочный CUDA smoke-запуск 2026-12-20 (`adapters/cuda-smoke-20261220-153340`, 1 шаг, 768, `assistant_only_loss=True`, инструкционные данные) подтвердил работу обновлённого пайплайна (предпроверка токенов, `adapter_loading.py`, `infer.py`); после 1 шага ответы с адаптером и без различаются минимально, это техническая проверка, а не оценка качества. Адаптер — локальный smoke-артефакт, в git и на HF не публикуется.
- Сравнение base vs адаптер 2026-12-20 сделано на 20 val-примерах в 4-bit greedy; сходство лексическое (SequenceMatcher) и не равно фактической правильности. Задачи с n=1–2 (`copyedit`, `synopsis`, `continue_scene`) и 6 val-групп не дают устойчивой оценки по отдельным задачам.

## 9. Ближайшие шаги

1. Собрать реальный датасет по плану `docs/DATASET_PLAN.md` (первый материал — рецензия пользователя уже сохранён и нарезан).
2. Согласовать формат задач для `chunks_to_sft.py` (стиль/редактура/продолжение сцены) и собрать train/val по `group_key`.
3. Формат SFT-примеров, split по `group_key` и assistant-only лосс проверены на реальных данных (149 примеров); замер на обучении выполнен на инструкционном наборе (раздел 6, 130/20).
4. Локальный адаптер `adapters/local_v1` обучен (3 эпохи) и проверен на 12 golden-промптах: стиль перенял, но инструкции соблюдает хуже базы, есть повторы; переобучение с assistant-only loss проведено на инструкционном наборе (раздел 6), дальше — балансировка и вычитка датасета.
5. Проверить длину 768 на реальных сценах; при OOM — 512/384 или нарезка.
6. Сравнить новый прогон с `assistant_only_loss=True` и `local_v1` (лосс по всему диалогу) по `eval_loss` и golden-промптам.
7. Собрать публичное подмножество (`public=true`: 109 примеров / 36 документов, из них train 107 / 35 и val 2 / 1) и обучить публичный адаптер.
8. Проверить публичный адаптер на утечки приватных текстов.
9. Создать GitHub `lipa-ai`, HF model repo, model card; лицензию выбрать позже.
10. Вести посты в Telegram-канале по плану `docs/TG_CHANNEL.md`.
11. Вычитать проблемные пары перед следующим прогоном: `copyedit` с `answer == context`, фактические неточности в `source_qa`/`cinephilium_qa`, полноту `synopsis`/`scene_analysis`; синтетику в val не добавлять и на собственных выходах адаптер не дообучать.
12. Сбалансировать источники под план (~10% Cinephilium) и расширить человеческий val, чтобы по задачам были n > 1–2.
13. После чистки данных — повторное обучение (достаточно 1 эпохи) и сравнение тем же `scripts/compare_adapter.py`.

## 10. Рабочие правила

- Останавливаться и задавать вопросы перед неоднозначными или рискованными шагами.
- Не устанавливать системные программы без подтверждения.
- Не менять системный PATH.
- Не удалять существующие пользовательские файлы.
- Не выкладывать сценарии, приватные тексты, PII, токены и веса приватного адаптера.
- Все значимые изменения, цифры и решения фиксировать в `docs/`.
- Для Telegram-постов использовать только факты из этой документации и не раскрывать приватные данные.


## 11. Подготовка реальных инструкционных пар (2026-12-20)

- По локальной очереди подготовлено 117 новых пар для 39 документов; 120 пар по реальным источникам вместе с уже существовавшими тремя, 150 инструкционных всего с учётом исходного пакета. Документов без пар — 0.
- Добавлена универсальная задача source_qa (42 пары); новые задачи также включают Cinephilium QA (39), анализ сцены (12), редактуру (11), переписывание диалога (6), синопсис (4), продолжение сцены (3).
- Новые исходные пары, контексты и итоговые наборы находятся только в data/; соблюдены флаги из метаданных (96 новых public=true, 21 public=false), публикации нет.
- Прежние raw, clean, meta, chunks, consent, 149 legacy SFT, проверочный пакет из 33 пар и адаптеры сохранены.
- Проверка Qwen2.5, TRL training template: 150 инструкционных диалогов (166–670 токенов, непустая assistant-маска, лимит 768); 117 новых пар проверены и во всех вариантах инструкций (максимум 695). Разбиение по документам и связанным произведениям: 130 train / 20 val, 42 эффективные группы; дополнительный вариант с legacy — 263 / 36 (299 всего). Пересечения групп отсутствуют.
- Добавлен scripts/prepare_instruction_dataset.py для локальной воспроизводимой сборки; обновлена инструкция INSTRUCTION_SFT.md. Обучение, публикация, commit/push и перезапись адаптеров не выполнялись.
- Баланс источников ещё не оптимизирован под план ~10% Cinephilium; набор не является публичной сборкой.
