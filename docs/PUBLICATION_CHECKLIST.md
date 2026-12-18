# Чек-лист публикации `lipa-ai`

Пока ничего не публикуем; чек-лист на будущее.

## 1. Что куда

| Сущность | GitHub `lipa-ai` | HF публично | Локально |
|---|---:|---:|---:|
| Код (`train.py`, `infer.py`, `monitor.ps1`, `scripts/`) | ✅ | — | ✅ |
| Документация (`README`, `docs/`) | ✅ | — | ✅ |
| Сценарии (старый + новый) | ❌ | ❌ | ✅ |
| Присланный текст знакомого | ❌ | ❌ | ✅ |
| Приватный адаптер | ❌ | ❌ | ✅ |
| Ваши рецензии | ❌ (или отдельно) | ✅ (если решим) | ✅ |
| Статья о Cinephilium | ❌ (или отдельно) | ✅ (если решим) | ✅ |
| Публичный адаптер | ❌ (ссылка на HF) | ✅ | ✅ |
| Публичный датасет (статья/рецензии) | ❌ | ✅ (опционально) | ✅ |

## 2. Перед созданием репозитория

- [x] Решено, где локально лежит репозиторий — `C:\ai-finetune` (git `main`, коммит `28fccc6`).
- [x] GitHub CLI установлен (2.108.0, per-user).
- [x] Пройден `gh auth login` (аккаунт `Fearrlesz`).
- [x] Создан публичный GitHub-репозиторий `Fearrlesz/lipa-ai` и выполнен push `main`.
- [ ] Выбрана лицензия (MIT/Apache-2.0/другая) или осознанно отложена.
- [x] `.gitignore` исключает `.venv/`, `data/`, `data_private/`, `*.log`, `my_lora_adapter*/`, `__pycache__/`, `.env`, токены.
- [x] В первом коммите нет секретов, весов и приватных данных (проверено `git status`).

## 3. `.gitignore` (минимум)

```gitignore
.venv/
__pycache__/
*.pyc
*.log
.env
data/raw/
data/private/
my_lora_adapter*/
checkpoint-*/
_smoke_*/
```

## 4. Перед публикацией адаптера

- [ ] Публичный адаптер обучен только на разрешённых данных (статья, свои рецензии, публичные термины Cinephilium).
- [ ] Приватные сценарии и присланный текст не использовались в публичном адаптере.
- [ ] Проверка на утечки: подать начала сцен/фраз из приватных текстов и убедиться, что модель не цитирует их дословно.
- [ ] Проверка `eval_loss` и ручное сравнение base vs adapter на golden-промптах.
- [ ] В model card указаны: база, QLoRA-конфиг, данные, ограничения, железо, оценка.
- [ ] Указана лицензия/условия использования.
- [ ] Нет PII и чужих текстов без согласия.

## 5. Перед публикацией датасета (если решим)

- [ ] Только статья и свои рецензии (или иные разрешённые тексты).
- [ ] Удалены PII, чужие данные, сырые TMDB-метаданные (если это нарушает условия).
- [ ] Указаны лицензия и атрибуция.
- [ ] Датасет не содержит фрагментов сценариев и присланного текста.

## 6. GitHub `lipa-ai` — структура

```text
lipa-ai/
├── README.md
├── LICENSE                  (позже)
├── requirements.txt
├── train.py
├── infer.py
├── chat.py
├── monitor.ps1
├── .gitignore
├── scripts/
│   └── split_dataset.py
└── docs/
    ├── PROJECT_LOG.md
    ├── DECISIONS.md
    ├── DATASET_PLAN.md
    ├── TG_CHANNEL.md
    ├── PUBLICATION_CHECKLIST.md
    ├── MODEL_CARD.md        (позже)
    └── DATA_CARD.md         (позже)
```

## 7. Команды после согласования места

```powershell
Set-Location C:\ai-finetune
git init
git branch -M main
git add README.md requirements.txt train.py infer.py chat.py monitor.ps1 scripts docs .gitignore
git commit -m "Initial QLoRA scriptwriter assistant pipeline"
# remote и push — после создания пустого репозитория lipa-ai на GitHub
```

Перед `git add` проверить `git status`, чтобы не добавить данные, веса, логи и `.venv`.
