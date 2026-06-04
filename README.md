# Лабораторная работа №4

Тема: реализация и формализация подхода к автоматической маршрутизации helpdesk-заявок.

## Состав

- `lr4_formalized_pipeline.py` — воспроизводимый pipeline для классификации `queue`.
- `lr4_formalized_approach_report.docx` — отчет по ЛР4.
- `lr4_article_draft.docx` — черновик раздела статьи.
- `lr4_formalized_approach_presentation.pptx` — презентация на 5–7 слайдов.
- `lr4_outputs_full/lr4_metrics.json` — метрики на полном датасете.
- `lr4_outputs/lr4_metrics.json` — метрики quick-режима с GridSearchCV.
- `requirements.txt` — зависимости.
- `data/README.md` — ссылка на датасет.

## Датасет

Используется датасет Tobi-Bueck/customer-support-tickets:
https://huggingface.co/datasets/Tobi-Bueck/customer-support-tickets

CSV нужно скачать вручную и положить как:

```bash
data/customer_support_tickets.csv
```

## Запуск

Быстрая проверка:

```bash
python lr4_formalized_pipeline.py --data data/customer_support_tickets.csv --quick
```

Быстрая проверка с подбором гиперпараметров:

```bash
python lr4_formalized_pipeline.py --data data/customer_support_tickets.csv --quick --tune
```

Полный baseline-запуск:

```bash
python lr4_formalized_pipeline.py --data data/customer_support_tickets.csv --output-dir lr4_outputs_full
```

## Основной результат baseline

- Test accuracy: 0.4118
- Test macro-F1: 0.3888
- Test weighted-F1: 0.4156
