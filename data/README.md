# Data

Исходный датасет не включен в репозиторий, чтобы не дублировать внешний источник и не раздувать размер проекта.

Скачать датасет можно здесь:
https://huggingface.co/datasets/Tobi-Bueck/customer-support-tickets

Ожидаемый локальный путь для запуска:

```text
data/customer_support_tickets.csv
```

Используемые поля baseline-модели:
- subject
- body
- language
- queue

Поля answer, type, priority и tag_* не используются в baseline-модели, чтобы избежать протечки данных.
