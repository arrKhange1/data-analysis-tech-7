# Лабораторная работа №7. Классификация

Дисциплина — Технологии анализа данных Datamining.

## Как запустить

Установить Python и выполнить команды из папки проекта. Исходные данные лежат в файле `data/база.csv`.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python booking_data.py
python prepare.py
python features.py
python classification.py
python tuning.py
```

## Пункты задания

| Пункт | Что сделано | Файл |
| --- | --- | --- |
| 1 | Загрузка данных о бронированиях | [booking_data.py](booking_data.py) |
| 2 | Отбор жилья с известным исходом и кодирование результата | [booking_data.py](booking_data.py) |
| 3 | Преобразование типов и кодирование категорий | [prepare.py](prepare.py) |
| 4 | Заполнение пропусков и удаление строк без варианта оплаты | [prepare.py](prepare.py) |
| 5 | Расчёт цены за квадратный метр и скидки в процентах | [features.py](features.py) |
| 6 | Нормализация признаков | [features.py](features.py) |
| 7 | Подсчёт отмен и продаж | [prepare.py](prepare.py) |
| 8 | Разделение таблицы на факторы и целевой признак | [features.py](features.py) |
| 9 | Случайное разбиение на обучение и тест | [features.py](features.py) |
| 10 | Обучение KNN | [classification.py](classification.py) |
| 11 | Обучение дерева решений | [classification.py](classification.py) |
| 12 | Прогнозы на обучении и тесте | [classification.py](classification.py) |
| 13 | Расчёт Precision, Recall и F1 | [classification.py](classification.py) |
| 14 | Сравнение моделей и разбор метрик | [Отчёт PDF](report/ХалиловАА_Отчет_ЛР7.pdf) |
| 15 | Подбор числа соседей и глубины дерева, графики метрик | [tuning.py](tuning.py) |

Прогнозы, таблицы метрик и графики сохраняются в папку `results`. В отчёте есть результаты, ответы и полный исходный код. [PDF](report/ХалиловАА_Отчет_ЛР7.pdf) · [Word](report/ХалиловАА_Отчет_ЛР7.docx)
