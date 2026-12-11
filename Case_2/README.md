# Кейс 2: восстановление процесса по журналу событий

Автор: Плехов Сергей Владимирович, группа ИВТб-2305-06-00

## Файлы
- `Otchet_Keis_2.pdf` - отчёт (метод, активности, развилки, возвраты, примеры, гипотезы, роль AI).
- `process_schema.png` / `process_schema.svg` - схема процесса с легендой.
- `variants.csv` - таблица полных вариантов (Variant, Route, NumberOfCases, Share).
- `student_transitions.csv` - пары непосредственно следующих активностей.
- `analysis.py` - код анализа.
- `students.csv` - исходный журнал событий.

## Как запустить
1. Нужен Python 3.9+ и pandas: `pip install pandas`. Для картинки схемы нужен Graphviz (команда `dot`);
   без него скрипт сохранит `process_schema.dot`, а таблицы посчитает.
2. В папке с файлами выполните: `python3 analysis.py students.csv out`
3. Результаты появятся в папке `out/`: `variants.csv`, `student_transitions.csv`, `checks.json`
   (все числа отчёта), `timing.csv`, `transitions_with_counts.csv`, схема.

## Как упорядочен журнал
События группируются по `ProcessInstanceId` и сортируются по числовому `EventIndex`
(колонка приводится к `int`). Повторы активностей внутри экземпляра не удаляются.
