# Перенос группового знания в cold-start рекомендациях

Исследовательский проект курса «Научная студия». Первая часть — аудит воспроизводимости TaNP/FANP и сравнение с простым ранжированием. Вторая — улучшение алгоритмического контроля через группы пользователей, соседство объектов и смешивание рангов.

[Актуальный текст исследования в PDF](paper/main.pdf)

Первая полная версия статьи от **10 декабря 2026** включает аудит нейронных
моделей, наблюдение о силе популярности на LastFM, алгоритмические улучшения,
контроли смесей и проверку трёх дополнительных разбиений. Статья последовательно
описывает данные, постановку, методы, результаты и ограничения.
[Числа и происхождение](results/reported/README.md),
[карта требований курса](docs/paper_requirements_map.md),
[аналитическая карта 42 источников](linkreview.md).
Сборка таблиц, рисунков и PDF: `./scripts/build_paper.sh`.

## Алгоритмический эксперимент: LastFM и MovieLens

[Открыть новый ноутбук в Colab](https://colab.research.google.com/github/vladimirlavrentyev/cu-cold-start-recommendation-research/blob/main/notebooks/algorithmic_groups_colab.ipynb).
Используйте обычный CPU. Первая часть сопоставляет заново рассчитанные простые
контроли с опубликованными и прежними нейросетевыми результатами. Вторая
подбирает на validation представления истории, число групп, расстояния,
назначения, сглаживание и способы смешивания групповых прогнозов.
Затем выбранные варианты оцениваются на фиксированном test.
Настройки и завершённые варианты сохраняются на Drive; в конце выгружается
ZIP с таблицами, индивидуальными эффектами, графиками и исходным кодом.
[Протокол и ограничения](docs/algorithmic_groups_experiment.md),
[параметры](configs/algorithmic_groups_v1.json).
Результаты трёх выполненных алгоритмических блокнотов включены в текущий PDF; агрегаты сохранены с указанием источника. Полные новые архивы предсказаний пока не импортированы.

### Продолжение: группы и Item-kNN

[Открыть второй ноутбук в Colab](https://colab.research.google.com/github/vladimirlavrentyev/cu-cold-start-recommendation-research/blob/main/notebooks/algorithmic_improvements_colab.ipynb).
Уточнение числа групп, подбор ранговой смеси групп и Item-kNN на validation,
прямые парные сравнения и проверка устойчивости на переразбиениях фиксированного
пула пользователей. Работает на CPU, читает результаты V1 и пишет в отдельную
папку Drive. [Протокол и ограничения](docs/algorithmic_improvements.md).

### Завершающие проверки: абляции смесей

[Открыть третий ноутбук в Colab](https://colab.research.google.com/github/vladimirlavrentyev/cu-cold-start-recommendation-research/blob/main/notebooks/algorithmic_final_checks_colab.ipynb).
Прямые интервалы schedule против fixed по готовому V2; равноправные смеси
групп/kNN/общего прогноза; MovieLens factorial K × сглаживание; отдельные
проверки устойчивости и таблицы для оформления.
Источник V2 используется только для чтения, вывод — в отдельную папку V3.
[План и ограничения](docs/algorithmic_final_checks.md).

## Исследовательский вопрос

Даёт ли явная группировка пользователей прибавку к сильным простым методам
рекомендаций при короткой истории и насколько она устойчива при смене пользователей?
Исходная гипотеза о вреде группового переноса остаётся частью аудита,
но не считается подтверждённым основным результатом.

## Текущий этап

Завершены три алгоритмических этапа. На MovieLens смесь групп и соседства даёт
75.97% NDCG@10 против 73.98% у среднего рейтинга. При сравнении со смесью
сглаженного среднего и соседства добавочная прибавка групп составляет 0.264 п.п.
на основном разбиении и в среднем 0.087 п.п. на трёх дополнительных.
На LastFM устойчивое преимущество групп над соседством не установлено.
Интервалы условны, тест уже использовался при разведочном анализе.

Ниже сохранена информация о завершённой нейронной части проекта.


Зафиксирован baseline проекта на **MovieLens-1M**: TaNP Gating-FiLM без года,
embedding 32, исправленная кластеризационная потеря и пакетный backend.
Выбран checkpoint эпохи 72 по validation NDCG@10; test NDCG@10 — **73.462%**.
Это принятый baseline для исследования переноса, а не точная репликация таблицы статьи.

Базовый эксперимент Group/Personal проверил два разных эффекта: повторное обучение
без групповой памяти и отключение групповой ветки готовой модели. Полученные
результаты указывают на слабое влияние групповой ветки в принятом TaNP;
это наблюдение текущего протокола, а не доказательство ненужности группового переноса.
[Ноутбук эксперимента](https://colab.research.google.com/github/vladimirlavrentyev/cu-cold-start-recommendation-research/blob/main/notebooks/tanp_group_transfer_colab.ipynb),
[протокол и ограничения](docs/group_transfer_experiment.md).

Выполнены первые обучения **FANP и FANP-M на MovieLens и LastFM**:
[открыть новый Colab](https://colab.research.google.com/github/vladimirlavrentyev/cu-cold-start-recommendation-research/blob/main/notebooks/fanp_baselines_colab.ipynb).
Реализованы условный авторегрессионный flow, отдельные личное и групповое
представления, три памяти из приложения статьи и адаптивный декодер.
По умолчанию — четыре обучения: два варианта × два датасета × seed 2020.
Предусмотрены CUDA для A100/L4/T4, сохранение каждой эпохи, resume, отдельная
итоговая test-оценка и сравнение с train-only популярностью/средним рейтингом.

Это реализация по статье с явно обозначенными решениями реконструкции. Полные FANP-обучения завершены: на MovieLens NDCG@10 равна 73.729%
для FANP и 73.440% для FANP-M; средний рейтинг фильма даёт 73.977%.
На LastFM обе модели уступают популярности. Эти результаты имеют один
training seed и не заявляются улучшением опубликованных таблиц. [Соответствие статье, настройки и ограничения](docs/fanp_implementation.md).

Для проверки готовых моделей подготовлен отдельный
[Colab с диагностикой FANP](https://colab.research.google.com/github/vladimirlavrentyev/cu-cold-start-recommendation-research/blob/main/notebooks/fanp_diagnostics_colab.ipynb).
Он анализирует прогнозы и компоненты loss, измеряет чувствительность к истории
и групповой модуляции на validation, затем коротко дообучает копии checkpoint
на нескольких train-пользователях. Бейзлайн не перезаписывается, test не оценивается.


MovieLens использует тот же train40, что и принятый TaNP. LastFM — прежний
авторский архив с порогом30–200, а не точный протокол FANP40–200; его результаты
остаются диагностическими. Десять inference-повторов не заменяют независимые
обучения с разными seed. Исторические результаты ниже относятся к прежним
конфигурациям и не заменяют принятый MovieLens baseline.

## Быстрый старт

Подготовить окружение:

```bash
./scripts/setup_cpu.sh
```

Если данные ещё не распакованы:

```bash
cd third_party/TaNP
unzip data.zip
cd ../..
```

Проверить команду без обучения:

```bash
python run_experiment.py --config configs/smoke.json --dry-run
```

Запустить короткий эксперимент. Одна команда выполнит обучение, сохранит метрики и построит графики:

```bash
python run_experiment.py --config configs/smoke.json
```

Полный CPU-запуск:

```bash
python run_experiment.py --config configs/baseline_cpu.json
```

## Обучение Gating-FiLM на Colab T4

Готовый ноутбук: `notebooks/tanp_gating_film_colab.ipynb`.

Он выполняет четыре шага:

1. проверяет доступность CUDA и T4;
2. подготавливает LastFM, MovieLens-1M и реконструированный Gowalla;
3. последовательно обучает отдельный TaNP Gating-FiLM на каждом датасете;
4. сохраняет три checkpoint и общую таблицу метрик.

Те же команды без ноутбука:

```bash
python scripts/prepare_datasets.py --dataset all --seed 2020
python run_experiment.py --suite configs/tanp_gating_film_colab.json --dry-run
python run_experiment.py --suite configs/tanp_gating_film_colab.json --skip-existing --resume
```

`requirements-colab.txt` намеренно не устанавливает PyTorch: используется уже
установленная в Colab CUDA-сборка.

### Ограничение воспроизводимости данных

Авторы опубликовали готовые эпизоды только для LastFM. MovieLens-1M строится из
официального архива GroupLens. Для Gowalla точный авторский сплит и negative
sampling недоступны, поэтому `scripts/prepare_datasets.py` создаёт
детерминированную реконструкцию из данных NGCF и записывает её параметры в
`manifest.json`. Сравнение с таблицей статьи для Gowalla будет приближённым,
пока не получены исходные данные авторов.

## Результаты запуска

- `artifacts/runs/<run_name>/` — checkpoint, исходный лог и точная команда запуска;
- `results/<run_name>_metrics.csv` — компактная таблица метрик;
- `results/tanp_gating_film_seed2020_summary.csv` — финальные метрики трёх датасетов;
- `paper/figures/<run_name>_metrics.pdf` — векторный рисунок для статьи;
- `paper/figures/<run_name>_metrics.png` — рисунок для быстрой проверки.

### Опубликованный baseline

Завершены три запуска TaNP Gating-FiLM с seed 2020. Ниже приведены метрики
последней, сотой эпохи при $K=10$.

| Датасет | Precision@10 | NDCG@10 | MAP@10 |
|---|---:|---:|---:|
| LastFM | 87.42% | 80.81% | 84.95% |
| MovieLens-1M | 62.17% | 75.11% | 50.65% |
| Gowalla (реконструкция) | 62.08% | 60.41% | 45.16% |

Полная таблица: `results/tanp_gating_film_seed2020_summary.csv`. Сводный
рисунок: `paper/figures/tanp_gating_film_seed2020_summary.pdf`. Gowalla
использует реконструированную выборку и поэтому не сравнивается напрямую с
опубликованным числом статьи.

### Повторение настроек статьи на LastFM

Отдельная конфигурация
`configs/tanp_gating_film_article_lastfm.json` использует 150 эпох,
`lr=5e-5`, embeddings размерности 32, `lambda=0.1` и 20 центроидов.
Checkpoint выбирается по `NDCG@10` на validation, после чего test оценивается
10 раз для учёта стохастического латентного представления. Готовый запуск для
Colab T4 находится в `notebooks/tanp_article_lastfm_colab.ipynb`, подробный
протокол — в `docs/article_aligned_reproduction.md`. Исходный baseline и его
артефакты этот эксперимент не изменяет.

Сверка формул метрик и правила выбора эпохи с исходным кодом авторов:
`docs/lastfm_metric_protocol_audit.md`.

Поиск размеров скрытых слоёв на авторском сплите LastFM (три заранее
зафиксированных кандидата, два новых обучения, выбор только по validation):
`docs/lastfm_hidden_sweep.md` и `notebooks/tanp_lastfm_hidden_sweep_colab.ipynb`.

Последняя ячейка article-aligned ноутбука отдельно оценивает модель эпохи 149
через `evaluate_checkpoint.py`. Отдельная проверка авторского цикла с оценкой test
после каждой эпохи: `docs/lastfm_author_loop_diagnostic.md` и
`notebooks/tanp_lastfm_author_loop_colab.ipynb`. Проверка функции потерь
из статьи — `notebooks/tanp_lastfm_bce_colab.ipynb`: NDCG@10 на LastFM
составила 81.19% против 82.10% в статье. Сводка всех девяти метрик —
в `docs/lastfm_author_loop_diagnostic.md`. Серия контролируемых запусков и повторов с
другими seed находится в `notebooks/tanp_lastfm_controlled_colab.ipynb`;
она проверяет влияние числа эпох, learning rate и параметров кластеризации.

Для проверки расхождений между статьёй и опубликованным кодом подготовлен
`notebooks/tanp_lastfm_protocol_variants_colab.ipynb`. Он последовательно
сравнивает восемь заранее заданных конфигураций на одном сплите LastFM:
функцию потерь, расстояние до центроидов, преобразование группового
представления, формирование support/query и две ширины сети. Готовые MSE/BCE
checkpoint с Google Drive используются повторно при наличии. Таблица и график
обновляются в отдельном каталоге Drive по мере завершения запусков.

Новый фиксированный протокол LastFM с BCE, квадратом расстояния,
преобразованием группового представления и 20 взаимодействиями в support:
`notebooks/tanp_lastfm_final_grid_colab.ipynb`. Он проверяет размерности 16/32,
100/150 эпох и отдельно сохраняет модели, выбранные по validation P@5,
NDCG@10 и MAP@10. Открытые расхождения статьи и опубликованного кода,
включая состав LastFM и будущие MovieLens/Gowalla, зафиксированы в
`docs/tanp_reproduction_open_questions.md`.

Чтобы отдельно проверить влияние состава support, используйте
`notebooks/tanp_lastfm_support_split_colab.ipynb`. Он сравнивает фиксированные
20 наблюдений с повторным случайным выбором ровно 20 наблюдений при каждом
обновлении модели; остальные настройки одинаковы (embedding 32, 150 эпох).
Основной checkpoint в обоих вариантах выбирается по validation NDCG@10.

Отдельную реконструкцию на исходных прослушиваниях MKR запускает
`notebooks/tanp_lastfm_mkr_raw_query_negatives_colab.ipynb`. Подготовка данных
в `scripts/prepare_lastfm_mkr_raw.py` отбирает положительные истории 40–200,
оставляет 20 положительных событий в support и добавляет отрицательные только
в query. Данные, модель и отчёт не смешиваются с опубликованным `lastfm_20`;
различие протоколов описано в `docs/tanp_reproduction_open_questions.md`.

Отдельный запуск на MovieLens-1M с 150 эпохами и выбором checkpoint по
validation находится в `notebooks/tanp_article_movielens_colab.ipynb`. Он
сохраняет модель на Google Drive и сравнивает все девять test-метрик со статьёй
и прежним baseline на 100 эпох; конфигурация —
`configs/tanp_gating_film_article_movielens.json`.

Для фиксации итогового baseline на опубликованном авторами LastFM подготовлен
`notebooks/tanp_lastfm_final_baseline_colab.ipynb`. Его отдельный конфиг —
`configs/tanp_gating_film_lastfm_final.json`. Ноутбук проверяет состав данных,
замораживает конфигурацию, сохраняет checkpoint и все девять test-метрик,
а также рассчитывает контроль по популярности объектов на тех же эпизодах.
Числа статьи используются только для сравнения, не для выбора модели.

Отдельная подготовка MovieLens-1M с признаками MeLU находится в
`scripts/prepare_movielens_melu.py`; Colab-аудит данных — в
`notebooks/tanp_movielens_melu_data_audit_colab.ipynb`. Проверенные
числа и расхождение с таблицей статьи описаны в
`docs/movielens_melu_reproduction.md`. Ноутбук
`notebooks/tanp_movielens_melu_content_colab.ipynb` обучает TaNP с признаками.
Дополнительный ID-контроль в
`notebooks/tanp_movielens_melu_id_control_colab.ipynb` служит только для
диагностики влияния входных признаков и не требуется для воспроизведения
строки TaNP из статьи. Его протокол описан в
`docs/movielens_content_vs_id_control.md`.

Для проверки неоднозначностей статьи и кода по MovieLens-1M подготовлен
`notebooks/tanp_movielens_embedding_history_colab.ipynb`: четыре варианта
итоговой размерности embedding (16/32) и минимальной длины истории (30/40).
Общие пользователи сохраняют одинаковые support/query эпизоды, модели
обучаются отдельно; пороги истории меняют состав теста и поэтому
сопоставляются со статьёй только как диагностические протоколы.

## Структура

```text
.
├── configs/                  параметры экспериментов
├── src/cold_start_research/ вычисления и визуализация
├── third_party/TaNP/        авторская реализация TaNP
├── data/                     локальные исследовательские датасеты
├── artifacts/runs/          локальные сырые результаты и checkpoints
├── results/                 компактные таблицы
├── paper/                   текст статьи и итоговые рисунки
├── slides/                  материалы докладов
├── scripts/                 настройка окружения и служебные команды
├── docs/                    технические заметки
└── run_experiment.py        единая точка запуска
```

## Внешний код

TaNP: Xixun Lin et al., *Task-adaptive Neural Process for User Cold-Start Recommendation*, WWW 2021. Исходный репозиторий подключён как Git remote `upstream`.
