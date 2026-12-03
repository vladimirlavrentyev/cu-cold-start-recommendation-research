# Article-aligned TaNP reproduction

Этот запуск не заменяет уже опубликованный baseline с параметрами авторского
`train.sh`. Он проверяет настройки, явно описанные в статье TaNP, на LastFM —
единственном наборе данных, для которого в репозитории есть подготовленный
авторами архив.

## Зафиксированный протокол

- TaNP Gating-FiLM, seed 2020;
- разбиение пользователей 7:1:2;
- support set из 20 взаимодействий;
- 150 эпох и learning rate `5e-5`;
- выходная размерность user/item embeddings 32;
- `lambda=0.1` и 20 центроидов — лучшие значения для Gating-FiLM на LastFM
  в анализе чувствительности статьи;
- checkpoint выбирается по `NDCG@10` на validation;
- test не используется для выбора эпохи или параметров;
- выбранный checkpoint оценивается на test 10 раз, поскольку латентный вектор
  TaNP сэмплируется и во время inference.

Размеры скрытых слоёв оставлены как в компактной конфигурации публичного
`train.sh`: статья перечисляет пространство поиска, но не сообщает выбранную
комбинацию для каждого датасета. Их подбор следует проводить отдельным
контролируемым экспериментом.

## Запуск в Colab T4

```bash
python scripts/prepare_datasets.py --dataset lastfm
python run_experiment.py --config configs/tanp_gating_film_article_lastfm.json --dry-run
python run_experiment.py --config configs/tanp_gating_film_article_lastfm.json --resume
```

Для хранения артефактов на Google Drive сначала создайте копию JSON-конфига и
замените в ней `output_dir`, `results_dir` и `figures_dir` абсолютными путями
в смонтированном каталоге Drive, как это уже сделано в основном Colab-ноутбуке.

## Артефакты

В каталоге запуска создаются:

- `<run>.validation.log` — метрики validation для всех 150 эпох;
- `<run>.best.pt` — лучший checkpoint по validation;
- `<run>.final.pt` — состояние модели после последней эпохи;
- `<run>.pt` — выбранный checkpoint, используемый для итогового test;
- `<run>.selection.json` — выбранная эпоха и validation-метрика;
- `<run>.test_metrics.json` — среднее и стандартное отклонение test-метрик;
- `<run>.log` — итоговые средние test-метрики в формате существующего пайплайна.

Текущие baseline-модели и конфигурация
`configs/tanp_gating_film_colab.json` не изменяются.

## Оценка последней эпохи без переобучения

Чтобы проверить, использовали ли авторы последнюю эпоху вместо лучшего
validation-checkpoint, можно отдельно оценить сохранённый `*.final.pt`:

```bash
python evaluate_checkpoint.py --run-dir /path/to/run --checkpoint /path/to/run/run_name.final.pt --data-dir third_party/TaNP/data/lastfm_20 --repeats 10 --device cuda
```

Обновлённый `notebooks/tanp_article_lastfm_colab.ipynb` выполняет эту команду
в последней ячейке и сохраняет `*.final_test_metrics.json` рядом с моделью.

## Контролируемые запуски

Конфигурация `configs/tanp_gating_film_lastfm_controlled_suite.json`
последовательно проверяет:

1. параметры публичного `train.sh`, но 150 эпох и выбор по validation;
2. тот же протокол с `lr=5e-5`;
3. тот же протокол с `lr=5e-5`, `lambda=0.1` и 20 центроидами.

Во всех трёх случаях выходная размерность embedding остаётся равной 16. Поэтому
сравнение третьего запуска с article-aligned экспериментом отдельно показывает
эффект перехода от 16 к 32. Для запуска предназначен ноутбук
`notebooks/tanp_lastfm_controlled_colab.ipynb`.
