# Пакетное обучение TaNP: экспериментальный режим

`src/cold_start_research/packed_tanp.py` объединяет задачи разной длины в один
расчёт embedding, encoder, memory и Gating-FiLM/FiLM. Агрегации и prediction loss
считаются отдельно для каждого пользователя, затем усредняются по пользователям.
Длинные query не получают больший вес. Перенос на GPU выполняется для четырёх
объединённых тензоров вместо четырёх тензоров на каждого пользователя.

Поддержаны `training_split=episode`, `dropout_rate=0`, MSE/BCE и два декодера.
Параметры и ключи state_dict остаются прежними. Проверены предсказания, loss,
градиенты и один шаг Adam против последовательного кода при одном и том же
латентном шуме; тесты включают разные длины support/query и год 0/1.

Не обещается побитовое совпадение: меняется порядок операций FP32 и выборки
случайных чисел. Поэтому нельзя незаметно переключать backend посреди старого
эксперимента. Новые запуски получают суффикс `_packed` и отдельную конфигурацию.
По текущему протоколу validation пока остаётся последовательной; ускорение
одного шага обучения не равно ускорению всей эпохи. Batch size и precision
не изменяются. AMP/TF32 намеренно не включаются.

## Измерение в Colab

Запускать после завершения текущей ячейки обучения. Бенчмарк читает сохранённый
checkpoint и несколько реальных обучающих батчей. Делает пробные шаги на временных
копиях моделей в памяти и не сохраняет новые веса. Не меняет результаты baseline.

```python
import subprocess, sys
from pathlib import Path
project = Path('/content/cu-cold-start-recommendation-research')
root = Path('/content/drive/MyDrive/tanp_movielens_year_comparison_v1_seed2020')
name = 'tanp_gating_film_movielens_final_v1_seed2020_no_year'
subprocess.run([
    sys.executable, '-u', 'scripts/benchmark_tanp_batching.py',
    '--run-dir', str(root / 'artifacts/runs' / name),
    '--data-dir', '/content/tanp_movielens_final_v1_data',
    '--device', 'cuda', '--batch-size', '32', '--warmup', '3', '--steps', '20',
    '--output', str(root / 'results' / 'gpu_batching_benchmark.json'),
], cwd=project, check=True)
```

Итог `step_speedup` — отношение медианного времени обычного шага к пакетному.
Значение >1 означает ускорение. Прогрев и CUDA synchronization включены. Время
не включает загрузку файлов, validation и checkpoints. Не следует использовать
числа короткой проверки CPU как оценку выигрыша на A100.

## Новый запуск с ускорением

```bash
python scripts/run_tanp_packed.py --config /path/to/experiment.json --resume --skip-existing --skip-plots
```

Конфигурация получает суффикс `_packed`. Используются исходные данные и эпизоды;
отдельный sidecar фиксирует SHA256 backend и кода модели. Не изменяет уже
обучаемые варианты `no_year`/`with_year` и их provenance. Обёртка вызывает ту же
точку запуска через отдельный `train_tanp_packed.py`. Test остаётся отложенным,
если в исходной конфигурации задан `defer_test=true`.

## Обнаруженная особенность исходного clustering loss

Текущий последовательный код складывает назначения формы `[1,K]` в `[B,1,K]`.
Затем нормирует target через `sum(dim=1)`: эта ось имеет длину 1, поэтому target
становится единицами, а не распределением. Пакетный backend специально повторяет
эту операцию: исправление потери было бы отдельным изменением алгоритма. Перед
научными выводами о групповом переносе требуется отдельный аудит этого слагаемого.
