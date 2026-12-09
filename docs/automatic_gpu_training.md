# Автоматический выбор режима обучения по GPU

`scripts/run_tanp_auto.py` читает обычную JSON-конфигурацию эксперимента.

- Первый видимый CUDA GPU — A100: пакетный режим, если training_split=episode
  и dropout_rate=0. Поддерживаются A100 SXM/PCIe и MIG-имена.
- Другой GPU: прежний последовательный режим обучения на этом GPU.
- Нет CUDA: последовательный режим на CPU, с явным сообщением.
- Если конфигурация несовместима с пакетным режимом, используется обычный,
  а причина выводится до старта. После ошибки обучения автоматического скрытого
  перехода между режимами нет.

```bash
python -u scripts/run_tanp_auto.py --config /path/to/config.json --resume --skip-existing --skip-plots
```

Проверить выбор, ничего не обучая и не записывая:

```bash
python scripts/run_tanp_auto.py --config /path/to/config.json --dry-run
```

Learning rate, batch_size, эпохи, seed, признаки и эпизоды не меняются.
Имя нового запуска получает `_auto_cuda_packed`, `_auto_cuda_serial` или
`_auto_cpu_serial`. Поэтому смена A100 на T4 создаёт отдельный запуск, а не
переключает реализацию в середине обучения. При возвращении к прежнему режиму
`--resume --skip-existing` продолжает его checkpoint или пропускает готовую модель.
Старые baseline с исходными именами не перезаписываются и автоматически не
считаются результатами нового auto-запуска.

Для конфигурации `with_year` из текущего Colab:

```python
import subprocess, sys
from pathlib import Path
project = Path('/content/cu-cold-start-recommendation-research')
root = Path('/content/drive/MyDrive/tanp_movielens_year_comparison_v1_seed2020')
config = root / 'configs/tanp_gating_film_movielens_final_v1_seed2020_with_year.json'
subprocess.run([
    sys.executable, '-u', 'scripts/run_tanp_auto.py', '--config', str(config),
    '--resume', '--skip-existing', '--skip-plots',
], cwd=project, check=True)
```

Это отдельный запуск. Текущий ноутбук baseline не переключается на auto-режим.
Для решения о выгодности A100 сначала стоит измерить ускорение с помощью
`scripts/benchmark_tanp_batching.py`, см. `docs/gpu_batching.md`.
Пакетный режим сохраняет текущую функцию потерь, включая описанную там особенность
кластеризационной нормировки; научное исправление этого слагаемого — отдельная задача.
