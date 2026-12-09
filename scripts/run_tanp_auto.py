#!/usr/bin/env python3
"""Select packed training on A100 and reference training on other devices."""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def detect_device():
    import torch
    if torch.cuda.is_available():
        return {'device': 'cuda', 'gpu': torch.cuda.get_device_name(0)}
    return {'device': 'cpu', 'gpu': None}


def select_backend(hardware, parameters):
    name = hardware.get('gpu') or ''
    is_a100 = hardware['device'] == 'cuda' and re.search(
        r'(^|[^A-Z0-9])A100($|[^A-Z0-9])', name.upper()) is not None
    if not is_a100:
        return 'serial', 'Выбран обычный режим: устройство не A100.'
    if parameters.get('training_split', 'random') != 'episode':
        return 'serial', 'На A100 выбран обычный режим: пакетный режим требует training_split=episode.'
    if parameters.get('dropout_rate', 0) != 0:
        return 'serial', 'На A100 выбран обычный режим: пакетный режим проверен только с dropout_rate=0.'
    return 'packed', 'Обнаружен A100: выбран пакетный расчёт задач внутри батча.'


def prepare_launch(raw, hardware, remaining, project_root=ROOT):
    backend, reason = select_backend(hardware, raw['parameters'])
    config = deepcopy(raw)
    # Separate names protect existing serial/packed baselines from overwrite and
    # prevent switching backends implicitly when a Colab runtime changes its GPU.
    suffix = f"_auto_{hardware['device']}_{backend}"
    if not config['run_name'].endswith(suffix):
        config['run_name'] += suffix
    config['device'] = hardware['device']
    for field in ('data_dir', 'output_dir', 'results_dir', 'figures_dir'):
        config[field] = str((project_root / config[field]).resolve())
    if config['parameters'].get('content_features_path'):
        config['parameters']['content_features_path'] = str(
            (project_root / config['parameters']['content_features_path']).resolve())
    path = Path(config['output_dir']).parent / 'configs' / (config['run_name'] + '.json')
    entrypoint = project_root / ('scripts/run_tanp_packed.py' if backend == 'packed' else 'run_experiment.py')
    command = [sys.executable, '-u', str(entrypoint), '--config', str(path), *remaining]
    return config, path, command, backend, reason


def write_once(path, value):
    if path.is_file():
        if json.loads(path.read_text(encoding='utf-8')) != value:
            raise ValueError(f'Конфигурация существующего запуска изменилась: {path}')
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    # Only supported run_experiment flags are forwarded; no arbitrary shell text.
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--skip-existing', action='store_true')
    parser.add_argument('--skip-plots', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    source = args.config if args.config.is_absolute() else ROOT / args.config
    raw = json.loads(source.read_text(encoding='utf-8'))
    hardware = detect_device()
    flags = [flag for enabled, flag in (
        (args.resume, '--resume'), (args.skip_existing, '--skip-existing'),
        (args.skip_plots, '--skip-plots'), (args.dry_run, '--dry-run')) if enabled]
    config, path, command, backend, reason = prepare_launch(raw, hardware, flags)
    print('Устройство:', hardware['gpu'] or 'CPU', flush=True)
    print(reason, flush=True)
    print('Запуск:', config['run_name'], flush=True)
    print('Каталог модели:', Path(config['output_dir']) / config['run_name'], flush=True)
    if hardware['device'] == 'cpu':
        print('CUDA недоступна: обычное обучение будет выполняться на CPU.', flush=True)
    if args.dry_run:
        # A diagnostic request must not initialize or overwrite a real run.
        print('Проверка без обучения. Планируемая конфигурация:', path, flush=True)
        print(json.dumps({'hardware': hardware, 'backend': backend, 'command': command},
                         ensure_ascii=False, indent=2), flush=True)
        return
    write_once(path, config)
    subprocess.run(command, cwd=ROOT, check=True)


if __name__ == '__main__':
    main()
