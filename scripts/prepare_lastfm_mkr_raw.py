#!/usr/bin/env python3
"""Build an independent LastFM protocol from MKR's raw listening file.

The published TaNP data.zip matches the paper's Table 2, but its labelled
interactions cannot simultaneously satisfy the stated 40-positive-history
filter and query-only negative sampling. This script deliberately creates a
separate, documented dataset; it does not claim to recover the authors' split.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import random
import shutil
import urllib.request
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE_URL = "https://raw.githubusercontent.com/hwwang55/MKR/master/data/music/user_artists.dat"
MAPPING_URL = "https://raw.githubusercontent.com/hwwang55/MKR/master/data/music/item_index2entity_id.txt"
DEFAULT_SOURCE = ROOT / "data/raw/lastfm_mkr/user_artists.dat"
DEFAULT_MAPPING = ROOT / "data/raw/lastfm_mkr/item_index2entity_id.txt"
DEFAULT_OUTPUT = ROOT / "data/processed/lastfm_mkr_raw_query_negatives"


def ensure_download(path: Path, url: str) -> None:
    if path.is_file():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Скачиваю {url}", flush=True)
    temporary = path.with_name(path.name + ".tmp")
    try:
        urllib.request.urlretrieve(url, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_positives(path: Path) -> dict[int, set[int]]:
    users: dict[int, set[int]] = defaultdict(set)
    with path.open(encoding="utf-8") as stream:
        header = next(stream).strip().split("\t")
        if header[:2] != ["userID", "artistID"]:
            raise ValueError(f"Неожиданный формат MKR LastFM: {header}")
        for line in stream:
            user_id, artist_id, _weight = line.strip().split("\t")
            users[int(user_id)].add(int(artist_id))
    return dict(users)


def load_mkr_item_ids(path: Path) -> set[int]:
    with path.open(encoding="utf-8") as stream:
        return {int(line.split("\t", 1)[0]) for line in stream if line.strip()}


def audit(users: dict[int, set[int]], mapped_items: set[int]) -> dict:
    raw_lengths = [len(items) for items in users.values()]
    mapped = {user: items & mapped_items for user, items in users.items()}
    mapped = {user: items for user, items in mapped.items() if items}
    mapped_lengths = [len(items) for items in mapped.values()]
    return {
        "raw_users": len(users),
        "raw_items": len(set().union(*users.values())),
        "raw_positive_interactions": sum(raw_lengths),
        "raw_users_40_to_200": sum(40 <= n <= 200 for n in raw_lengths),
        "mkr_mapped_users": len(mapped),
        "mkr_mapped_items": len(mapped_items),
        "mkr_mapped_positive_interactions": sum(mapped_lengths),
        "mkr_mapped_users_40_to_200": sum(40 <= n <= 200 for n in mapped_lengths),
        "mkr_mapped_max_positive_history": max(mapped_lengths),
    }


def episode_dir_name(seed: int, support_size: int, min_query_size: int, max_history: int) -> str:
    # Must match Preprocess.episode_dir for episode_format=ids.
    return f"log_ids_seed{seed}_tr0.7_va0.1_s{support_size}_q{min_query_size}_max{max_history}"


def save_episode(folder: Path, index: int, user_id: int, support: list[int],
                 query: list[tuple[int, float]]) -> None:
    import torch

    parts = {
        "supp_x": torch.tensor([[item, user_id] for item in support], dtype=torch.long),
        "supp_y": torch.ones(len(support), dtype=torch.float32),
        "query_x": torch.tensor([[item, user_id] for item, _ in query], dtype=torch.long),
        "query_y": torch.tensor([label for _, label in query], dtype=torch.float32),
    }
    for name, value in parts.items():
        with (folder / f"{name}_{index}.pkl").open("wb") as stream:
            pickle.dump(value, stream, protocol=pickle.HIGHEST_PROTOCOL)


def build(users: dict[int, set[int]], output: Path, source_hash: str,
          mapping_hash: str, seed: int, support_size: int,
          min_query_size: int, min_history: int, max_history: int) -> dict:
    eligible = sorted(user for user, items in users.items()
                      if min_history <= len(items) <= max_history)
    rng = random.Random(seed)
    rng.shuffle(eligible)
    train_count = int(len(eligible) * 0.7)
    valid_count = int(len(eligible) * 0.1)
    splits = {
        "training": eligible[:train_count],
        "validation": eligible[train_count:train_count + valid_count],
        "testing": eligible[train_count + valid_count:],
    }
    train_items = sorted(set().union(*(users[user] for user in splits["training"])))
    item_to_id = {item: index for index, item in enumerate(train_items)}
    user_to_id = {user: index for index, user in enumerate(sorted(eligible))}
    item_universe = set(range(len(train_items)))
    name = episode_dir_name(seed, support_size, min_query_size, max_history)
    expected = {
        "source_sha256": source_hash,
        "mkr_mapping_sha256": mapping_hash,
        "seed": seed,
        "support_size": support_size,
        "min_query_positives": min_query_size,
        "min_raw_positive_history": min_history,
        "max_raw_positive_history": max_history,
        "episode_dir": name,
    }
    manifest_path = output / "manifest.json"
    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        if any(existing.get(key) != value for key, value in expected.items()):
            raise ValueError(f"Существующий датасет имеет другой протокол: {output}")
        for split, details in existing["splits"].items():
            folder = output / split / name
            if not (folder / ".complete").is_file() or any(
                len(list(folder.glob(f"{part}_*.pkl"))) != details["episodes"]
                for part in ("supp_x", "supp_y", "query_x", "query_y")
            ):
                raise ValueError(f"Неполный кэш эпизодов: {folder}")
        print(f"Использую готовый датасет: {output}", flush=True)
        return existing
    if output.exists():
        raise FileExistsError(f"Неполный каталог данных: {output}")

    temporary = output.with_name(output.name + ".tmp")
    if temporary.exists():
        shutil.rmtree(temporary)
    temporary.mkdir(parents=True)
    try:
        positive_x = {}
        positive_y = {}
        for user in sorted(eligible):
            mapped = sorted(item_to_id[item] for item in users[user] if item in item_to_id)
            positive_x[str(user_to_id[user])] = mapped
            positive_y[str(user_to_id[user])] = [1] * len(mapped)
        payloads = {
            "interaction_dict_x.json": positive_x,
            "interaction_dict_y.json": positive_y,
            "user_list.json": list(range(len(eligible))),
            "item_list.json": list(range(len(train_items))),
            "source_user_id_map.json": {str(key): value for key, value in user_to_id.items()},
            "source_item_id_map.json": {str(key): value for key, value in item_to_id.items()},
        }
        for filename, content in payloads.items():
            (temporary / filename).write_text(json.dumps(content), encoding="utf-8")

        split_summary = {}
        for split, source_users in splits.items():
            folder = temporary / split / name
            folder.mkdir(parents=True)
            episode_count = 0
            positive_queries = 0
            dropped = 0
            for source_user in source_users:
                user_id = user_to_id[source_user]
                # Only trained item embeddings are candidates in all splits.
                positives = positive_x[str(user_id)]
                if len(positives) < support_size + min_query_size:
                    dropped += 1
                    continue
                support = rng.sample(positives, support_size)
                support_set = set(support)
                query_positives = [item for item in positives if item not in support_set]
                negative_candidates = sorted(item_universe.difference(positives))
                negatives = rng.sample(negative_candidates, len(query_positives))
                query = [(item, 1.0) for item in query_positives]
                query.extend((item, 0.0) for item in negatives)
                rng.shuffle(query)
                save_episode(folder, episode_count, user_id, support, query)
                episode_count += 1
                positive_queries += len(query_positives)
            (folder / ".complete").write_text("complete\n", encoding="utf-8")
            split_summary[split] = {
                "users_before_train_item_filter": len(source_users),
                "episodes": episode_count,
                "dropped_below_support_plus_query": dropped,
                "support_positives": support_size * episode_count,
                "support_negatives": 0,
                "query_positives": positive_queries,
                "query_negatives": positive_queries,
            }

        manifest = {
            **expected,
            "source": SOURCE_URL,
            "mkr_item_mapping_source": MAPPING_URL,
            "protocol": (
                "Filter raw positive histories to 40-200; split users 7:1:2 with seed; "
                "retain only items seen in training; require 20 support positives and "
                "at least 10 query positives; sample one unconsumed training item "
                "per query positive; keep negatives out of support."
            ),
            "training_items": len(train_items),
            "eligible_users": len(eligible),
            "splits": split_summary,
            "paper_table_2_comparable": False,
        }
        manifest_path = temporary / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        output.parent.mkdir(parents=True, exist_ok=True)
        os.replace(temporary, output)
        return manifest
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--mapping", type=Path, default=DEFAULT_MAPPING)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int, default=2020)
    parser.add_argument("--support-size", type=int, default=20)
    parser.add_argument("--min-query-size", type=int, default=10)
    parser.add_argument("--min-history", type=int, default=40)
    parser.add_argument("--max-history", type=int, default=200)
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    if not (0 < args.support_size and 0 < args.min_query_size
            and args.support_size + args.min_query_size <= args.min_history <= args.max_history):
        raise ValueError("Некорректные размеры support/query или границы истории.")
    ensure_download(args.source, SOURCE_URL)
    ensure_download(args.mapping, MAPPING_URL)
    users = load_positives(args.source)
    mapped_items = load_mkr_item_ids(args.mapping)
    source_hash = sha256(args.source)
    mapping_hash = sha256(args.mapping)
    stats = audit(users, mapped_items)
    print("Аудит MKR:", json.dumps(stats, ensure_ascii=False, indent=2), flush=True)
    if args.audit_only:
        return
    manifest = build(users, args.output, source_hash, mapping_hash,
                     args.seed, args.support_size, args.min_query_size,
                     args.min_history, args.max_history)
    print("Подготовлено:", json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
