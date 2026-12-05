#!/usr/bin/env python3
"""Build compact TaNP inputs from the MovieLens files published with MeLU.

This prepares ratings and side information only. It does not create MeLU's
large per-user tensor episodes or claim to recover TaNP's unpublished split.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from collections import defaultdict
from pathlib import Path


SOURCE = "https://github.com/hoyeoplee/MeLU/tree/master/movielens/ml-1m"
VOCABS = ("rate", "genre", "director", "actor", "gender", "age", "occupation", "zipcode")


def read_vocab(source: Path, name: str) -> dict[str, int]:
    filename = source / f"m_{name}.txt"
    values = filename.read_text(encoding="utf-8").splitlines()
    if not values or len(values) != len(set(values)):
        raise ValueError(f"Empty or duplicate {name} vocabulary: {filename}")
    return {value: index for index, value in enumerate(values)}


def read_rows(source: Path, name: str, width: int):
    with (source / name).open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            fields = line.rstrip("\r\n").split("::")
            if len(fields) != width:
                raise ValueError(f"{name}:{line_number}: expected {width} fields, got {len(fields)}")
            yield fields


def categories(raw: str, vocab: dict[str, int], *, strip_parentheses: bool = False) -> list[int]:
    values = []
    for entry in raw.split(", "):
        if strip_parentheses:
            entry = re.sub(r"\([^()]*\)", "", entry)
        # pandas.read_csv in MeLU converts N/A to NaN before str(row[field]).
        if entry == "N/A":
            entry = "nan"
        values.append(vocab[entry])
    return sorted(set(values))


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")


def prepare(source: Path, output: Path) -> dict[str, object]:
    source = source.resolve()
    output = output.resolve()
    vocab = {name: read_vocab(source, name) for name in VOCABS}

    users_raw = {}
    for uid, gender, age, occupation, zipcode in read_rows(source, "users.dat", 5):
        users_raw[int(uid)] = [
            vocab["gender"][gender], vocab["age"][age],
            vocab["occupation"][occupation], vocab["zipcode"][zipcode[:5]],
        ]

    movies_raw = {}
    for row in read_rows(source, "movies_extrainfos.dat", 11):
        movie_id, _, _, rate, _, genre, director, _, actors, _, _ = row
        movies_raw[int(movie_id)] = {
            "rate": vocab["rate"][rate],
            "genre": categories(genre, vocab["genre"]),
            "director": categories(director, vocab["director"], strip_parentheses=True),
            "actor": categories(actors, vocab["actor"]),
        }

    interactions = defaultdict(list)
    rated_movies = set()
    rating_count = 0
    for uid, movie_id, rating, _ in read_rows(source, "ratings.dat", 4):
        uid, movie_id = int(uid), int(movie_id)
        if uid not in users_raw or movie_id not in movies_raw:
            raise ValueError(f"Missing MeLU side information for user {uid} or movie {movie_id}")
        interactions[uid].append((movie_id, int(rating)))
        rated_movies.add(movie_id)
        rating_count += 1

    user_ids = sorted(interactions)
    item_ids = sorted(rated_movies)
    user_map = {raw: index for index, raw in enumerate(user_ids)}
    item_map = {raw: index for index, raw in enumerate(item_ids)}
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "interaction_dict_x.json", {
        str(user_map[uid]): [item_map[mid] for mid, _ in interactions[uid]] for uid in user_ids
    })
    write_json(output / "interaction_dict_y.json", {
        str(user_map[uid]): [rating for _, rating in interactions[uid]] for uid in user_ids
    })
    write_json(output / "user_list.json", list(range(len(user_ids))))
    write_json(output / "item_list.json", list(range(len(item_ids))))
    write_json(output / "content_features.json", {
        "vocab_sizes": {name: len(values) for name, values in vocab.items()},
        "users": [users_raw[uid] for uid in user_ids],
        "items": [movies_raw[mid] for mid in item_ids],
        "source_user_ids": user_ids,
        "source_item_ids": item_ids,
    })
    manifest = {
        "name": "MovieLens-1M with MeLU side information",
        "source": SOURCE,
        "users": len(user_ids), "rated_items": len(item_ids), "ratings": rating_count,
        "max_history": max(map(len, interactions.values())),
        "eligible_40_200": sum(40 <= len(values) <= 200 for values in interactions.values()),
        "features": ["movie: rate, genre, director, actor", "user: gender, age, occupation, zip"],
        "note": "User split and episode construction are performed separately by the TaNP loader.",
    }
    git_root = source.parent.parent
    commit = subprocess.run(
        ["git", "-C", str(git_root), "rev-parse", "HEAD"],
        capture_output=True, text=True, check=False,
    )
    if commit.returncode == 0:
        manifest["source_commit"] = commit.stdout.strip()
    write_json(output / "manifest.json", manifest)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True, help="MeLU movielens/ml-1m")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(prepare(args.source_dir, args.output_dir), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
