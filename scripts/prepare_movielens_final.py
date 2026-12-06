#!/usr/bin/env python3
"""Canonical ML-1M ratings + pinned MeLU content; frozen TaNP episodes."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import pickle
import random
import re
import sys
import zipfile

# Supports both a direct CLI call and importing this module in checks.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare_movielens_melu import VOCABS, categories, read_rows, read_vocab, write_json

ML_SHA256 = 'a6898adb50b9ca05aa231689da44c217cb524e7ebd39d264c56e2832f2c54e20'
MELU_COMMIT = 'f70c8ff91471193cd598bc241c6b0f22665f6375'
DATA_FILES = ('interaction_dict_x.json', 'interaction_dict_y.json', 'user_list.json',
              'item_list.json', 'content_features.json', 'manifest.json')


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def prepare(source, archive, output):
    source, archive, output = map(Path, (source, archive, output))
    if output.exists():
        raise FileExistsError(f'Use the saved dataset archive or a new directory: {output}')
    if sha256(archive) != ML_SHA256:
        raise ValueError('Official MovieLens archive SHA256 differs from the frozen source')
    vocab = {name: read_vocab(source, name) for name in VOCABS}
    metadata = {}
    for row in read_rows(source, 'movies_extrainfos.dat', 11):
        mid, _, _, rate, _, genre, director, _, actors, _, _ = row
        metadata[int(mid)] = {
            'rate': vocab['rate'][rate], 'genre': categories(genre, vocab['genre']),
            'director': categories(director, vocab['director'], strip_parentheses=True),
            'actor': categories(actors, vocab['actor']),
        }
    with zipfile.ZipFile(archive) as z:
        users = {}
        for line in z.read('ml-1m/users.dat').decode('latin-1').splitlines():
            uid, gender, age, occupation, zipcode = line.split('::')
            users[int(uid)] = [vocab['gender'][gender], vocab['age'][age],
                               vocab['occupation'][occupation], vocab['zipcode'][zipcode[:5]]]
        years = {}
        for line in z.read('ml-1m/movies.dat').decode('latin-1').splitlines():
            mid, title, _ = line.split('::')
            match = re.search(r'\((\d{4})\)$', title)
            if not match:
                raise ValueError(f'Missing release year: {title}')
            years[int(mid)] = match.group(1)
        interactions = defaultdict(list)
        observed = set()
        for line in z.read('ml-1m/ratings.dat').decode('ascii').splitlines():
            uid, mid, rating, _ = map(int, line.split('::'))
            if (uid, mid) in observed or not 1 <= rating <= 5:
                raise ValueError(f'Invalid or duplicate canonical rating: {uid}, {mid}')
            observed.add((uid, mid))
            interactions[uid].append((mid, rating))
    uids = sorted(interactions)
    mids = sorted({mid for history in interactions.values() for mid, _ in history})
    if (len(uids), len(mids), len(observed)) != (6040, 3706, 1000209):
        raise ValueError('Unexpected MovieLens-1M source counts')
    year_vocab = {value: index for index, value in enumerate(sorted(set(years.values())))}
    sizes = {name: len(values) for name, values in vocab.items()}
    # Reserve a real missing category, without copying another movie's features.
    unknown = {name: sizes[name] for name in ('rate', 'genre', 'director', 'actor')}
    for name in unknown:
        sizes[name] += 1
    sizes['year'] = len(year_vocab)
    missing = sorted(set(mids) - metadata.keys())
    if missing != [860, 1795]:
        raise ValueError(f'Unexpected MeLU metadata coverage: {missing}')
    items = []
    for mid in mids:
        fields = metadata.get(mid, {'rate': unknown['rate'], **{
            name: [unknown[name]] for name in ('genre', 'director', 'actor')}})
        items.append({**fields, 'year': year_vocab[years[mid]]})
    umap = {uid: i for i, uid in enumerate(uids)}
    imap = {mid: i for i, mid in enumerate(mids)}
    output.mkdir(parents=True)
    write_json(output / 'interaction_dict_x.json', {
        str(umap[uid]): [imap[mid] for mid, _ in interactions[uid]] for uid in uids})
    write_json(output / 'interaction_dict_y.json', {
        str(umap[uid]): [r for _, r in interactions[uid]] for uid in uids})
    write_json(output / 'user_list.json', list(range(len(uids))))
    write_json(output / 'item_list.json', list(range(len(mids))))
    write_json(output / 'content_features.json', {
        'vocab_sizes': sizes, 'users': [users[uid] for uid in uids], 'items': items,
        'source_user_ids': uids, 'source_item_ids': mids,
        'item_fields': ['rate', 'genre', 'director', 'actor', 'year'],
        'year_vocabulary': year_vocab, 'missing_metadata_item_ids': missing})
    source_files = ['movies_extrainfos.dat'] + [f'm_{name}.txt' for name in VOCABS]
    manifest = {
        'protocol': 'movielens_final_v1', 'users': len(uids), 'rated_items': len(mids),
        'ratings': len(observed), 'rating_scale': [1, 5], 'negative_sampling': False,
        'eligible_40_200_before_test_item_filter': sum(40 <= len(v) <= 200 for v in interactions.values()),
        'ratings_source': 'https://files.grouplens.org/datasets/movielens/ml-1m.zip',
        'ratings_sha256': sha256(archive), 'melu_commit': MELU_COMMIT,
        'melu_input_sha256': {name: sha256(source / name) for name in source_files},
        'missing_metadata_item_ids': missing,
        'missing_metadata_policy': 'Explicit unknown category in four MeLU movie fields; official year is available.',
        'content': '4 user fields, 4 MeLU movie fields, official release year',
        'note': 'Canonical ratings preserved, including IDs 860 and 1795. Author TaNP split is unavailable.',
    }
    write_json(output / 'manifest.json', manifest)
    return manifest


def audit_episodes(data, episode_dir, support_size=20):
    import torch
    data = Path(data)
    content = json.loads((data / 'content_features.json').read_text())
    source_uids, source_mids = content['source_user_ids'], content['source_item_ids']
    splits, sets, rows = {}, {}, []
    for split in ('training', 'validation', 'testing'):
        folder = data / split / episode_dir
        if not (folder / '.complete').is_file():
            raise RuntimeError(f'Incomplete episode cache: {folder}')
        count = len(list(folder.glob('supp_x_*.pkl')))
        if count == 0:
            raise ValueError(f'Empty split: {split}')
        users, items, sizes = set(), set(), []
        fingerprint = hashlib.sha256()
        for i in range(count):
            parts = []
            for name in ('supp_x', 'supp_y', 'query_x', 'query_y'):
                with (folder / f'{name}_{i}.pkl').open('rb') as stream:
                    parts.append(pickle.load(stream))
            sx, sy, qx, qy = parts
            assert len(sx) == len(sy) == support_size
            assert len(qx) == len(qy) and len(qx) >= 20
            x, y = torch.cat((sx, qx)), torch.cat((sy, qy))
            assert 40 <= len(x) <= 200 and torch.isfinite(y).all()
            assert ((y >= 1) & (y <= 5) & (y == y.round())).all()
            uid = int(x[0, 1])
            assert (x[:, 1] == uid).all() and uid not in users
            mids = x[:, 0].tolist()
            assert len(set(mids)) == len(mids), 'Duplicate movie or support/query leakage'
            users.add(uid); items.update(mids); sizes.append(len(qx))
            record = {'split': split, 'episode': i, 'user_id': source_uids[uid],
                      'support': [[source_mids[int(mid)], int(r)] for (mid, _), r in zip(sx.tolist(), sy.tolist())],
                      'query': [[source_mids[int(mid)], int(r)] for (mid, _), r in zip(qx.tolist(), qy.tolist())]}
            encoded = json.dumps(record, sort_keys=True, separators=(',', ':'))
            fingerprint.update(encoded.encode('utf-8')); rows.append(encoded)
        sets[split] = (users, items)
        splits[split] = {'episodes': count, 'users': len(users),
                         'query_min': min(sizes), 'query_max': max(sizes),
                         'semantic_sha256': fingerprint.hexdigest()}
    for a, b in (('training', 'validation'), ('training', 'testing'), ('validation', 'testing')):
        assert sets[a][0].isdisjoint(sets[b][0]), f'User leakage: {a}/{b}'
    # The original loader removes test items absent from all pre-filter train histories.
    # Report any items absent from actual training tasks; do not hide this distinction.
    for split in ('validation', 'testing'):
        splits[split]['items_absent_from_training_episodes'] = len(sets[split][1] - sets['training'][1])
    (data / 'episodes.jsonl').write_text('\n'.join(rows) + '\n', encoding='utf-8')
    audit = {'episode_dir': episode_dir, 'splits': splits, 'support_size': support_size,
             'split_order': 'Shuffle all users 7:1:2, filter histories per split as in published loader',
             'test_item_filter': 'Published loader: items observed in pre-filter training users',
             'metrics': 'Paper-compatible rating-multiset P/AP, graded NDCG; conventional binary P/AP reported separately'}
    write_json(data / 'episode_audit.json', audit)
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-dir', type=Path, required=True)
    parser.add_argument('--ratings-zip', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--config', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(prepare(args.source_dir, args.ratings_zip, args.output_dir), indent=2), flush=True)
    import numpy as np
    import torch
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'third_party/TaNP'))
    from utils.loader import Preprocess
    parameters = json.loads(args.config.read_text())['parameters']
    seed = parameters['seed']
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    preprocess = Preprocess({**parameters, 'data_dir': str(args.output_dir)})
    print(json.dumps(audit_episodes(args.output_dir, preprocess.episode_dir), indent=2), flush=True)


if __name__ == '__main__':
    main()
