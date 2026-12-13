"""Read Zen in a stream. The original test dictionaries stay on disk."""
import csv
import gzip
from collections import Counter
from hashlib import blake2b
from pathlib import Path

import numpy as np
import orjson
from scipy import sparse


def rows(path):
    csv.field_size_limit(2**30)
    with gzip.open(path, 'rt', encoding='utf-8', newline='') as stream:
        yield from csv.DictReader(stream)


def ratings(raw):
    # Numeric string keys and integer values, stored with single quotes.
    return orjson.loads(raw.replace("'", '"'))


def user_seed(uid, seed):
    digest = blake2b(f'{seed}/{uid}'.encode(), digest_size=8).digest()
    return int.from_bytes(digest, 'little')


def load_train(root, seed, sample_mod, cache=Path('cache')):
    """Return three sparse matrices. Stored values 1/2 encode explicit 0/1."""
    cache.mkdir(exist_ok=True, parents=True)
    split = [([], [], [0]) for _ in range(3)]
    index, counts, lengths = {}, Counter(), []
    test_file = cache / f'test_{seed}_{sample_mod}.txt'
    with test_file.open('w') as held_out:
        for row in rows(root / 'user_ratings.gz'):
            train = ratings(row['trainRatings'])
            lengths.append(len(train))
            counts.update(train.values())
            ids = [index.setdefault(i, len(index)) for i in train]
            key = user_seed(row['userId'], seed)
            if key % sample_mod:
                continue
            held_out.write(row['testRatings'] + '\n')
            ids = np.asarray(ids, dtype=np.int32)
            order = np.random.default_rng(key).permutation(len(ids))
            values = np.fromiter(train.values(), dtype=np.uint8)
            for part, idx in zip(split, np.split(order, [len(ids)*6//10, len(ids)*8//10])):
                part[0].append(ids[idx])
                part[1].append(values[idx] + 1)
                part[2].append(part[2][-1] + len(idx))
    if set(counts) != {0, 1}:
        raise ValueError(f'Unexpected labels: {counts}')
    matrices = []
    for cols, data, indptr in split:
        mat = sparse.csr_matrix((np.concatenate(data), np.concatenate(cols), indptr),
                                shape=(len(data), len(index)))
        mat.sort_indices()
        matrices.append(mat)
    return matrices, np.array(list(index)), np.array(lengths), counts, test_file


def catalog(root, item_ids, history, size):
    """Select the most exposed history items with a nonempty metadata row."""
    exposure = np.bincount(history.indices, minlength=history.shape[1])
    order = np.lexsort((item_ids, -exposure))
    # Keep a small reserve in case some metadata is absent.
    wanted = set(item_ids[order[:2 * size]])
    meta = {}
    for row in rows(root / 'item_meta.gz'):
        if row['itemId'] in wanted and (row['title'] or row['content']):
            meta[row['itemId']] = (row['title'], row['content'][:3000])
    cols = [i for i in order if exposure[i] and item_ids[i] in meta][:size]
    titles, bodies = zip(*(meta[i] for i in item_ids[cols]))
    return np.array(cols), titles, bodies


def test_targets(test_file, ids, known, sample_train_ids):
    """Only call after prediction. Count exclusions before computing metrics."""
    sample_items = set(sample_train_ids)
    lookup = {item: i for i, item in enumerate(ids)}
    targets, total, outside, repeated, events = [], 0, 0, 0, 0
    with test_file.open() as stream:
        for u, line in enumerate(stream):
            observed = ratings(line)
            sample_items.update(observed)
            events += len(observed)
            positives = {k for k, v in observed.items() if v == 1}
            total += len(positives)
            eligible = {lookup[k] for k in positives if k in lookup}
            outside += len(positives) - len(eligible)
            seen = known.indices[known.indptr[u]:known.indptr[u+1]]
            fresh = eligible.difference(seen)
            repeated += len(eligible) - len(fresh)
            targets.append(fresh)
    assert len(targets) == known.shape[0]
    assert sum(map(len, targets)) == total - outside - repeated
    return targets, events, total, outside, repeated, len(sample_items)


def test_census(root, train_ids):
    """Final reporting only. Count all interactions without changing the catalog."""
    items = set(train_ids)
    n_test = n_pos = 0
    for row in rows(root / 'user_ratings.gz'):
        observed = ratings(row['testRatings'])
        items.update(observed)
        n_test += len(observed)
        n_pos += sum(y == 1 for y in observed.values())
    return n_test, n_pos, len(items)
