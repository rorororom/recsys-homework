"""Pairwise features, explicit feedback and pooling over a user's liked items."""
import numpy as np
import pandas as pd
from catboost import CatBoostRanker

from .neighbors import REL_FEATURES


def row(matrix, user):
    sl = slice(matrix.indptr[user], matrix.indptr[user + 1])
    return matrix.indices[sl], matrix.data[sl]


class Lists:
    """Map a set of anchors to row numbers in a sorted edge table."""
    def __init__(self, pairs, size):
        self.pairs = pairs.sort_values(['src', 'dst']).reset_index(drop=True)
        self.n = size
        self.src = self.pairs.src.to_numpy()
        self.dst = self.pairs.dst.to_numpy()
        ends = np.bincount(self.src, minlength=size).cumsum()
        self.by_source = np.split(np.arange(len(pairs), dtype=np.int32), ends[:-1])

    def ranked(self, score='attr'):
        """Return full i2i lists in rank order, including empty sources."""
        ordered = self.pairs.sort_values(['src', score, 'dst'], ascending=[True, False, True])
        ends = np.bincount(self.src, minlength=self.n).cumsum()
        return np.split(ordered.dst.to_numpy(), ends[:-1])

    def edges(self, likes):
        if len(likes) == 0:
            return np.empty(0, dtype=np.int32)
        return np.concatenate([self.by_source[i] for i in likes])


def observations(lists, history, labels, users):
    """Match only observed 0/1 ratings. A missing impression has no label."""
    examples = []
    feedback = np.zeros(lists.n, dtype=np.uint8)
    for u in users:
        h, v = row(history, u)
        edges = lists.edges(h[v == 2])
        ids, values = row(labels, u)
        feedback[ids] = values
        y = feedback[lists.dst[edges]]
        feedback[ids] = 0
        keep = y > 0
        if keep.any():
            examples.append(np.column_stack((np.full(keep.sum(), u, dtype=np.int32),
                                             edges[keep], y[keep] - 1)))
    return pd.DataFrame(np.vstack(examples), columns=['user', 'edge', 'y'])


def pair_ranker(seed):
    return CatBoostRanker(
        iterations=120, depth=6, learning_rate=0.1, loss_function='PairLogit',
        random_seed=seed, thread_count=4, verbose=False, allow_writing_files=False,
    )


def fit_attraction(lists, items, train, seed):
    pairs = lists.pairs
    x = np.column_stack([pairs[REL_FEATURES + ['rel']].to_numpy(),
                         items.to_numpy()[lists.dst],
                         items[['shows', 'likes', 'ctr']].to_numpy()[lists.src]])
    edges = train.edge.to_numpy()
    groups = train.user.to_numpy(dtype=np.int64) * lists.n + lists.src[edges]
    order = np.argsort(groups, kind='stable')

    model = pair_ranker(seed)
    model.fit(x[edges[order]], train.y.to_numpy()[order], group_id=groups[order])
    pairs['attr'] = model.predict(x, thread_count=4).astype(np.float32)
    return model


def pool(lists, items, known, users, labels=None):
    """One row per unseen (user, candidate), optionally restricted to labeled rows."""
    rel = lists.pairs.rel.to_numpy()
    cf = lists.pairs.cf.to_numpy()
    attr = lists.pairs.attr.to_numpy() if 'attr' in lists.pairs else None
    item_x = items[['shows', 'ctr', 'title_len', 'text_len']].to_numpy()
    available = np.full(lists.n, labels is None, dtype=np.uint8)
    chunks = []
    for u in users:
        seen, values = row(known, u)
        likes = seen[values == 2]
        edges = lists.edges(likes)
        if labels is None:
            available[seen] = 0
        else:
            ids, feedback = row(labels, u)
            available[ids] = feedback
        edges = edges[available[lists.dst[edges]] > 0]
        dst, inv, counts = np.unique(lists.dst[edges], return_inverse=True, return_counts=True)
        y = available[dst] - 1
        if labels is None:
            available[seen] = 1
        else:
            available[ids] = 0
        if not len(dst):
            continue

        def maximum(scores):
            out = np.full(len(dst), -np.inf, dtype=np.float32)
            np.maximum.at(out, inv, scores[edges])
            return out

        def total(scores):
            return np.bincount(inv, weights=scores[edges], minlength=len(dst))

        columns = [np.full(len(dst), u), dst, y, total(cf), maximum(rel), total(rel)]
        if attr is not None:
            columns.extend([maximum(attr), total(attr) / counts, counts,
                            np.full(len(dst), len(likes) / len(seen)), item_x[dst]])
        chunks.append(np.column_stack(columns).astype(np.float32))
    return np.concatenate(chunks) if chunks else None


# Candidate identifiers and labels are excluded from both models.
POOL_COLS = ['user', 'dst', 'y', 'cf_sum', 'rel_max', 'rel_sum', 'attr_max',
             'attr_mean', 'votes', 'user_ctr', 'shows', 'ctr', 'title_len', 'text_len']


def fit_ranker(lists, items, history, labels, users, seed):
    pooled = pd.DataFrame(pool(lists, items, history, users, labels), columns=POOL_COLS)
    model = pair_ranker(seed)
    model.fit(pooled.iloc[:, 3:].to_numpy(), pooled.y, group_id=pooled.user.to_numpy(dtype=np.int64))
    return model, pooled.y.value_counts().sort_index()


def recommend(lists, items, known, k, ranker=None, batch=128):
    """No fallback. Users without neighbors get an empty list and zero credit."""
    n = known.shape[0]
    names = ['cf', 'rel'] if ranker is None else ['cf', 'rel', 'attr', 'ranker']
    predictions = {name: [[] for _ in range(n)] for name in names}
    for lo in range(0, n, batch):
        pooled = pool(lists, items, known, range(lo, min(n, lo + batch)))
        if pooled is None:
            continue
        scores = {'cf': pooled[:, 3], 'rel': pooled[:, 4]}
        if ranker is not None:
            scores['attr'] = pooled[:, 6]
            scores['ranker'] = ranker.predict(pooled[:, 3:], thread_count=4)
        cuts = np.flatnonzero(np.diff(pooled[:, 0])) + 1
        for indices in np.split(np.arange(len(pooled)), cuts):
            u = int(pooled[indices[0], 0])
            dst = pooled[indices, 1].astype(np.int32)
            for name, score in scores.items():
                order = np.argsort(-score[indices], kind='stable')[:k]
                predictions[name][u] = dst[order].tolist()
    return predictions


def popularity(items, known, k):
    order = np.argsort(-items.likes.to_numpy(), kind='stable')
    result = []
    for u in range(known.shape[0]):
        seen = set(row(known, u)[0])
        recs = []
        for j in order:
            if j not in seen:
                recs.append(int(j))
                if len(recs) == k:
                    break
        result.append(recs)
    return result


def complete_top_k(predictions, popular, k):
    """Fill short lists only after ranking. Popular already excludes seen ids."""
    result = {}
    for name, lists in predictions.items():
        result[name] = [list(dict.fromkeys(recs[:k] + fallback))[:k]
                        for recs, fallback in zip(lists, popular, strict=True)]
    return result
