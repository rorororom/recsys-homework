"""Hybrid item retrieval and out-of-fold relevance scores."""
import re

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer


def boosting(seed, iterations):
    return HistGradientBoostingClassifier(
        max_iter=iterations, learning_rate=0.1, max_leaf_nodes=15,
        min_samples_leaf=50, l2_regularization=2, early_stopping=False,
        random_state=seed,
    )


def stems(text):
    return [word[:5] for word in re.findall(r'[а-яёa-z]{4,}', text.lower())]


def tfidf(texts, **params):
    return TfidfVectorizer(dtype=np.float32, min_df=3, max_df=0.04,
                           sublinear_tf=True, **params).fit_transform(texts)


def item_features(history, titles, bodies):
    shows = np.bincount(history.indices, minlength=history.shape[1])
    likes = np.bincount(history.indices[history.data == 2], minlength=len(shows))
    prior = likes.sum() / shows.sum()
    return pd.DataFrame({
        'shows': shows, 'likes': likes, 'ctr': (likes + 40 * prior) / (shows + 40),
        'title_len': list(map(len, titles)), 'text_len': list(map(len, bodies)),
        'question': [int('?' in t) for t in titles],
    }, dtype=np.float32)


def top(matrix, k):
    # Stable ties follow the catalog order (exposures, then item id).
    return np.argsort(-matrix, axis=1, kind='stable')[:, :k]


def build_pairs(history, titles, bodies, items, graph_k, content_k, beta, block=256):
    liked = (history == 2).astype(np.float32)
    shown = history.astype(bool).astype(np.float32)
    degree = np.maximum(1, items.likes.to_numpy())
    user_degree = np.maximum(1, liked.sum(axis=1).A1)
    walk = liked.T.multiply(1 / user_degree).tocsr()
    # Retrieval and prediction see short, prefix-tokenized text.
    intro = tfidf([t + ' ' + b[:450] for t, b in zip(titles, bodies)], analyzer=stems)
    headline = tfidf(titles, analyzer=stems)
    # Independent labeling rule. Neither of these two scores enters the model.
    chars = tfidf(titles, analyzer='char_wb', ngram_range=(3, 4), max_features=80000)
    words = tfidf(bodies, token_pattern=r'(?u)\b\w{4,}\b', max_features=80000)
    by_item, views = liked.T.tocsr(), shown.T.tocsr()
    blocks = []
    for lo in range(0, len(titles), block):
        hi = min(len(titles), lo + block)
        idx = np.arange(lo, hi)
        graph = (walk[lo:hi] @ liked).toarray()
        graph /= degree[idx, None] * degree[None, :] ** beta
        cosine = (intro[lo:hi] @ intro.T).toarray()
        graph[np.arange(hi - lo), idx] = 0
        cosine[np.arange(hi - lo), idx] = 0
        # The union has at most graph_k + content_k distinct items per source.
        mask = np.zeros_like(graph, dtype=bool)
        for score, k in [(graph, graph_k), (cosine, content_k)]:
            col = top(score, k)
            row = np.arange(hi - lo)[:, None]
            mask[row, col] |= score[row, col] > 0
        r, j = np.nonzero(mask)
        i = idx[r]

        def dot(left, right):
            return (left[lo:hi] @ right.T).toarray()[r, j]

        common = dot(by_item, by_item)
        exposed = dot(by_item, views)
        y = (dot(chars, chars) >= 0.18) | (dot(words, words) >= 0.12)
        blocks.append(pd.DataFrame({
            'src': i.astype('int32'), 'dst': j.astype('int32'),
            'graph': graph[r, j], 'intro': cosine[r, j], 'title': dot(headline, headline),
            'common': common, 'like_cos': common / np.sqrt(degree[i] * degree[j]),
            'conditional': (common + 20 * items.ctr.to_numpy()[j]) / (exposed + 20),
            'exposed': exposed, 'related': y,
        }))
    return pd.concat(blocks, ignore_index=True)


REL_FEATURES = ['intro', 'title', 'like_cos', 'common', 'conditional', 'exposed', 'graph']


def relevance_oof(pairs, seed, folds=3, train_limit=200_000):
    """Both directions of a pair belong to one fold. Every prediction is held out."""
    i, j = pairs.src.to_numpy(), pairs.dst.to_numpy()
    keys = np.minimum(i, j).astype(np.int64) * (max(i.max(), j.max()) + 1) + np.maximum(i, j)
    unique, inv = np.unique(keys, return_inverse=True)
    rng = np.random.default_rng(seed)
    fold = rng.integers(folds, size=len(unique))[inv]
    x = pairs[REL_FEATURES].to_numpy(dtype=np.float32)
    y = pairs.related.to_numpy()
    scores = np.empty(len(y), dtype=np.float32)
    for k in range(folds):
        train = np.flatnonzero(fold != k)
        if len(train) > train_limit:
            train = rng.choice(train, train_limit, replace=False)
        model = boosting(seed + k, 60).fit(x[train], y[train])
        scores[fold == k] = model.predict_proba(x[fold == k])[:, 1]
    return scores
