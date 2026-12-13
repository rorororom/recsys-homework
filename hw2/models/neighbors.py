"""Item-based collaborative filtering, lexical SVD and relevance scores."""
import re

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize


def tfidf(texts, ngram_range=(1, 1)):
    vectorizer = TfidfVectorizer(
        ngram_range=ngram_range, dtype=np.float32,
        min_df=2, max_df=0.95, max_features=100_000,
    )
    return vectorizer.fit_transform(texts)


def item_features(history, titles, bodies):
    shows = np.bincount(history.indices, minlength=history.shape[1])
    likes = np.bincount(history.indices[history.data == 2], minlength=len(shows))
    prior = likes.sum() / shows.sum()
    return pd.DataFrame({
        'shows': shows, 'likes': likes, 'ctr': (likes + 20 * prior) / (shows + 20),
        'title_len': list(map(len, titles)), 'text_len': list(map(len, bodies)),
    }, dtype=np.float32)


def top(matrix, k):
    # Stable ties follow the catalog order (exposures, then item id).
    return np.argsort(-matrix, axis=1, kind='stable')[:, :k]


def build_pairs(history, titles, texts, items, cf_k, text_k, seed, block=256):
    liked = (history == 2).astype(np.float32)
    readers = liked.T.tocsr()
    audience = np.maximum(1, items.likes.to_numpy())

    short_texts = [title + ' ' + text[:450] for title, text in zip(titles, texts)]
    lexical = tfidf(short_texts, ngram_range=(1, 2))
    dimensions = min(128, *lexical.shape)
    svd = TruncatedSVD(n_components=dimensions, n_iter=5, random_state=seed)
    # Accelerate on macOS can flag finite matrix products; check the result explicitly.
    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
        projection = svd.fit_transform(lexical)
    vectors = normalize(np.asarray_chkfinite(projection))

    # The two auto-label scores are excluded from the model features.
    title_words = [set(re.findall(r'\w+', title.lower())) for title in titles]
    body_tfidf = tfidf(texts)

    blocks = []
    for start in range(0, len(titles), block):
        stop = min(start + block, len(titles))
        anchors = np.arange(start, stop)
        local_rows = np.arange(len(anchors))

        shared = (readers[start:stop] @ liked).toarray()
        cf = shared / np.sqrt(audience[anchors, None] * audience[None, :])
        cf *= shared / (shared + 10)
        cf[shared < 2] = 0

        with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
            text_score = np.asarray_chkfinite(vectors[start:stop] @ vectors.T)
        mask = np.zeros_like(cf, dtype=bool)
        for scores, limit in [(cf, cf_k), (text_score, text_k)]:
            scores[local_rows, anchors] = 0
            neighbors = top(scores, limit)
            mask[local_rows[:, None], neighbors] |= scores[local_rows[:, None], neighbors] > 0

        rows, candidates = np.nonzero(mask)
        sources = anchors[rows]
        title_overlap = np.fromiter(
            (len(title_words[i] & title_words[j]) / max(1, len(title_words[i] | title_words[j]))
             for i, j in zip(sources, candidates)),
            dtype=np.float32, count=len(sources),
        )
        body_score = (body_tfidf[start:stop] @ body_tfidf.T).toarray()[rows, candidates]
        lexical_score = (lexical[start:stop] @ lexical.T).toarray()[rows, candidates]

        blocks.append(pd.DataFrame({
            'src': sources.astype('int32'),
            'dst': candidates.astype('int32'),
            'cf': cf[rows, candidates],
            'shared_users': np.log1p(shared[rows, candidates]),
            'svd_cosine': text_score[rows, candidates],
            'tfidf_cosine': lexical_score,
            'related': (title_overlap >= 0.25) | (body_score >= 0.12),
        }))

    return pd.concat(blocks, ignore_index=True)


REL_FEATURES = ['cf', 'shared_users', 'svd_cosine', 'tfidf_cosine']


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
        model = CatBoostClassifier(
            iterations=100, depth=6, learning_rate=0.1, loss_function='Logloss',
            random_seed=seed + k, thread_count=4, verbose=False, allow_writing_files=False,
        )
        model.fit(x[train], y[train])
        scores[fold == k] = model.predict_proba(x[fold == k], thread_count=4)[:, 1]
    return scores
