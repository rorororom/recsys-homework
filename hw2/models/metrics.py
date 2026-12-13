"""Binary relevance, macro means and explicit denominators."""
import numpy as np
import pandas as pd

from .ranking import row


def positives(matrix):
    result = []
    for u in range(matrix.shape[0]):
        ids, labels = row(matrix, u)
        result.append(set(ids[labels == 2]))
    return result


def evaluate(predictions, targets, k=10):
    """IDCG includes *all* eligible targets, even when retrieval missed them."""
    weights = 1 / np.log2(np.arange(k) + 2)
    ideal = weights.cumsum()
    res = {}
    for name, lists in predictions.items():
        assert len(lists) == len(targets)
        scores = []
        for recs, target in zip(lists, targets):
            if not target:
                continue
            top = recs[:k]
            assert len(set(top)) == len(top)
            hits = np.array([j in target for j in top], dtype=float)
            dcg = weights[:len(hits)] @ hits
            scores.append((dcg / ideal[min(len(target), k)-1], hits.sum() / len(target), len(top)))
        res[name] = np.mean(scores, axis=0)
    return pd.DataFrame.from_dict(res, orient='index',
                                  columns=[f'NDCG@{k}', f'Recall@{k}', 'Длина'])


def grouped_ndcg(lists, valid, k=10):
    """Evaluate the same observed pairs in each (user, source) group."""
    edge = valid.edge.to_numpy()
    y = valid.y.to_numpy()
    key = valid.user.to_numpy(dtype=np.int64) * lists.n + lists.src[edge]
    _, group, counts = np.unique(key, return_inverse=True, return_counts=True)
    pos = np.bincount(group, weights=y).astype(int)
    ideal = np.r_[0, np.cumsum(1 / np.log2(np.arange(k) + 2))]
    offsets = counts.cumsum() - counts
    masks = {'Есть лайк': pos > 0, 'Есть и 0, и 1': (pos > 0) & (pos < counts)}
    result = pd.DataFrame({'Групп': {name: int(mask.sum()) for name, mask in masks.items()}})
    for column in ['rel', 'attr']:
        score = lists.pairs[column].to_numpy()[edge]
        order = np.lexsort((lists.dst[edge], -score, group))
        rank = np.arange(len(order)) - offsets[group[order]]
        gains = y[order] * (rank < k) / np.log2(2 + rank)
        dcg = np.bincount(group[order], weights=gains)
        result[column] = [(dcg[m] / ideal[np.minimum(pos[m], k)]).mean()
                          for m in masks.values()]
    return result, len(counts), int((pos == 0).sum())
