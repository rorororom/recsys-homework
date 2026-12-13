"""Small deterministic checks independent of the Zen archive."""
import csv
import gzip
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from models import data
from models.metrics import evaluate, grouped_ndcg
from models.neighbors import build_pairs, item_features
from models.ranking import Lists, complete_top_k, observations, pool, recommend


class PipelineTest(unittest.TestCase):
    def test_test_ratings_do_not_affect_train(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            parts = []
            for holdout in ["{'9': 1}", "{'1000': 0}"]:
                with gzip.open(root / 'user_ratings.gz', 'wt') as stream:
                    writer = csv.writer(stream)
                    writer.writerow(['userId', 'trainRatings', 'testRatings'])
                    writer.writerow(['7', {str(i): i % 2 for i in range(10)}, holdout])
                matrices, ids, _, _, test_file = data.load_train(root, 42, 1, root)
                self.assertEqual(test_file.read_text().strip(), holdout)
                self.assertEqual([x.nnz for x in matrices], [6, 2, 2])
                self.assertEqual(sum(matrices).nnz, 10)
                self.assertEqual(len(ids), 10)
                parts.append([x.toarray() for x in matrices])
            np.testing.assert_array_equal(*parts)

    def test_audience_neighbors_use_shared_likes(self):
        history = csr_matrix([
            [2, 2, 1, 0],
            [2, 2, 0, 0],
            [2, 0, 2, 0],
            [0, 0, 0, 2],
        ])
        titles = ['Белая кошка', 'Белая кошка', 'Чёрная птица', 'Чёрная птица']
        texts = ['Кошка спит', 'Кошка играет', 'Птица спит', 'Птица играет']
        items = item_features(history, titles, texts)

        pairs = build_pairs(history, titles, texts, items, cf_k=2, text_k=1, seed=42, block=2)
        neighbor = pairs.set_index(['src', 'dst']).loc[(0, 1)]
        self.assertAlmostEqual(neighbor.cf, 2 / np.sqrt(3 * 2) * 2 / 12)
        self.assertTrue(neighbor.related)
        self.assertTrue((pairs.src != pairs.dst).all())
        self.assertFalse(pairs.duplicated(['src', 'dst']).any())

    def test_missed_targets_and_empty_lists(self):
        scores = evaluate({'model': [[2], [], [4]]}, [{2, 3}, {1}, set()], k=10)
        self.assertAlmostEqual(scores.loc['model', 'Recall@10'], .25)
        self.assertAlmostEqual(scores.loc['model', 'NDCG@10'], .5 / (1 + 1 / np.log2(3)))

    def test_pair_labels_and_group_order(self):
        lists = Lists(pd.DataFrame({'src': [0, 0, 0], 'dst': [1, 2, 3],
                                    'rel': [.9, .3, .1], 'attr': [.3, .9, .1]}), 4)
        history = csr_matrix([[2, 0, 0, 0]])
        labels = csr_matrix([[0, 1, 2, 0]])
        self.assertEqual(lists.ranked('rel')[0].tolist(), [1, 2, 3])
        self.assertEqual(lists.ranked('attr')[0].tolist(), [2, 1, 3])
        self.assertEqual(len(lists.ranked()[1]), 0)
        obs = observations(lists, history, labels, [0])
        self.assertEqual(obs.y.tolist(), [0, 1])
        scores, total, excluded = grouped_ndcg(lists, obs)
        self.assertEqual((total, excluded), (1, 0))
        self.assertAlmostEqual(scores.iloc[0].rel, 1 / np.log2(3))
        self.assertEqual(scores.iloc[0].attr, 1.)

    def test_unseen_and_fallback(self):
        lists = Lists(pd.DataFrame({'src': [0, 0, 1], 'dst': [2, 3, 3],
                                    'rel': [.9, .5, .6], 'cf': [.8, .2, .4]}), 5)
        history = csr_matrix([[2, 2, 1, 0, 0], [1, 0, 0, 0, 0]])
        items = pd.DataFrame(np.zeros((5, 4)), columns=['shows', 'ctr', 'title_len', 'text_len'])
        result = recommend(lists, items, history, 2)
        self.assertEqual(result['rel'], [[3], []])
        filled = complete_top_k(result, [[3, 4], [2, 1]], 2)
        self.assertEqual(filled['rel'], [[3, 4], [2, 1]])

    def test_negative_attraction_scores_survive_pooling(self):
        lists = Lists(pd.DataFrame({
            'src': [0, 1], 'dst': [2, 2], 'cf': [0.1, 0.3],
            'rel': [0.5, 0.8], 'attr': [-1.0, -0.25],
        }), 3)
        history = csr_matrix([[2, 2, 0]])
        items = pd.DataFrame(np.zeros((3, 4)), columns=['shows', 'ctr', 'title_len', 'text_len'])

        candidates = pool(lists, items, history, [0])
        self.assertEqual(candidates[0, 6], -0.25)
        self.assertEqual(candidates[0, 7], -0.625)

    def test_catalog_and_repeat_exclusions(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'heldout.txt'
            path.write_text("{'a': 1, 'b': 1, 'new': 1, 'c': 0}\n")
            result = data.test_targets(path, ['a', 'b', 'c'], csr_matrix([[1, 0, 0]]), ['a'])
            self.assertEqual(result, ([{1}], 4, 3, 1, 1, 4))


if __name__ == '__main__':
    unittest.main()
