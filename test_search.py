import unittest

import torch
from search import nearest


class SearchTests(unittest.TestCase):
    def test_cosine_ranking_and_stable_ties(self):
        gallery = torch.tensor([[1.0, 0.0], [19.0, 0.0], [1.0, 2.0]])
        q = torch.tensor([1.0, 0.0])
        self.assertEqual([i for i, _ in nearest(gallery, q, 2)], [0, 1])
        self.assertEqual([i for i, _ in nearest(gallery, q, 3, exclude=0)], [1, 2])

    def test_zero_query_is_invalid(self):
        with self.assertRaisesRegex(ValueError, "nonzero"):
            nearest(torch.ones(2, 2), torch.zeros(2), 1)
