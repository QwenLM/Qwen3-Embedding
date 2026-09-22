"""Regression tests for `TransformersTextEmbedder` pooling.

Run with `python test_qwen3_embedding_model.py` from this directory,
or with `pytest evaluation/` from the repository root.
"""
import unittest
from unittest import mock

import torch

from qwen3_embedding_model import TransformersTextEmbedder


class PoolingFirstTest(unittest.TestCase):
    def test_first_pooling_skips_padding(self):
        # hidden_state[b, s] == s, so each pooled value is the position that was picked.
        hidden_state = torch.arange(5).float().view(1, 5, 1).expand(3, 5, 1).contiguous()

        # The tokenizer is configured with `padding_side = "left"`, so position 0
        # is a PAD token for every sequence shorter than the longest one.
        left_padded = torch.tensor([[1, 1, 1, 1, 1], [0, 0, 1, 1, 1], [0, 0, 0, 0, 1]])
        pooled = TransformersTextEmbedder._pooling_first(hidden_state, left_padded)
        self.assertEqual(pooled.squeeze(-1).tolist(), [0.0, 2.0, 4.0])

        right_padded = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 0, 0], [1, 0, 0, 0, 0]])
        pooled = TransformersTextEmbedder._pooling_first(hidden_state, right_padded)
        self.assertEqual(pooled.squeeze(-1).tolist(), [0.0, 0.0, 0.0])


class PoolerDispatchTest(unittest.TestCase):
    def test_unknown_pooler_type_raises(self):
        with mock.patch("qwen3_embedding_model.AutoModel"), \
                mock.patch("qwen3_embedding_model.AutoTokenizer"):
            with self.assertRaises(ValueError):
                TransformersTextEmbedder(model="dummy", pooler_type="cls")


if __name__ == "__main__":
    unittest.main()
