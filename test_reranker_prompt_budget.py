import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from evaluation.qwen3_reranker_model import Qwen3RerankerInferenceModel
from examples.qwen3_reranker_vllm import Qwen3Rerankervllm


class RerankerBudgetTest(unittest.TestCase):
    def test_complete_prompt_includes_the_assistant_suffix_in_the_budget(self):
        for method in (Qwen3RerankerInferenceModel.process_batch, Qwen3Rerankervllm.compute_scores):
            with self.subTest(method=method.__qualname__):
                model = SimpleNamespace(
                    instruction="rank", format_instruction=Mock(), tokenizer=Mock(), lm=Mock(),
                    max_length=5, suffix_tokens=[8, 9], sampling_params=None,
                )
                model.tokenizer.apply_chat_template.return_value = [[1, 2, 3, 4, 5, 6], [7]]
                model.lm.generate.return_value = []
                method(model, [("q", "long"), ("q", "short")])
                prompts = model.lm.generate.call_args.args[0]
                self.assertEqual([p["prompt_token_ids"] for p in prompts], [[1, 2, 3, 8, 9], [7, 8, 9]])
                model.max_length = 1
                with self.assertRaises(ValueError):
                    method(model, [("q", "long")])
