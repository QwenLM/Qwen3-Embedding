import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, mock_open, patch

from qwen3_reranker_model import Qwen3RerankerInferenceModel


class TestRerankerBatching(unittest.TestCase):
    def setUp(self):
        self.model = Mock()
        self.model.process_batch.side_effect = lambda pairs: [float(d) for q, d in pairs]
        self.pairs = [("query", str(i)) for i in range(5)]

    def test_predict_keeps_order_and_last_partial_batch(self):
        scores = Qwen3RerankerInferenceModel.predict(self.model, self.pairs, batch_size=2)
        self.assertEqual(scores, [0., 1., 2., 3., 4.])
        self.assertEqual([len(call.args[0]) for call in self.model.process_batch.call_args_list], [2, 2, 1])

    def test_predict_without_batch_size_keeps_single_call(self):
        Qwen3RerankerInferenceModel.predict(self.model, self.pairs)
        self.model.process_batch.assert_called_once_with(self.pairs)

    def test_empty_input_skips_generation(self):
        self.assertEqual(Qwen3RerankerInferenceModel.predict(self.model, [], batch_size=2), [])
        self.model.process_batch.assert_not_called()

    def test_invalid_batch_size(self):
        for batch_size in (0, -1):
            with self.assertRaises(ValueError):
                Qwen3RerankerInferenceModel.predict(self.model, self.pairs, batch_size=batch_size)
        self.model.process_batch.assert_not_called()

    def test_evaluation_passes_batch_size_on_retry(self):
        import run_mteb_reranking as runner

        args = SimpleNamespace(encode_kwargs={"batch_size": 2}, previous_results="in", output_dir="out")
        task = SimpleNamespace(metadata=SimpleNamespace(name="test", eval_splits=["test"]), hf_subsets=["en"])
        evaluation = Mock(tasks=[task])
        evaluation.run.side_effect = [RuntimeError("retry"), None]
        with (
            patch.dict(os.environ),
            patch("builtins.open", mock_open(read_data="{}")),
            patch.object(runner.torch.cuda, "device_count", return_value=0),
            patch.object(runner.mteb, "MTEB", return_value=evaluation),
        ):
            runner.run_eval(self.model, [task], args)
        self.assertEqual(evaluation.run.call_count, 2)
        for call in evaluation.run.call_args_list:
            self.assertEqual(call.kwargs["encode_kwargs"]["batch_size"], 2)
