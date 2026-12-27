import io
import json
import runpy
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch


class SummaryTest(unittest.TestCase):
    def summarize(self, benchmark, scores):
        task = "AmazonCounterfactualClassification"
        result = {
            "task_name": task,
            "dataset_revision": "fixture",
            "mteb_version": "1.38.9",
            "evaluation_time": 0,
            "scores": scores,
        }
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / f"{task}.json").write_text(json.dumps(result))
            script = Path(__file__).with_name("summary.py")
            output = io.StringIO()
            with patch.object(sys, "argv", [str(script), folder, benchmark]), redirect_stdout(output):
                runpy.run_path(str(script))
        return output.getvalue().splitlines()

    def test_benchmark_splits_and_subsets(self):
        def rows(en, other):
            return [
                {"hf_subset": subset, "main_score": score, "languages": [language]}
                for subset, score, language in [
                    ("en", en, "eng-Latn"),
                    ("en-ext", other, "eng-Latn"),
                    ("de", other, "deu-Latn"),
                    ("ja", other, "jpn-Jpan"),
                ]
            ]

        scores = {"validation": rows(0.25, 0.25), "test": rows(0.875, 0.375)}
        for data in (scores, dict(reversed(list(scores.items())))):
            for benchmark, expected in [("MTEB(Multilingual, v2)", 0.375), ("MTEB(eng, v2)", 0.875)]:
                with self.subTest(benchmark=benchmark, splits=list(data)):
                    lines = self.summarize(benchmark, data)
                    self.assertIn(f"final score 1 {expected * 100}", lines)
                    self.assertIn(f"Mean(Type) {expected}", lines)

    def test_keep_precision_until_display(self):
        row = {"hf_subset": "en", "main_score": 0.123456, "languages": ["eng-Latn"]}
        lines = self.summarize("MTEB(eng, v2)", {"test": [row]})
        self.assertIn("AmazonCounterfactualClassification 12.35", lines)
        self.assertIn("final score 1 12.3456", lines)

    def test_no_selected_split(self):
        row = {"hf_subset": "en", "main_score": 0.5, "languages": ["eng-Latn"]}
        with self.assertRaisesRegex(SystemExit, "No matching task scores"):
            self.summarize("MTEB(eng, v2)", {"validation": [row]})
