"""Fast tests: no full training or held-out model selection in CI."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import numpy as np
import pandas as pd
from run_experiments import ROOT, both_metrics, clean_processing, configuration_list, group_ids, load_data, make_pipeline, metrics


class PipelineTests(unittest.TestCase):
    def test_metrics(self):
        self.assertEqual(metrics([1, 2, 3], [1, 2, 3])["R2"], 1)
        self.assertEqual(metrics([1, 2, 3], [2, 2, 2])["R2"], 0)
        self.assertIsNone(metrics([2, 2], [1, 3])["R2"])
        with self.assertRaises(ValueError):
            metrics([1, np.nan], [1, 2])

    def test_processing_and_groups(self):
        processing = clean_processing(pd.Series([" Strain Harderned (Hard) ", "Strain hardened", "No Processing"]))
        self.assertEqual(processing.nunique(), 2)
        groups = group_ids(pd.DataFrame({"x": [1.00000001, 1.00000002, 1.00000001]}), processing)
        self.assertEqual(groups[0], groups[1])
        self.assertNotEqual(groups[0], groups[2])

    def test_float32_group_aggregation(self):
        y = np.array([99., 101., 200., 250.])
        p = np.array([100.12345, 100.56789, 198.65432, 248.54321], dtype=np.float32)
        self.assertEqual(both_metrics(y, p, [0, 0, 1, 2]), both_metrics(y, p.astype(float), [0, 0, 1, 2]))

    def test_training_only_preprocessing(self):
        fit = pd.DataFrame({"x": [0., 2., 4., 6.], "Processing": ["A", "B", "A", "B"]})
        pipe = make_pipeline("Ridge", ["x"]).fit(fit, [1., 2., 3., 4.])
        self.assertEqual(pipe.named_steps["pre"].named_transformers_["num"].mean_[0], 3.)
        other = pd.DataFrame({"x": [1000.], "Processing": ["unseen"]})
        self.assertTrue(np.isfinite(pipe.predict(other)).all())
        self.assertEqual(pipe.named_steps["pre"].named_transformers_["num"].mean_[0], 3.)
        self.assertNotIn("unseen", pipe.named_steps["pre"].named_transformers_["cat"].categories_[0])

    def test_input_block_ablation(self):
        frame = pd.DataFrame({"x": [1., 2., 3., 4.], "Processing": ["A", "B", "A", "B"]})
        for columns, proc, dimension in [(["x"], False, 1), ([], True, 2), (["x"], True, 3)]:
            fitted = make_pipeline("Ridge", columns, proc).fit(frame, [2, 3, 4, 5])
            self.assertEqual(fitted.named_steps["pre"].transform(frame).shape[1], dimension)

    def test_dataset_contract(self):
        _, y, _, partitions, desc, conc = load_data(ROOT / "data")
        self.assertEqual(len(y), 1045)
        self.assertEqual(len(configuration_list("all", desc, conc)), 14)
        self.assertEqual(len(partitions["train"]), 838)


if __name__ == "__main__":
    unittest.main()
