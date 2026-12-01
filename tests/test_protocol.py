"""Small CPU checks for scientific invariants and publication portability."""
import importlib
import json
from pathlib import Path
import subprocess
import sys
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments/dynamic_6d"))
sys.path.insert(0, str(ROOT / "hil_physical_pipeline"))
from trajectories import generate, translation_metrics
from patterns import gray, project_mean, quantize, tensor


class ProtocolTests(unittest.TestCase):
    def test_full_suite_and_clean_deduplication(self):
        base = {"name": "fixture", "R": np.eye(3).tolist(), "t": [0, 0, 2.2]}
        suite = generate(base)
        self.assertEqual(list(suite), ["small1", "small2", "small3", "large2", "large3"])
        rows = [r for values in suite.values() for r in values]
        self.assertEqual(len(rows), 54)
        states = {tuple(np.round(np.r_[np.array(r["R"]).ravel(), r["t"]], 8)) for r in rows}
        self.assertEqual(len(states), 21)
        for r in rows:
            for key in ["R", "target_R"]:
                matrix = np.array(r[key])
                np.testing.assert_allclose(matrix.T @ matrix, np.eye(3), atol=1e-12)
                self.assertAlmostEqual(np.linalg.det(matrix), 1)

    def test_translation_direction_not_difference_of_norms(self):
        result = translation_metrics([1, 0, 0], [-1, 0, 0], [0, 0, 0])
        self.assertEqual(result["target_translation_m"], 2)
        self.assertEqual(result["translation_direction_projection_ratio"], -1)
        self.assertEqual(result["translation_direction_cosine"], -1)
        self.assertIsNone(translation_metrics([1, 0, 0], [0, 0, 0], [0, 0, 0])["translation_direction_projection_ratio"])

    def test_integer_mean_and_trust_at_clipping_limits(self):
        anchor = gray()
        for level in [-10., 10.]:
            projected = project_mean(torch.full((1, 3, 40, 40), level), tensor(anchor, "cpu"))
            pattern = quantize(projected, anchor)
            np.testing.assert_array_equal(pattern.astype(np.int64).sum((0, 1)), [204000] * 3)
            self.assertLessEqual(abs(pattern.astype(int) - anchor.astype(int)).max(), 38)

    def test_aiming_and_cli_imports(self):
        for name in ["aiming", "planar", "macro", "experiments.dynamic_6d.launch", "training.run"]:
            self.assertIsNotNone(importlib.import_module(name))

    def test_configuration_external_paths_are_relative(self):
        config = json.loads((ROOT / "configs/dynamic_6d.example.json").read_text(encoding="utf-8"))
        for key in ["scene_blend", "test_labels", "test_root"]:
            self.assertFalse(Path(config[key]).is_absolute())
        self.assertEqual(config["checkpoint_sha256"]["spnv2"], "401708415174ddff4c6f49c72b2838d6b2facf90754ea1739613a833fde0e8be")

    def test_ignore_rules_cover_nested_artifacts(self):
        paths = ["x/.runtime/python.exe", "x/.venv/site.py", "x/weights.pt", "x/movie.mp4", "x/runs/result.json", "x/outputs/render.png", "x/checkpoint_snapshot/best.pt", "x/.env", "x/private.pem"]
        result = subprocess.run(["git", "check-ignore", "--no-index", "-z", "--stdin"], input=("\0".join(paths) + "\0").encode(), cwd=ROOT, capture_output=True, check=True)
        self.assertEqual(set(result.stdout.decode().strip("\0").split("\0")), set(paths))
        result = subprocess.run(["git", "check-ignore", "--no-index", "models/manifest.json"], cwd=ROOT, capture_output=True)
        self.assertEqual(result.returncode, 1)


if __name__ == "__main__":
    unittest.main()
