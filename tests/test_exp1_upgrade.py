import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from rstlib.core.real_data import load_dataset, real_batch, sha256, SPLITS, PREPARATION_VERSION


class RealDataTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "data.npz"
        n = 10000
        values = np.repeat(np.arange(n, dtype=np.float32)[:, None], 2, axis=1)
        np.savez(self.path, values=values, valid=np.ones_like(values, dtype=bool), timestamps=np.arange(n) * 60)
        self.meta = {"splits": SPLITS, "preparation_version": PREPARATION_VERSION,
                     "prepared_sha256": sha256(self.path), "dataset": "electricity"}
        self.path.with_suffix(".json").write_text(json.dumps(self.meta))
        self.cfg = {"dataset": "electricity", "data_path": str(self.path)}

    def tearDown(self):
        load_dataset.cache_clear()
        self.tmp.cleanup()

    def test_future_labels_never_enter_retraining_batch(self):
        x, y = real_batch(self.cfg, 30, 16, 6, 1, split="test", cutoff=8500)
        self.assertTrue(np.all(y[:, -1, 0] < 8500))
        np.testing.assert_equal(y[:, -1, 0], x[:, -1, 0] + 6)
        x2, y2 = real_batch(self.cfg, 30, 16, 6, 1, split="test", cutoff=8500, future=True)
        self.assertTrue(np.all(x2[:, -1, 0] >= 8500))
        self.assertTrue(np.all(y2[:, -1, 0] >= 8506))

    def test_splits_and_reference_probe_are_disjoint(self):
        for split, (lo, hi) in SPLITS.items():
            x, y = real_batch(self.cfg, 30, 16, 6, 11, split=split)
            self.assertTrue(np.all(x[:, 0, 0] >= int(10000 * lo)))
            self.assertTrue(np.all(y[:, -1, 0] < int(10000 * hi)))

    def test_no_synthetic_fallback_and_hash_check(self):
        with self.assertRaises(ValueError):
            real_batch(self.cfg, 2, 5000, 6, 1, split="test")
        self.path.write_bytes(b"changed")
        load_dataset.cache_clear()
        with self.assertRaises(ValueError):
            load_dataset(str(self.path))


if __name__ == "__main__":
    unittest.main()
