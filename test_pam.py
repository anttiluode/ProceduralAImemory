"""Plumbing tests on a random tiny model.   python -m unittest test_pam"""
import glob
import os
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np

import lm as L
import procedures as P


class T(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lm = L.tiny()
        cls.m = P.Machine(cls.lm, SimpleNamespace(seed=0, tiny=True), "/tmp")

    def test_slot_frame_puts_the_neutral_token_in_the_slot(self):
        ids, pos = self.m.op_frame("zorp", [("big", "small")], None)
        self.assertEqual(ids[pos], self.m.neutral_id)

    def test_writing_the_slot_changes_only_with_a_vector(self):
        rows = [self.m.op_frame("zorp", [], None)] * 2
        v = np.random.default_rng(0).standard_normal((2, self.lm.d)).astype(np.float32) * 5
        a = self.m.run(rows)
        b = self.m.run(rows, writes=[None, None])
        c = self.m.run(rows, writes=list(v), read=[9])
        self.assertTrue(np.array_equal(a["top"], b["top"]))
        self.assertEqual(c["states"][9].shape, (2, self.lm.d))
        d = self.m.run(rows, writes=list(v), read=[9])
        self.assertTrue(np.allclose(c["states"][9], d["states"][9]))
        e = self.m.run(rows, read=[9])
        self.assertFalse(np.allclose(c["states"][9], e["states"][9]))

    def test_ridge_recovers_a_linear_map(self):
        rng = np.random.default_rng(0)
        X = rng.standard_normal((400, 20))
        W = rng.standard_normal((20, 20))
        B, xm, ym = P.ridge(X, X @ W + 1.0, 1e-8)
        self.assertLess(np.abs((X - xm) @ B + ym - (X @ W + 1.0)).max(), 1e-4)

    def test_whole_run(self):
        import run_all
        with tempfile.TemporaryDirectory() as d:
            run_all.main(["--tiny", "--out", d])
            folder = glob.glob(os.path.join(d, "*"))[0]
            for f in ("report.txt", "procedures.txt", "library.npz", "texts.json"):
                self.assertTrue(os.path.exists(os.path.join(folder, f)), f)


if __name__ == "__main__":
    unittest.main()
