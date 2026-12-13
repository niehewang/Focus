"""Generated fixtures for the optional comparison suite."""

from pathlib import Path
import sys
import unittest

import numpy as np

from focus.baselines import BUDGETS, FULL_METHODS, METHODS, full_ridge, score


lib = Path(__file__).resolve().parents[1] / "focus" / ("score.dll" if sys.platform == "win32" else "score.so")


class ComparisonTests(unittest.TestCase):
    @unittest.skipUnless(lib.is_file(), "compile the optional shared library to run this check")
    def test_native(self):
        rng = np.random.default_rng(52)
        reg = rng.integers(5, size=(16, 1024), dtype=np.uint16)
        truth = rng.integers(5, size=1024, dtype=np.uint16)
        fit = rng.integers(5, size=(64, 17, 4, 1024), dtype=np.uint16)
        fit[:, 1:, 0] = reg
        win, gap, raw = score(5, reg, truth, fit, reg[:2], audit=True)
        self.assertEqual(win.shape, (2, len(BUDGETS), len(METHODS)))
        self.assertEqual(raw.shape, win.shape + (17,))
        np.testing.assert_array_equal(win[:, :, 0], np.repeat([[1], [2]], len(BUDGETS), axis=1))
        self.assertTrue(np.all(gap[:, :, 0] > 0))
        with self.assertRaises(ValueError):
            score(4, reg, truth, fit, reg[:2])

    def test_categorical_ridge(self):
        rng = np.random.default_rng(8)
        bank = rng.integers(5, size=(2, 17, 3, 1024), dtype=np.uint16)
        target = bank[0, 1:3, 1].copy()
        win, gap = full_ridge(bank, target)
        self.assertEqual(win.shape, (2, len(BUDGETS), len(FULL_METHODS)))
        self.assertTrue(np.isfinite(gap).all())
        target[:, 16:] = 9
        other_win, other_gap = full_ridge(bank, target)
        np.testing.assert_array_equal(win[:, 0], other_win[:, 0])
        np.testing.assert_allclose(gap[:, 0], other_gap[:, 0])


if __name__ == "__main__":
    unittest.main()
