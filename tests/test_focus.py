"""Independent numerical and decision checks using generated inputs."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

from focus import Trace, evaluate, fit, trace
from focus.__main__ import main
from focus.model import decision
from focus.replay import replay


class ScoreTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(23)
        self.x = self.rng.integers(3, size=(5, 4, 2, 6))

    def test_against_direct_solve(self):
        y = self.rng.integers(4, size=(9, 6))
        # Explicit coordinates also cover the category absent in training.
        phi = np.eye(4)[self.x].reshape(5, 4, 2, 24)
        targets = np.eye(4)[y].reshape(9, 24)
        for pooled in (False, True):
            means = phi.mean(axis=(0, 2) if pooled else (0,), keepdims=True)
            residual = (phi - means).reshape(-1, 24)
            mu = means.reshape(-1, 24)
            weights = np.linalg.solve(residual.T @ residual + 7 * np.eye(24), mu.T)
            expected = targets @ weights - 0.5 * np.diag(mu @ weights)
            actual = fit(self.x, pooled=pooled, ridge=7).scores(y)
            np.testing.assert_allclose(actual.reshape(expected.shape), expected, atol=1e-12)

    def test_prefix_independence(self):
        y = self.x[0].copy()
        first = trace(self.x, y, (2, 6))
        x = self.x.copy()
        x[..., 2:] = 0
        y[..., 2:] = 10
        second = trace(x, y, (2,))
        np.testing.assert_array_equal(first.winner[..., :1], second.winner)
        np.testing.assert_allclose(first.lead[..., :1], second.lead)

    def test_long_prefix_and_sparse_ids(self):
        x = self.rng.integers(3, size=(3, 4, 2, 75))
        model = fit(x)
        mapped = fit(x * 900_000_000)
        y = x[0, :, 0, :]
        np.testing.assert_allclose(model.scores(y), mapped.scores(y * 900_000_000))

    def test_suppression(self):
        _, lead = decision(np.array([[2, 1, 0], [0, 2, 2], [0, 2, 1]]), 2)
        np.testing.assert_array_equal(lead, [0, 0, 2])

    def test_invalid_inputs(self):
        for x in (self.x - 1, self.x.astype(float), self.x[:, :1], self.x[:0]):
            with self.assertRaises(ValueError):
                fit(x)
        for budgets in ((), (2, 2), (0, 1), (1, 8), (3.0,)):
            with self.assertRaises(ValueError):
                trace(self.x, self.x, budgets)
        with self.assertRaises(ValueError):
            fit(self.x, ridge=0)


class ReviewTests(unittest.TestCase):
    def test_order_statistic(self):
        w = np.ones((99, 2, 1, 2), int)
        g = np.zeros(w.shape)
        g[:, 0, 0, 1] = np.arange(1, 100)
        g[:, 1] = 1000  # high but correct
        self.assertEqual(Trace((1, 2), w, g).cutoff(), 95)
        self.assertTrue(np.isinf(Trace((1, 2), w[:18], g[:18]).cutoff()))

    def test_strict_and_earliest(self):
        path = Trace((2, 4, 8), np.array([[1, 2, 1], [1, 1, 1]]),
                     np.array([[3, 4, 5], [2, 1, 3]]))
        label, cost = path.first(3)
        np.testing.assert_array_equal(label, [2, 0])
        np.testing.assert_array_equal(cost, [4, 8])

    def test_later_opportunity(self):
        w = np.array([[[[0, 0]], [[1, 2]], [[2, 2]]]])
        g = np.array([[[[0, 0]], [[3, 4]], [[0, 0]]]])
        s = Trace((2, 4), w, g).summarize(1)
        self.assertEqual(s["blocks_with_wrong_report"], 0)
        self.assertEqual(s["blocks_with_wrong_opportunity"], 1)
        self.assertEqual((s["correct"], s["wrong"], s["abstained"]), (1, 0, 1))

    def test_cli_and_unattainable_rank(self):
        x = np.random.default_rng(4).integers(3, size=(8, 3, 2, 4))
        with tempfile.TemporaryDirectory() as folder, redirect_stdout(io.StringIO()) as out:
            p = Path(folder, "tiny.npz")
            np.savez(p, fit=x[:2], calibration=x[2:6], test=x[6:])
            main([str(p), "--budgets", "2", "4"])
            result = json.loads(out.getvalue())
        self.assertIsNone(result["cutoff"])
        self.assertEqual(result["metrics"]["abstained"], 8)
        self.assertEqual(result["metrics"]["mean_queries"], 4)


class ReplayTests(unittest.TestCase):
    def test_replay_and_evaluate(self):
        rng = np.random.default_rng(10)
        x, y = rng.normal(size=(60, 5)), np.arange(60) % 3
        pools = (x[:20], y[:20], x[20:40], y[20:40], x[40:], y[40:])
        opts = dict(blocks=27, depths=(0, 1, 3), probes=12, train_steps=4, seed=8)
        bank, reg, truth = replay(*pools, **opts)
        self.assertEqual(bank.shape, (27, 5, 3, 12))
        self.assertEqual(truth.shape, (12,))
        np.testing.assert_array_equal(bank[:, 1:, 0], np.broadcast_to(reg, (27, 4, 12)))
        np.testing.assert_array_equal(bank, replay(*pools, **opts)[0])
        frozen, _, _ = replay(*pools, update_rate=0, **opts)
        np.testing.assert_array_equal(frozen[:, :, 0], bank[:, :, 0])
        np.testing.assert_array_equal(frozen[:, :, 0], frozen[:, :, 2])
        tau, summary = evaluate(bank[:4], bank[4:23], bank[23:], (4, 8, 12))
        self.assertTrue(np.isfinite(tau))
        self.assertEqual(sum(summary[k] for k in ("correct", "wrong", "abstained")), 48)


if __name__ == "__main__":
    unittest.main()
