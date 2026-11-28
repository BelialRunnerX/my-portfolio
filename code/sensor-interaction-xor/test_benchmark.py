import tempfile
import unittest
from pathlib import Path

import numpy as np

import benchmark as b


class BenchmarkTests(unittest.TestCase):
    def test_exact_balanced_xor_information(self):
        x = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
        y = x[:, 0] ^ x[:, 1]
        np.testing.assert_allclose(b.scorer(x, 2)(y), [0, 0])
        np.testing.assert_allclose(b.scorer((2 * x[:, 0] + x[:, 1])[:, None], 4)(y), [1])

    def test_independent_sessions_from_seed_streams(self):
        a, c = np.random.SeedSequence(73).spawn(2)
        x, y = b.simulate(a, 2, 1.2)
        xt, yt = b.simulate(c, 16, 1.2)
        self.assertEqual((x.shape, y.shape), ((64, 16), (64,)))
        self.assertEqual((xt.shape, yt.shape), ((512, 16), (512,)))
        self.assertFalse(set(map(tuple, x)) & set(map(tuple, xt)))

    def test_block_permutation_preserves_session_label_counts(self):
        y = np.random.default_rng(1).integers(2, size=(2, b.ROWS))
        def score(p):
            np.testing.assert_array_equal(p.reshape(y.shape).sum(axis=1), y.sum(axis=1))
            return np.array([0, 1])
        self.assertEqual(b.perm_test(score, y.ravel(), np.random.default_rng(9), True), (1, 1, 1))

    def test_saved_weights_and_reject_schema_mismatch(self):
        weights = b.ROOT / "results" / "pair_weights.json"
        with tempfile.TemporaryDirectory() as tmp:
            source, dest = Path(tmp) / "x.csv", Path(tmp) / "y.csv"
            source.write_text("bad\n1\n")
            with self.assertRaises(ValueError):
                b.predict(weights, source, dest)
            b.predict(weights, b.ROOT / "results" / "example.csv", dest)
            self.assertEqual(len(dest.read_text().splitlines()), 9)
            for line in dest.read_text().splitlines()[1:]:
                p, outcome = line.split(",")
                self.assertEqual(int(outcome), int(float(p) >= .5))


if __name__ == "__main__":
    unittest.main()
