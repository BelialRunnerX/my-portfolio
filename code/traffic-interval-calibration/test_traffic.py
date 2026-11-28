"""Contract and leakage checks; run with python -m unittest -v."""
from pathlib import Path
import tempfile
import unittest

import traffic as t


class Benchmark(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = list(t.generate())
        cls.model = t.fit(cls.rows)

    def test_time_and_site_holdout(self):
        partitions = {}
        for row in self.rows:
            partitions.setdefault(t.split(row), []).append(row)
        train, cal = partitions['train'], partitions['calibration']
        self.assertEqual(len(self.rows), 32928)
        self.assertEqual(len({r[:4] for r in self.rows}), len(self.rows))
        self.assertEqual((len(train), len(cal)), (6720, 3360))
        self.assertLess(max(r[0] for r in train), min(r[0] for r in cal))
        for cell in t.CELLS:
            test = partitions[cell]
            self.assertLess(max(r[0] for r in cal), min(r[0] for r in test))
            self.assertEqual(not ({r[3] for r in test} & {r[3] for r in train+cal}),
                             cell.endswith('_unseen'))
            self.assertEqual(len(test), 2688 if cell.endswith('_unseen') else 6720)

    def test_held_out_targets_cannot_change_fitted_model_or_radii(self):
        changed = [r[:-1]+(r[-1]+1000,) if t.split(r) not in ('train','calibration')
                   else r for r in self.rows]
        self.assertEqual(t.fit(changed), self.model)

    def test_calibration_targets_affect_radius_not_point_model(self):
        changed = [r[:-1]+(r[-1]+1000,) if t.split(r) == 'calibration' else r
                   for r in self.rows]
        a = t.fit(changed)
        for key in ('beta','seasonal'):
            self.assertEqual(a[key], self.model[key])
        self.assertNotEqual(a['radius'], self.model['radius'])

    def test_order_statistic(self):
        self.assertEqual(t.radius(list(reversed(range(19)))), 17)
        with self.assertRaises(ValueError):
            t.radius([1, 2, 3])

    def test_target_free_inference_and_nonnegative_bounds(self):
        row = self.rows[-1]
        info = t.predict(self.model, row[:-1])
        for key, d in info.items():
            self.assertEqual(tuple(d.values()), t.interval(self.model, row, key))
            self.assertTrue(0 <= d['lower'] <= d['center'] <= d['upper'])
        with self.assertRaises(ValueError):
            t.predict(self.model, row)
        invalid = list(row[:-1])
        invalid[0] = 12  # Inconsistent with the target day.
        with self.assertRaises(ValueError):
            t.predict(self.model, invalid)

    def test_gzip_roundtrip(self):
        with tempfile.TemporaryDirectory() as raw:
            path = Path(raw)
            t.write_data(path)
            self.assertEqual(list(t.read_data(path)), self.rows)

    def test_metric_bookkeeping(self):
        results = t.evaluate(self.model, self.rows)
        for cell, views in results.items():
            for first, second in (('holiday','not_holiday'), ('rain_forecast','dry_forecast')):
                self.assertEqual(views[first]['rows'] + views[second]['rows'], views['all']['rows'])
            for d in views.values():
                for method in t.METHODS:
                    m = d[method]
                    self.assertAlmostEqual(m['coverage'] + m['below'] + m['above'], 1.)
                    self.assertGreater(m['mean_width'], 0)
                    self.assertGreaterEqual(m['interval_score'], m['mean_width'])
                    self.assertTrue(0 <= m['coverage_ci95'][0] <= m['coverage_ci95'][1] <= 1)
