import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
import unittest
import numpy as np
from benchmark import GROUPS, SIZE, GRID, ba, cnn_score, cutoff, data, load, normalized, ring_score


class BenchmarkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.images,cls.rows=data()

    def test_region_atomicity_and_tile_ownership(self):
        by=defaultdict(list)
        for r in self.rows:
            by[r['region']].append(r)
        self.assertEqual(len(by),sum(GROUPS.values()))
        self.assertEqual(Counter(g[0]['split'] for g in by.values()),GROUPS)
        for group in by.values():
            self.assertEqual(len({r['split'] for r in group}),1)
            self.assertEqual(len({r['elevation_deg'] for r in group}),1)
            self.assertEqual(sum(r['label'] for r in group),32)
            self.assertEqual({(r['row'],r['col']) for r in group},
                             {(r,c) for r in range(GRID) for c in range(GRID)})
        self.assertEqual(len({x.tobytes() for x in self.images}),len(self.rows))

    def test_example_and_model_match_prediction_manifest(self):
        with Path('results/predictions.csv').open() as f:
            by={(r['region'],int(r['row']),int(r['col'])):r for r in csv.DictReader(f)}
        rows=json.loads(Path('results/examples_metadata.json').read_text())
        images=np.load('results/examples.npy',allow_pickle=False)
        p,t=load('results/model.npz')
        self.assertEqual(sum(a.size for a in p),2529)
        z=normalized(images)
        for model,s in {'cnn':cnn_score(z,p),'ring':ring_score(z)}.items():
            for m,score in zip(rows,s):
                r=by[m['region'],m['row'],m['col']]
                self.assertAlmostEqual(float(score),float(r[model+'_score']),places=5)
                self.assertEqual(int(score>=t[model]),int(r[model+'_decision']))

    def test_known_metric_and_cutoff(self):
        y=np.array([1,1,0,0])
        s=np.array([.7,.8,.2,.1])
        self.assertEqual(ba(y,s>=cutoff(y,s)),1.)
        self.assertEqual(ba(y,s>=1.),.5)

    def test_normalization_validation(self):
        self.assertTrue(np.all(normalized(np.ones((1,SIZE,SIZE)))==0))
        with self.assertRaises(ValueError):
            normalized(np.ones((1,3,3)))
        with self.assertRaises(ValueError):
            normalized(np.full((1,SIZE,SIZE),np.nan))


if __name__=='__main__':
    unittest.main()
