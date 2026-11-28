import json,unittest
import numpy as np
from PIL import Image
import study
class Tests(unittest.TestCase):
    def test_generator(self):
        x,y=study.parents(3,123);z,w=study.parents(3,123)
        np.testing.assert_array_equal(x,z);np.testing.assert_array_equal(y,w)
        self.assertEqual(x.shape,(24,48,48));self.assertEqual(x.dtype,np.uint8);self.assertEqual(np.sum(y),12)
        self.assertFalse(np.array_equal(x,study.parents(3,124)[0]))
    def test_compression_and_control(self):
        x,y=study.parents(3,123)
        r,b=study.variant(x,None);q,c=study.variant(x,30)
        np.testing.assert_array_equal(x,r);self.assertTrue(np.all(b==8))
        self.assertEqual(q.shape,x.shape);self.assertTrue(np.all(c<8))
        v=study.controls(x)
        np.testing.assert_array_equal(np.sort(v.reshape(len(v),-1)),np.sort(x.reshape(len(x),-1)))
        np.testing.assert_array_equal(study.entropy(v),study.entropy(x))
        self.assertFalse(np.array_equal(v,x))
    def test_model_and_results(self):
        x,_=study.parents(1,41);p=study.patches(study.preprocess(x));self.assertEqual(p.shape,(8,100,9))
        for name in ('clean','mixed'):
            with np.load(study.ROOT/f'cnn_{name}.npz',allow_pickle=False) as z:
                out=study.score(p,[z[k] for k in ('kernel','conv_bias','head','bias')])
                self.assertTrue(np.isfinite(out).all())
        r=json.loads((study.ROOT/'results.json').read_text(),parse_constant=lambda bad: self.fail(bad))
        self.assertEqual(r['split_parents'],[210,70,160])
        self.assertEqual(r['results'][0]['entropy'],r['results'][-1]['entropy'])
        for r0 in r['results']:
            for mod in r0['detectors'].values():
                self.assertTrue(0<=mod['ap']<=1)
                self.assertEqual(len(mod['contrast']),4)
                self.assertTrue(all(0<=a['sensitivity']<=1 and 0<=a['fpr']<=1 for a in mod['contrast']))
        for p in ('detectability.png','entropy-size.png'):
            with Image.open(study.ROOT/p) as im:
                self.assertGreater(im.width,1100);self.assertGreater(im.height,600);im.verify()
if __name__=='__main__':unittest.main()
