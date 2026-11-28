"""Apply a bundled detector to big-endian-independent 48x48 8-bit grayscale images."""
import argparse
import numpy as np
from PIL import Image
import study
p=argparse.ArgumentParser();p.add_argument('file');p.add_argument('--model',choices=['template','clean','mixed'],default='template')
a=p.parse_args()
with Image.open(a.file) as image:
    if image.mode!='L' or image.size!=(study.D,study.D):p.error('expected a 48×48 8-bit grayscale image')
    input_=np.asarray(image)[None]
x=study.preprocess(input_)
if a.model=='template':s=study.simple(x)
else:
    with np.load(study.ROOT/f'cnn_{a.model}.npz',allow_pickle=False) as w:
        s=study.score(study.patches(x),[w[k] for k in ('kernel','conv_bias','head','bias')])
print(float(s[0]))  # Raw detector score, not a calibrated probability.
