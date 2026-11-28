"""Fetch the two pinned CC0 USGS mirror inputs and check exact SHA-256."""
import urllib.request,hashlib
from spectra import ROOT,HASH
BASE='https://raw.githubusercontent.com/samthiele/ispec/745e01bfc2f2cb5b67c7d23d2c99ee9a3f227d1d/public/libraries/'
p=ROOT/'data';p.mkdir(exist_ok=True)
for fn, expected in HASH.items():
    with urllib.request.urlopen(BASE+fn,timeout=60) as fp: b=fp.read()
    assert hashlib.sha256(b).hexdigest()==expected,fn
    tmp=p/(fn+'.tmp');tmp.write_bytes(b);tmp.replace(p/fn)
    print('Stored verified source:',fn)
