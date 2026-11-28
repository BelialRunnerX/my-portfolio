"""Score saved unseen-unit model feature vectors, or run a synthetic smoke test."""
import argparse
from pathlib import Path
import numpy as np
from scipy.special import expit
from run import generate,split,assignments,SEED,OUT

def score(X, model):
    with np.load(OUT/f"model-{model}.npz",allow_pickle=False) as m:
        X=(np.atleast_2d(X)-m["mean"])/m["scale"]
        if model=="scalar":
            z=(X@m["W"].T+m["b"]).ravel()
        else:
            z=(np.maximum(X@m["W0"]+m["b0"],0)@m["W1"]+m["b1"]).ravel()
        p=expit(z)
        return p,p>=m["threshold"]

if __name__=="__main__":
    import json
    from run import scores
    cli=argparse.ArgumentParser()
    cli.add_argument("model",choices=("scalar","spectrogram"))
    cli.add_argument("--features",type=Path,help="NumPy .npy matrix of already extracted features")
    args=cli.parse_args()
    if args.features:
        p,alert=score(np.load(args.features,allow_pickle=False),args.model)
        print(json.dumps({"probability":p.tolist(),"alert":alert.tolist()}))
    else:
        evidence=json.loads((OUT/"metrics.json").read_text())
        seed=evidence["seed"]
        rows,s,c=generate(seed)
        _,_,te=split(rows,seed,"unit",assignments(seed))
        p,alert=score((s if args.model=="scalar" else c)[te],args.model)
        y=rows[te,-1]
        ref=next(r for r in evidence["main"] if r["split"]=="unit" and r["model"]==args.model)
        np.testing.assert_allclose(scores(y,p,ref["threshold"]),ref["scores"],rtol=0,atol=1e-12)
        print(f"PASS: {args.model} serialized model reproduces held-out unit metrics on {len(te)} windows")
