"""Whole-region benchmark of centered crater candidates on synthetic terrain."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.ndimage import gaussian_filter
from scipy.special import expit

SIZE = 32
GRID = 8
SEED = 27409
GROUPS = dict(train=32, validation=10, test=16, shift=12)
BINS = np.arange(7) * np.pi / 7
RADII = [4.5, 7, 9.5]
Y, X = np.mgrid[:SIZE, :SIZE].astype(np.float32) - (SIZE - 1) / 2


def smooth_noise(rng, shape, sigma):
    z = gaussian_filter(rng.standard_normal(shape).astype('f'), sigma, mode='reflect')
    return (z-z.mean()) / max(z.std(), 1e-6)


def surface(r, radius, depth, rim):
    bowl = -depth * np.maximum(1-(r/radius)**2, 0)**2
    lip = rim * np.exp(-.5*((r/radius-1)/.13)**2)
    return bowl + lip


def data():
    """Separate continuous canvases, one RNG subtree and one sun angle per region."""
    images, rows = [], []
    for split, ss in zip(GROUPS, np.random.SeedSequence(SEED).spawn(len(GROUPS))):
        for q, child in enumerate(ss.spawn(GROUPS[split])):
            rng = np.random.default_rng(child)
            rid = f'{split}-{q:02d}'
            rough = q % 2 == 1
            shift = split == 'shift'
            low = q % 4 in (0, 1)
            elevation = rng.uniform(9, 18) if low else rng.uniform(31, 52)
            if shift:
                elevation = rng.uniform(5, 10) if low else rng.uniform(19, 29)
            az = rng.uniform(0, 2*np.pi)
            shape = (SIZE*GRID,)*2
            dem = (.045 if not rough else .08)*smooth_noise(rng,shape,1.6)
            dem += (.23 if not rough else .43)*smooth_noise(rng,shape,5)
            dem += .42*smooth_noise(rng,shape,16)
            albedo = (.045 if not rough else .075)*smooth_noise(rng,shape,2.8)
            albedo += .045*smooth_noise(rng,shape,9)
            y = np.array([0,1]*(GRID*GRID//2))
            rng.shuffle(y)
            for i, label in enumerate(y):
                a,b = divmod(i,GRID)
                s = (slice(a*SIZE,(a+1)*SIZE),slice(b*SIZE,(b+1)*SIZE))
                cx,cy = rng.uniform(-1.8,1.8,2)
                mx,my = X-cx,Y-cy
                theta = rng.uniform(0,2*np.pi)
                u,v = mx*np.cos(theta)+my*np.sin(theta), -mx*np.sin(theta)+my*np.cos(theta)
                elong = rng.uniform(.77,1) if not shift else rng.uniform(.67,.97)
                phi = np.arctan2(v/elong,u)
                r = np.hypot(u,v/elong)*(1+rng.uniform(.02,.12)*np.cos(3*phi+theta)
                                          +rng.uniform(.01,.08)*np.sin(5*phi+theta))
                size = i % 3
                radius = rng.uniform(*[(3.7,5.5),(5.5,8),(8,10.5)][size])
                # Identical support/taper and rendering regardless of class.
                fade = np.clip((14.2-np.maximum(np.abs(X),np.abs(Y)))/2.2,0,1)**2
                if label:
                    depth = radius*rng.uniform(.075,.19)*(0.75 if shift else 1)
                    lip = radius*rng.uniform(.017,.065)
                    sector = .57+.43*np.cos(phi-theta)**2
                    if shift:
                        sector *= .68+.32*np.cos(phi-theta)
                    dem[s] += fade*(surface(r,radius,depth,0)+sector*surface(r,radius,0,lip))
                    kind = 'crater'
                else:
                    kind = rng.choice(['plain','pit','ridge','albedo-ring','scar'])
                    if kind == 'pit':
                        dem[s] += fade*surface(r,radius,radius*rng.uniform(.08,.18),0)
                    elif kind == 'ridge':
                        dem[s] += fade*surface(r,radius,0,radius*rng.uniform(.025,.09))
                    elif kind == 'albedo-ring':
                        albedo[s] += fade*rng.uniform(-.15,.15)*np.exp(-.5*((r/radius-1)/.13)**2)
                    elif kind == 'scar':
                        dem[s] += fade*(radius*.05*np.exp(-.5*(u/1.4)**2)*(1+.4*np.cos(v/3)))
                rows.append(dict(region=rid,split=split,row=a,col=b,label=int(label),kind=kind,
                                 size=['small','medium','large'][size] if label else '',
                                 radius_px=float(radius) if label else None,
                                 terrain='rough' if rough else 'smooth',elevation_deg=float(elevation),
                                 sun_band='low' if low else 'high'))
            gy,gx = np.gradient(dem)
            el = np.deg2rad(elevation)
            shade = (np.sin(el)-np.cos(el)*(gx*np.cos(az)+gy*np.sin(az)))/np.sqrt(1+gx**2+gy**2)
            image = np.clip((.81+albedo)*(.08+.9*np.maximum(shade,0)),0,1)
            image = gaussian_filter(image,.6 if shift else .42)
            image = np.rint(np.clip(image+rng.normal(0,.010 if shift else .006,shape),0,1)*255) / 255
            for i in range(GRID**2):
                a,b = divmod(i,GRID)
                images.append(image[a*SIZE:(a+1)*SIZE,b*SIZE:(b+1)*SIZE])
    return np.array(images,dtype='f'), rows


def normalized(images):
    z = np.asarray(images,dtype='f')
    if z.ndim != 3 or z.shape[1:] != (SIZE,SIZE) or not np.isfinite(z).all():
        raise ValueError(f'expected finite [N,{SIZE},{SIZE}] candidate images')
    return (z-z.mean(axis=(1,2),keepdims=True))/np.maximum(z.std(axis=(1,2),keepdims=True),1e-6)


def templates():
    r = np.hypot(X,Y)
    ts = []
    for radius in RADII:
        z = surface(r,radius,.14*radius,.04*radius)
        dy,dx = np.gradient(z)
        for az in BINS:
            t = dx*np.cos(az)+dy*np.sin(az)
            ts.append((t/np.linalg.norm(t)).reshape(-1))
    return np.array(ts,dtype='f')


def ring_score(z):
    return np.max(np.abs(z.reshape(len(z),-1) @ templates().T),axis=1)/SIZE


def windows(x):
    # 5x5 learned convolution at stride 2, without padding.
    return np.ascontiguousarray(sliding_window_view(x,(5,5),axis=(1,2))[:,::2,::2]).reshape(len(x),14,14,25)


def forward(x,p):
    w,b,u,c,v,d = p
    raw = x @ w + b
    a = np.maximum(raw,0)
    # Spatial pooling preserves quadrant information.
    feat = a.reshape(len(a),2,7,2,7,-1).mean(axis=(2,4)).reshape(len(a),-1)
    h = feat@u+c
    logits = np.maximum(h,0)@v+d
    return logits[:,0], (raw,feat,h)


def fit(z,y):
    rng = np.random.default_rng(99137)
    def init(fan,n):
        return rng.normal(0,np.sqrt(2/fan),(fan,n)).astype('f')
    p = [init(25,16),np.zeros(16,'f'),init(64,32),np.zeros(32,'f'),init(32,1),np.zeros(1,'f')]
    m = [np.zeros_like(w) for w in p]
    v = [np.zeros_like(w) for w in p]
    t = 0
    train = windows(z)
    losses = []
    for ep in range(24):
        epoch = []
        for ids in np.array_split(rng.permutation(len(y)),max(1,len(y)//64)):
            x, yy = train[ids], y[ids]
            logit,(raw,feat,h) = forward(x,p)
            epoch.extend(np.logaddexp(0,logit)-yy*logit)
            dz = ((expit(logit)-yy)/len(ids)).astype('f')[:,None]
            dh = (dz@p[4].T)*(h>0)
            df = (dh@p[2].T).reshape(len(ids),2,1,2,1,16)/49
            dr = (df*(raw.reshape(len(ids),2,7,2,7,16)>0)).reshape(-1,16)
            g = [x.reshape(-1,25).T@dr,dr.sum(0),feat.T@dh,dh.sum(0),np.maximum(h,0).T@dz,dz.sum(0)]
            t += 1
            for j in range(len(p)):
                m[j] = .9*m[j]+.1*g[j]
                v[j] = .999*v[j]+.001*g[j]*g[j]
                p[j] -= .003*(m[j]/(1-.9**t))/(np.sqrt(v[j]/(1-.999**t))+1e-8)
        losses.append(float(np.mean(epoch)))
    return p, losses


def cnn_score(z,p):
    return np.concatenate([expit(forward(windows(a),p)[0]) for a in np.array_split(z,max(1,len(z)//128))])


def ba(y,pred):
    y=np.asarray(y,dtype=bool)
    return .5*(np.mean(pred[y])+np.mean(~pred[~y]))


def cutoff(y,s):
    # Rank buckets are derived from validation scores only. Higher wins ties.
    values = np.unique(np.r_[np.quantile(s,np.linspace(0,1,201)),float(s.max())+1])
    return float(max(values,key=lambda t:(ba(y,s>=t),t)))


def audit(rows,scores,thresholds):
    u = {m:np.array(s)>=thresholds[m] for m,s in scores.items()}
    y = np.array([r['label'] for r in rows],dtype=bool)
    split = np.array([r['split'] for r in rows])
    region = np.array([r['region'] for r in rows])
    report={}
    for part in GROUPS:
        group = split==part
        reg = np.unique(region[group])
        mats=np.array([[ba(y[region==r],pred[region==r]) for pred in u.values()] for r in reg])
        rng = np.random.default_rng(99256)
        d = {'parents':len(reg),'candidates':int(group.sum()),
             'balanced_accuracy':dict(zip(u,mats.mean(axis=0).tolist())),
             'region_metrics':[{'region':r,**dict(zip(u,row.tolist()))} for r,row in zip(reg,mats)]}
        if part in ('test','shift'):
            draws = mats[rng.integers(len(reg),size=(10000,len(reg)))].mean(axis=1)
            d['percentile_95_region_bootstrap']={**{m:np.quantile(draws[:,j],[.025,.975]).tolist() for j,m in enumerate(u)},
                                               'cnn_minus_ring':np.quantile(draws[:,1]-draws[:,0],[.025,.975]).tolist()}
            d['cnn_minus_ring']=float((mats[:,1]-mats[:,0]).mean())
        slices=[]
        filters={'terrain':['smooth','rough'],'sun_band':['low','high'],'size':['small','medium','large'],
                 'kind':['plain','pit','ridge','albedo-ring','scar']}
        for field, vals in filters.items():
            col=np.array([r[field] for r in rows])
            for val in vals:
                g=group&(col==val)
                s={'slice':f'{field}={val}','parents':len(np.unique(region[g])),
                   'positive':int((g&y).sum()),'negative':int((g&~y).sum())}
                for m,pred in u.items():
                    s[m]={'tp':int((g&y&pred).sum()),'fn':int((g&y&~pred).sum()),
                          'tn':int((g&~y&~pred).sum()),'fp':int((g&~y&pred).sum())}
                slices.append(s)
        d['slices']=slices
        report[part]=d
    return report


def save_example(out,images,rows):
    # Fixed region/grid positions, not selected for model performance.
    ids=[next(i for i,r in enumerate(rows) if r['region']==k) for k in ('test-00','shift-00')]
    np.save(out/'examples.npy',images[np.r_[ids[0]:ids[0]+4,ids[1]:ids[1]+4]],allow_pickle=False)
    (out/'examples_metadata.json').write_text(json.dumps([rows[i] for start in ids for i in range(start,start+4)],indent=2)+'\n')


def run(args):
    out=Path(args.out)
    out.mkdir(parents=True,exist_ok=True)
    x,rows=data()
    z=normalized(x)
    y=np.array([r['label'] for r in rows])
    train=np.array([r['split']=='train' for r in rows])
    validation=np.array([r['split']=='validation' for r in rows])
    r=ring_score(z)
    if args.model:
        p,t=load(args.model)
        losses=None
    else:
        p,losses=fit(z[train],y[train])
        t={'ring':cutoff(y[validation],r[validation])}
    c=cnn_score(z,p)
    if not args.model:
        t['cnn']=cutoff(y[validation],c[validation])
        np.savez_compressed(out/'model.npz',*p,thresholds=[t['ring'],t['cnn']])
    scores={'ring':r,'cnn':c}
    report={'config':{'seed':SEED,'fit_seed':99137,'bootstrap_seed':99256,'canvas_px':SIZE*GRID,
                      'patch_px':SIZE,'epochs':24,'parameter_count':sum(w.size for w in p),'groups':GROUPS},
            'thresholds':t,'training_bce':losses,'splits':audit(rows,scores,t)}
    (out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    with open(out/'predictions.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=[*rows[0],'ring_score','cnn_score','ring_decision','cnn_decision'])
        w.writeheader()
        for row,a,b in zip(rows,r,c):
            w.writerow(dict(row,ring_score=float(a),cnn_score=float(b),
                            ring_decision=int(a>=t['ring']),cnn_decision=int(b>=t['cnn'])))
    save_example(out,x,rows)
    print(json.dumps({k:dict(v['balanced_accuracy'],parents=v['parents']) for k,v in report['splits'].items()},indent=2))


def load(model):
    with np.load(model,allow_pickle=False) as f:
        p=[f[f'arr_{i}'] for i in range(6)]
        return p,dict(zip(('ring','cnn'),map(float,f['thresholds'])))


def predict(args):
    p,t=load(args.model)
    x=np.load(args.images,allow_pickle=False)
    z=normalized(x[None] if x.ndim==2 else x)
    s=dict(ring=ring_score(z),cnn=cnn_score(z,p))
    print(json.dumps([{m:{'score':float(v[i]),'decision':int(v[i]>=t[m])} for m,v in s.items()}
                      for i in range(len(z))],indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(required=True)
    ev=sub.add_parser('benchmark',help='fit and evaluate, or replay using --model')
    ev.add_argument('--model')
    ev.add_argument('--out',default='results')
    ev.set_defaults(fn=run)
    pr=sub.add_parser('predict',help='batch inference on grayscale NPY candidates')
    pr.add_argument('--model',default='results/model.npz')
    pr.add_argument('--images',default='results/examples.npy')
    pr.set_defaults(fn=predict)
    args=parser.parse_args()
    args.fn(args)
