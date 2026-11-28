"""Reproducible experiment. python study.py [--quick]"""
import argparse, io, json, pathlib
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.ndimage import gaussian_filter, shift
from scipy.special import expit
from PIL import Image, features
import PIL
from sklearn import __version__ as skversion
from sklearn.metrics import average_precision_score, roc_auc_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SEED=81307
QUAL=[None,95,75,50,30,10]
CONTRAST=[1.4,2.2,3.4,5.4]
D=48
ROOT=pathlib.Path(__file__).parent
def ring(sigma=1):
    y,x=np.mgrid[:D,:D]-23.5
    a=np.exp(-.5*((np.hypot(x,y)-5)/sigma)**2)
    return a/a.max()
TEMPLATE=ring()
def parents(count,seed):
    rng=np.random.default_rng(seed)
    y,x=np.mgrid[:D,:D]/D
    ims=[]; target=[]
    for _ in range(count):
        a=rng.uniform(82,174)+rng.uniform(-18,18)*(x-.5)+rng.uniform(-18,18)*(y-.5)
        n=gaussian_filter(rng.normal(size=(D,D)),sigma=rng.uniform(1.5,4))
        a=a+3*n/n.std()+rng.normal(0,rng.uniform(3.5,6),size=(D,D))
        for j in range(10):
            px,py=rng.uniform(-.1,1.1,2); s=rng.uniform(.013,.058)
            a+=rng.uniform(1,14)*np.exp(-((x-px)**2+(y-py)**2)/(2*s*s))
        a=np.clip(a,0,255)
        for peak in CONTRAST:
            for positive in (0,1):
                # Independent shot/read-noise realization; common background per parent.
                b=a+rng.normal(0,1.7,a.shape)
                if positive:
                    dx,dy=rng.uniform(-2,2,2)
                    b=b+peak*shift(TEMPLATE,(dy,dx),order=1,mode='constant')
                ims.append(np.rint(np.clip(b,0,255)).astype(np.uint8))
                target.append(positive)
    return np.stack(ims),np.asarray(target)
def variant(ims, quality):
    if quality is None:
        return ims.copy(),np.full(len(ims),8.)
    dec=[]; bpp=[]
    for a in ims:
        stream=io.BytesIO(); Image.fromarray(a).save(stream,'JPEG', quality=quality,optimize=False,progressive=False)
        bpp.append(len(stream.getvalue())*8/a.size);stream.seek(0)
        with Image.open(stream) as im:dec.append(np.asarray(im,dtype=np.uint8))
    return np.stack(dec),np.asarray(bpp)
def entropy(images):
    out=[]
    for a in images:
        p=np.bincount(a.ravel(),minlength=256)/a.size;p=p[p>0]
        out.append(-np.sum(p*np.log2(p)))
    return np.array(out)
def preprocess(a):
    a=a.astype(np.float32)
    return (a-gaussian_filter(a,sigma=(0,3.,3.)))/5.
def simple(x):
    t=preprocess(TEMPLATE[None])[0]
    vals=[]
    for dy in [-2,0,2]:
        for dx in [-2,0,2]:
            u=np.roll(t,(dy,dx),axis=(0,1))
            vals.append(np.einsum('ijk,jk->i',x,u,optimize=True)/np.linalg.norm(u))
    return np.max(vals,axis=0)
def patches(x):
    # Fixed 2x2 mean pooling of central 24x24; learned 3x3 kernels, no augmentations.
    r=x[:,12:36,12:36].reshape(-1,12,2,12,2).mean((2,4))
    return sliding_window_view(r,(3,3),axis=(1,2)).reshape(len(x),100,9).astype(np.float32)
def fit(p,y,seed,epochs=36):
    rng=np.random.default_rng(seed)
    k=rng.normal(0,.25,(9,10)).astype(np.float32); c=np.zeros(10,np.float32)
    w=rng.normal(0,.05,1000).astype(np.float32); bias=np.zeros(1,np.float32)
    params=[k,c,w,bias];m=[np.zeros_like(x) for x in params];v=[np.zeros_like(x) for x in params]; it=0
    for e in range(epochs):
        idx=rng.permutation(len(y))
        for i in range(0,len(y),96):
            ii=idx[i:i+96];x=p[ii];z=x@k+c;f=np.maximum(z,0).reshape(len(ii),-1)
            dz=(expit(f@w+bias)-y[ii])/len(ii); dz=dz.astype(np.float32)
            back=(dz[:,None]*w[None,:]).reshape(z.shape)*(z>0)
            grads=[x.reshape(-1,9).T@back.reshape(-1,10)+.0005*k,back.sum((0,1)),f.T@dz+.0005*w,np.asarray([dz.sum()])]
            it+=1
            for j,(p1,g) in enumerate(zip(params,grads)):
                m[j]=.9*m[j]+.1*g;v[j]=.999*v[j]+.001*g*g
                p1-=.0023*(m[j]/(1-.9**it))/(np.sqrt(v[j]/(1-.999**it))+1e-7)
    return params
def score(p,params):
    k,c,w,b=params;return np.maximum(p@k+c,0).reshape(len(p),-1)@w+b
def controls(im):
    rng=np.random.default_rng(SEED+90)
    return np.stack([rng.permutation(a.ravel()).reshape(D,D) for a in im])
def stats(y,s,threshold):
    y=np.asarray(y)
    return dict(ap=float(average_precision_score(y,s)),roc=float(roc_auc_score(y,s)),
                sensitivity=float(np.mean(s[y==1]>=threshold)),fpr=float(np.mean(s[y==0]>=threshold)))
def main(quick=False):
    sizes=[32,16,24] if quick else [210,70,160]
    sets=[parents(n,SEED+i+1) for i,n in enumerate(sizes)]
    tx,ty=sets[0];vx,vy=sets[1];ex,ey=sets[2]
    rng=np.random.default_rng(SEED+20)
    pt=patches(preprocess(tx))
    # Same train images and counts, mixed training samples one seeded JPEG level per image.
    levels=rng.integers(0,len(QUAL),len(tx));mix=tx.copy()
    for i,q in enumerate(QUAL):
        if i:mix[levels==i]=variant(tx[levels==i],q)[0]
    models=[fit(pt,ty,SEED+21,5 if quick else 36),
            fit(patches(preprocess(mix)),ty,SEED+21,5 if quick else 36)]
    for name,m in zip(['clean','mixed'],models):
        np.savez(ROOT/f'cnn_{name}.npz',kernel=m[0],conv_bias=m[1],head=m[2],bias=m[3])
    def predictions(im):
        x=preprocess(im);p=patches(x)
        return np.stack([simple(x)]+[score(p,m) for m in models])
    vp=predictions(vx)
    lock=np.quantile(vp[:,vy==0],.9,axis=1,method='higher')
    raw=predictions(ex)
    bidx=np.random.default_rng(SEED+30).integers(0,sizes[-1],(50 if quick else 300,sizes[-1]))
    nper=2*len(CONTRAST)
    sampled=(bidx[:,:,None]*nper+np.arange(nper)).reshape(len(bidx),-1)
    rows=[]; names=['template','clean_cnn','mixed_cnn']
    for j,q in enumerate(QUAL+['shuffle']):
        if q=='shuffle': ds,b=controls(ex),np.full(len(ex),8.)
        else:ds,b=variant(ex,q)
        sp=predictions(ds)
        dat=dict(setting='raw' if q is None else q,entropy=float(entropy(ds).mean()),bpp=float(b.mean()),detectors={})
        if q=='shuffle': assert np.array_equal(entropy(ex),entropy(ds))
        for i,name in enumerate(names):
            p=stats(ey,sp[i],lock[i])
            p['contrast']=[stats(np.r_[ey[k::nper],ey[k+1::nper]],np.r_[sp[i,k::nper],sp[i,k+1::nper]],lock[i]) for k in range(0,nper,2)]
            pairs=np.array([(average_precision_score(ey[t],sp[i,t]),average_precision_score(ey[t],sp[i,t])-average_precision_score(ey[t],raw[i,t]),roc_auc_score(ey[t],sp[i,t])-roc_auc_score(ey[t],raw[i,t])) for t in sampled])
            p['ap_ci']=np.quantile(pairs[:,0],[.025,.975]).tolist()
            p['delta_ap_ci']=np.quantile(pairs[:,1],[.025,.975]).tolist()
            p['delta_roc_ci']=np.quantile(pairs[:,2],[.025,.975]).tolist()
            dat['detectors'][name]=p
        rows.append(dat)
    out={'seed':SEED,'split_parents':sizes,'contrast':CONTRAST,'validation_thresholds':dict(zip(names,map(float,lock))),
         'versions':{'numpy':np.__version__,'pillow':PIL.__version__,'libjpeg':features.version_codec('jpg'),'scikit-learn':skversion},'results':rows}
    (ROOT/'results.json').write_text(json.dumps(out,indent=2)+'\n')
    figures(rows)
def figures(rows):
    plt.rcParams.update({'figure.facecolor':'#f6f1e5','axes.facecolor':'#f6f1e5','font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    x=np.arange(7); tick=['Raw','95','75','50','30','10','Shuffle']
    f,a=plt.subplots(figsize=(8.6,4.8),layout='constrained')
    for key,label,col in [('template','Template','#11594b'),('clean_cnn','Clean CNN','#9b4632'),('mixed_cnn','Mixed CNN','#5e4a85')]:
        y=np.array([r['detectors'][key]['ap'] for r in rows]);err=np.array([r['detectors'][key]['ap_ci'] for r in rows]).T
        bars=np.maximum(0,np.vstack([y-err[0],err[1]-y])); a.errorbar(x[:6],y[:6],yerr=bars[:,:6],label=label,fmt='o-',capsize=3,color=col); a.errorbar(x[6:],y[6:],yerr=bars[:,6:],fmt='o',capsize=3,color=col)
    a.axhline(.5,color='#57534a',ls=':',label='Class prevalence');a.set(xticks=x,xticklabels=tick,ylim=(.39,1.0),ylabel='Average precision',xlabel='JPEG quality · Raw and Shuffle are controls',title='Low JPEG quality erodes detection of faint rings')
    a.legend(frameon=False,ncol=2);a.grid(axis='y',alpha=.2);f.savefig(ROOT/'detectability.png',dpi=145);plt.close(f)
    f,axes=plt.subplots(2,1,figsize=(8.6,5.7),sharex=True,layout='constrained')
    for a,field,label,col in zip(axes,['entropy','bpp'],['Histogram entropy (bits/pixel)','Encoded size (bits/pixel)'],['#11594b','#9b4632']):
        a.bar(x,[r[field] for r in rows],color=[col]*6+['#7b7466'],width=.65);a.set_ylabel(label);a.grid(axis='y',alpha=.2)
    axes[0].set_title('Pixel-value entropy and file size describe different things');axes[-1].set(xticks=x,xticklabels=tick,xlabel='JPEG quality · Raw and Shuffle count only the pixel payload')
    f.savefig(ROOT/'entropy-size.png',dpi=145);plt.close(f)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--quick',action='store_true');main(p.parse_args().quick)
