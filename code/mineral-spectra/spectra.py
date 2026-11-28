"""Grouped USGS laboratory mineral spectra, fixed test split and band controls."""
import csv,hashlib,io,json,os,re,zipfile
from pathlib import Path
from collections import Counter,defaultdict
os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
os.environ.setdefault("MPLCONFIGDIR","/tmp/mineral-plot")
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view as window
from scipy.stats import binomtest
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import f1_score,confusion_matrix
ROOT=Path(__file__).resolve().parent
LABELS=("Hematite","Jarosite","Kaolinite","Muscovite","Olivine")
GRID=np.arange(450.,2451.,10.)
P=np.polynomial.legendre.legvander(np.linspace(-1,1,GRID.size),2)
SEED=2811
HASH={"usgs_minerals.fda":"1788a726b1977ce506ab498c140810f59b63b57cf6c12e6e14ac3c5dcbaa43ce","usgs_splib07a_records.json":"f908600e8c7a91d3c2be2922565ff093068a77d72c5ca4acb6a289a1be911aa9"}
def load():
    if not any((ROOT/'data'/f).exists() for f in HASH):
        f=ROOT/'data/selected_snapshot.npz'
        assert hashlib.sha256(f.read_bytes()).hexdigest()=="48726594b97a25836cda29a02a5629e693b2a8d9a984a52ace34a6653675f76f"
        z=np.load(f,allow_pickle=False)
        m=json.loads(z['metadata'].item()); x=z['spectra']
        assert x.shape==(79,201) and np.isfinite(x).all()
        return [r|{'x':y} for r,y in zip(m,x)],json.loads(z['audit'].item())
    for f,h in HASH.items(): assert hashlib.sha256((ROOT/'data'/f).read_bytes()).hexdigest()==h
    m=json.loads((ROOT/'data/usgs_splib07a_records.json').read_text()); rows=[]; audit={}
    with zipfile.ZipFile(ROOT/'data/usgs_minerals.fda') as z:
      for cohort in ('beck','asdf'):
        f=np.load(io.BytesIO(z.read(cohort+'.fdr')),allow_pickle=False)
        head=json.loads(f['header_json'].tobytes()); w=f['wav']
        assert np.isfinite(w).all() and (np.diff(w)>0).all() and w[0]<=GRID[0]<GRID[-1]<=w[-1]
        k=np.arange(-int(f['M']),int(f['M'])+1)
        t=np.interp(GRID,w,np.arange(len(w)))+int(f['pad'])
        basis=np.exp(2j*np.pi/int(f['n_work'])*np.outer(t,k))
        counts=Counter()
        for j,name in enumerate(head['sample names']):
            hit=re.match(r"^splib07b_("+'|'.join(LABELS)+r")(?:-[^_]+)?_([^_]+)_",name)
            if not hit: continue
            counts['matched']+=1
            code=re.match(r'([A-Z]+-?\d+)',hit[2],re.I)
            if not code: counts['no_accession']+=1;continue
            if not f['valid'][j]: counts['invalid']+=1;continue
            v=f['data'][j].astype(float)
            x=np.real((v[:,0]+1j*v[:,1]) @ basis.T)*float(head['fourier coeff scale'])/32767
            if not np.isfinite(x).all(): counts['invalid']+=1;continue
            counts['kept']+=1
            group=code[1].upper()
            rows.append(dict(name=name,label=hit[1],instrument=cohort,accession=group,specimen=group,
                             url=m['url'].replace('{page}',m['pages'][name]),x=x))
        audit[cohort]={'archive_rows':len(head['sample names']),'matched':counts['matched'],'kept':counts['kept'],
                       'invalid':counts['invalid'],'no_accession':counts['no_accession'],'nm':[float(w[0]),float(w[-1])]}
    by_hash={}; links={}
    def canon(g):
        while g in links:g=links[g]
        return g
    for r in rows:
        key=np.round(r['x'],8).tobytes()
        if key in by_hash:
            s=by_hash[key]
            assert s['label']==r['label']
            a,b=sorted((canon(s['specimen']),canon(r['specimen'])))
            if a!=b:links[b]=a
        else:by_hash[key]=r
    for r in rows:r['specimen']=canon(r['specimen'])
    return rows,audit
def table(rows,instr):
    grouped=defaultdict(list)
    for r in rows:
        if r['instrument']==instr:grouped[r['specimen']].append(r)
    out=[]
    for g,rs in sorted(grouped.items()):
        assert len({r['label'] for r in rs})==1
        out.append((g,LABELS.index(rs[0]['label']),np.median([r['x'] for r in rs],axis=0)))
    return out
def split(rows):
    train=[];test=[]
    for k in range(len(LABELS)):
        tab=[r for r in rows if r[1]==k]
        p=np.random.default_rng(SEED+k).permutation(len(tab))
        n=max(2,int(np.ceil(.33*len(tab))))
        test.extend(tab[j] for j in p[:n]);train.extend(tab[j] for j in p[n:])
    assert ids(train).isdisjoint(ids(test))
    return train,test
def ids(tab):return {r[0] for r in tab}
def xy(tab):return np.array([r[2] for r in tab]),np.array([r[1] for r in tab])
def broad(x):return np.linalg.lstsq(P,x.T,rcond=None)[0].T
def detrend(x,Q=P):return x-(Q @ np.linalg.lstsq(Q,x.T,rcond=None)[0]).T
def fit(x,y):return make_pipeline(StandardScaler(),LogisticRegression(C=.5,max_iter=2000)).fit(x,y)
def f1(t,p):return float(f1_score(t,p,average='macro',labels=range(len(LABELS)),zero_division=0))
def patches(U,k):return window(np.pad(U,((0,0),(k//2,k//2))),k,axis=1)
def cnn(x,y):
    mu=x.mean(0);sd=float(x.std());A=patches((x-mu)/sd,7)
    rng=np.random.default_rng(SEED);D=np.zeros((x.shape[1],8))
    for i,j in enumerate(np.array_split(np.arange(x.shape[1]),8)):D[j,i]=1/len(j)
    K=rng.normal(0,.3,(7,12)); C=np.zeros(12); W=rng.normal(0,.06,(96,5)); B=np.zeros(5)
    params=[K,C,W,B];m=[np.zeros_like(p) for p in params];v=[a.copy() for a in m]
    w=np.array([1/Counter(y)[c] for c in y]);w/=w.sum()
    for step in range(1,251):
        H=A@K+C; Z=(D.T@H.clip(0)).reshape(len(y),-1)
        prob=Z@W+B; prob=np.exp(prob-prob.max(1,keepdims=True));prob/=prob.sum(1,keepdims=True)
        prob[np.arange(len(y)),y]-=1;prob*=w[:,None]
        dH=(D@(prob@W.T).reshape(len(y),8,12))*(H>0)
        G=[np.einsum('nsi,nsj->ij',A,dH)+.001*K,dH.sum((0,1)),Z.T@prob+.001*W,prob.sum(0)]
        for i,(p,g) in enumerate(zip(params,G)):
            m[i]=.9*m[i]+.1*g;v[i]=.999*v[i]+.001*g*g
            p-=.012*(m[i]/(1-.9**step))/(np.sqrt(v[i]/(1-.999**step))+1e-8)
    return dict(K=K,c=C,W=W,b=B,D=D,mu=mu,scale=sd)
def predict(x,a):
    U=patches((x-a['mu'])/a['scale'],7)
    return ((a['D'].T@(U@a['K']+a['c']).clip(0)).reshape(len(x),-1)@a['W']+a['b']).argmax(1)
def mask_sets(mi):
    blocks=np.arange(200).reshape(-1,5)
    ranked=sorted(range(len(blocks)),key=lambda i:(-float(mi[blocks[i]].mean()),i))
    chosen=sorted(ranked[:4]);rng=np.random.default_rng(SEED+50)
    scattered=[np.sort(blocks[rng.choice(40,4,replace=False)].ravel()) for _ in range(40)]
    contiguous=[blocks[j:j+4].ravel() for j in rng.choice(37,26,replace=False)]
    return blocks[chosen],scattered,contiguous
def run():
    out=ROOT/'results';out.mkdir(exist_ok=True)
    rows,audit=load(); allb=table(rows,'beck');train,test=split(allb)
    Asd=[r for r in table(rows,'asdf') if r[0] not in ids(train)]
    A,y=xy(train);B,t=xy(test);R,S=detrend(A),detrend(B)
    net=cnn(R,y);np.savez(out/'cnn_weights.npz',**net,wavelength_nm=GRID,labels=np.array(LABELS))
    guesses={'shape_lr':fit(broad(A),y).predict(broad(B)),'all_residual_lr':fit(R,y).predict(S),'all_residual_cnn':predict(S,net)}
    scores={k:f1(t,p) for k,p in guesses.items()}
    accuracy={}
    for k,p in guesses.items():
      n=int((t==p).sum());ci=binomtest(n,len(t)).proportion_ci(method='exact')
      accuracy[k]={'correct':n,'n':len(t),'interval':[ci.low,ci.high]}
    mi=mutual_info_classif(R,y,n_neighbors=3,random_state=SEED);sel,scat,cont=mask_sets(mi);best=sel.ravel()
    mu=R.mean(0)
    def keep(i):
        a=np.tile(mu,(len(S),1));a[:,i]=S[:,i];return f1(t,predict(a,net))
    def retrain(i):return f1(t,fit(detrend(A[:,i],P[i]),y).predict(detrend(B[:,i],P[i])))
    def trials(fn):return {'mi':fn(best),'random':[fn(i) for i in scat],'contiguous':[fn(i) for i in cont]}
    e,j=xy(Asd);p=predict(detrend(e),net)
    family={'GDS98','GDS99','GDS100','GDS101'}
    u,v=xy([r for r in train if r[0] not in family]);g,h=xy([r for r in allb if r[0] in family])
    cohort=fit(detrend(u),v).predict(detrend(g))
    group_counts=lambda a:dict(Counter(LABELS[r[1]] for r in a))
    split_map={k:[r[0] for r in a] for k,a in [('train',train),('test',test),('ASD_screen',Asd)]}
    j=dict(labels=LABELS,audit=audit,counts={k:group_counts(a) for k,a in [('train',train),('test',test)]},
       split=split_map,winner_band_nm=GRID[sel].astype(int).tolist(),full_scores=scores,accuracy_exact95=accuracy,
       frozen_cnn_keep=trials(keep),retrain_selected_only_lr=trials(retrain),
       ASD_screen={'counts':group_counts(Asd),'correct':int((p==j).sum()),'overlap_with_Beck_test':sorted(ids(Asd)&ids(test)),'actual':j.tolist(),'predicted':p.tolist()},
       synthetic_series_lr_screen={'correct':int((cohort==h).sum()),'n':int(len(h)),'train_n':len(u)})
    (out/'metrics.json').write_text(json.dumps(j,indent=2)+'\n')
    with (out/'provenance.csv').open('w',newline='') as fp:
      cols=['name','label','instrument','accession','specimen','url','split'];wr=csv.DictWriter(fp,cols);wr.writeheader()
      for r in rows:
        part=next((part for part,gr in split_map.items() if r['specimen'] in gr and (part=='ASD_screen')==(r['instrument']=='asdf')),'not_evaluated')
        wr.writerow({k:r[k] for k in cols[:-1]}|{'split':part})
    with (out/'predictions.csv').open('w',newline='') as fp:
      wr=csv.writer(fp);wr.writerow(['specimen','truth',*guesses]);wr.writerows([[r[0],LABELS[lab],*[LABELS[a[i]] for a in guesses.values()]] for i,(r,lab) in enumerate(zip(test,t))])
    draw(A,y,j,t,guesses['all_residual_cnn'],out)
    print(json.dumps({'full_scores':scores,'group_counts':j['counts'],'width_nm':j['winner_band_nm']},indent=2))
def draw(A,y,j,t,p,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'svg.hashsalt':'mineral-nov28','font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    def save(fig,name):fig.tight_layout();fig.savefig(out/(name+'.svg'),metadata={'Date':None});plt.close(fig)
    fig,ax=plt.subplots(figsize=(8.5,4.4))
    for k,lab in enumerate(LABELS):ax.plot(GRID,np.median(A[y==k],axis=0),label=lab,lw=2)
    for i,b in enumerate(j['winner_band_nm']):ax.axvspan(b[0]-5,b[-1]+5,color='#d8a945',alpha=.24,label='Selected block' if i==0 else None)
    ax.set(xlabel='Wavelength (nm)',ylabel='Reconstructed reflectance',title='Median training spectra and MI-selected blocks');ax.legend(ncols=3);save(fig,'spectra')
    fig,axs=plt.subplots(1,2,figsize=(9,4.3),sharey=True)
    for ax,key,title in zip(axs,('frozen_cnn_keep','retrain_selected_only_lr'),('Frozen CNN · keep only','Retrained logistic · bands only')):
        s=j[key];ax.boxplot([s['random'],s['contiguous']],widths=.45,showfliers=False)
        ax.scatter([1,2],[s['mi']]*2,color='#a73753',marker='D',label='MI selection',zorder=3)
        ax.set(xticks=[1,2],xticklabels=['Random blocks','Single span'],ylim=(0,1.03),title=title);ax.legend(loc='lower right')
    axs[0].set_ylabel('Held-out specimen macro-F1');save(fig,'masking')
    fig,ax=plt.subplots(figsize=(5.55,4.85));c=confusion_matrix(t,p,labels=range(5));ax.imshow(c,cmap='Purples')
    for i,k in np.ndindex(c.shape):ax.text(k,i,str(c[i,k]),ha='center',va='center',color='white' if c[i,k]>3 else '#202037')
    ax.set(xticks=range(5),xticklabels=LABELS,yticks=range(5),yticklabels=LABELS,xlabel='Predicted',ylabel='Reference',title='All-band CNN on held Beckman specimens');ax.tick_params(axis='x',labelrotation=28);save(fig,'confusion')
if __name__=='__main__':run()
