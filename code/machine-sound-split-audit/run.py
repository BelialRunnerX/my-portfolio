"""Reproducible synthetic acoustic split audit; no external audio."""
import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/portfolio-audio-mpl")
import argparse,csv,json,platform,warnings
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy
from scipy.signal import stft
import sklearn
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.exceptions import ConvergenceWarning
warnings.filterwarnings("ignore",category=ConvergenceWarning)
FS=4096; WIN=2048; NW=12; UNITS=48; SESSIONS=4
OUT=Path(__file__).resolve().parent
SEED=4125

def generate(seed, fault=True, stress=True):
    rng=np.random.default_rng(seed)
    t=np.arange(WIN*NW)/FS
    rows=[]; spec=[]; scal=[]
    for unit in range(UNITS):
        unit_f=int(rng.integers(45,115))
        unit_tones=rng.choice(np.arange(160,850,7),4,replace=False)
        labels=recording_labels(seed,unit)
        for sess,y in enumerate(labels):
            parent=unit*SESSIONS+sess
            drift=rng.uniform(-8,8); elapsed=t+rng.uniform(0,.2)
            phase=rng.uniform(0,2*np.pi,18)
            speed=unit_f+drift+1.7*np.sin(2*np.pi*.18*elapsed)
            theta=2*np.pi*np.cumsum(speed)/FS
            amp=rng.uniform(.14,.34)
            x=sum(amp/k*np.sin(k*theta+phase[k]) for k in range(1,8))
            for j,f in enumerate(unit_tones):
                x+=.032*np.sin(2*np.pi*f*t+phase[j+8])
            # Session-specific resonance/mic placement: strong arbitrary fingerprint.
            for j,f in enumerate(rng.choice(np.arange(140,1850,5),6,replace=False)):
                x+=rng.uniform(.045,.12)*np.sin(2*np.pi*f*t+phase[j+12])
            # Benign look-alike intermittent tapping is independent of fault.
            for onset in rng.uniform(0,t[-1],rng.integers(2,8)):
                dt=np.maximum(t-onset,0)
                x+=.10*(t>=onset)*np.exp(-dt/.012)*np.sin(2*np.pi*1050*dt)
            fault_freq=rng.uniform(690,1040)
            weak=(unit>=36 and stress)
            if y:
                frng=np.random.default_rng(seed+10000+parent)
                scale=(.66 if weak else 1) if fault else 0
                # Short ringdowns phase-locked to a slow repetitive mechanical cycle.
                for onset in np.arange(frng.uniform(0,.055),t[-1],1/frng.uniform(16,23)):
                    dt=np.maximum(t-onset,0)
                    x+=frng.uniform(.032,.076)*scale*(t>=onset)*np.exp(-dt/.005)*np.sin(2*np.pi*fault_freq*dt)
            noise=rng.normal(0,1,len(t)); mix=rng.uniform(.045,.095)
            if weak: mix*=1.52
            # Draw a separate room/background noise track once and reuse it.
            # Two SNR remixes share this foreground and noise; never split them independently.
            for nw in range(NW):
                sl=slice(nw*WIN,(nw+1)*WIN)
                for variant,gain in enumerate((.78,1.30)):
                    w=x[sl]+gain*mix*noise[sl]
                    f,_,z=stft(w,FS,nperseg=256,noverlap=128,boundary=None,padded=False)
                    power=abs(z)**2+1e-9
                    avg=power.mean(axis=1)
                    def band(lo,hi):
                        return avg[(f>=lo)&(f<hi)].sum()/avg.sum()
                    scal.append([np.std(w),np.quantile(abs(w),.985)/(np.std(w)+1e-8),*(band(lo,hi) for lo,hi in [(0,160),(160,500),(500,700),(700,1050),(1050,1450),(1450,2049)]),np.std(power[(f>=700)&(f<1050)].sum(axis=0))/(avg.sum()+1e-8)])
                    # Local time/frequency pooling produces a compact log-spectrogram.
                    spec.append(np.log(power[1:129].reshape(64,2,5,3).mean(axis=(1,3))).ravel())
                    rows.append((unit,parent,nw,variant,int(y)))
    return np.array(rows),np.array(scal),np.array(spec)

def recording_labels(seed,unit):
    return np.random.default_rng(seed+7000+unit).permutation([0,0,1,1])

def assignments(seed):
    # Define recording/unit assignments independently, before waveform creation.
    r=np.random.default_rng(seed+2)
    plan={}
    for unit in range(UNITS):
        lab=recording_labels(seed,unit)
        for y in (0,1):
            tr,held=r.permutation(np.flatnonzero(lab==y))
            plan[unit*4+int(tr)]=0
            plan[unit*4+int(held)]=1+((unit+y)%2)
    return plan

def split(rows, seed, design, plan):
    u,p,w,v,y=rows.T
    if design=="recording":
        sid=np.array([plan[int(k)] for k in p])
    elif design=="unit":
        sid=np.where(u<24,0,np.where(u<36,1,2))
    else:
        rng=np.random.default_rng(seed+3)
        # Closest analogue to a random window split without exact remix-twin leakage.
        # Each isolated 0.5s time offset (both variants) receives one assignment.
        perms=np.stack([rng.permutation(NW) for _ in range(UNITS*SESSIONS)])
        rank=perms[p,w]
        sid=(rank>=6).astype(int)+(rank>=9).astype(int)
    return [np.flatnonzero(sid==i) for i in range(3)]

def scores(y,prob,threshold):
    pred=prob>=threshold
    return [average_precision_score(y,prob),roc_auc_score(y,prob),float(pred[y==0].mean()),float(pred[y==1].mean())]

def boot(y,prob,unit,thr,seed,n=240):
    rng=np.random.default_rng(seed)
    g=np.unique(unit)
    where=[np.flatnonzero(unit==k) for k in g]
    stats=[]
    for _ in range(n):
        choose=np.concatenate([where[i] for i in rng.integers(0,len(g),len(g))])
        if len(np.unique(y[choose]))==2: stats.append(scores(y[choose],prob[choose],thr))
    return np.quantile(stats,[.025,.975],axis=0).T.tolist()

def run(seed,fault=True,stress=True,models=False):
    plan=assignments(seed)
    rows,scal,spec=generate(seed,fault,stress)
    u,p,w,v,y=rows.T
    out=[]
    for d in ("window","recording","unit"):
        train,val,test=split(rows,seed,d,plan)
        parent_overlap=len(set(p[train])&set(p[test]))
        unit_overlap=len(set(u[train])&set(u[test]))
        for i,j in ((train,val),(train,test),(val,test)):
            assert not set(zip(p[i],w[i]))&set(zip(p[j],w[j]))
            if d!="window": assert not set(p[i])&set(p[j])
            if d=="unit": assert not set(u[i])&set(u[j])
        assert [len(x) for x in (train,val,test)]==[2304,1152,1152]
        for model,X in (("scalar",scal),("spectrogram",spec)):
            est=LogisticRegression(C=.6,max_iter=200) if model=="scalar" else MLPClassifier(hidden_layer_sizes=(24,),alpha=.012,max_iter=74,batch_size=96,random_state=seed,learning_rate_init=.0015)
            pipe=make_pipeline(StandardScaler(),est).fit(X[train],y[train])
            vp=pipe.predict_proba(X[val])[:,1]
            # Strictly exceed validation's empirical 90th percentile of negatives.
            thr=float(np.nextafter(np.quantile(vp[y[val]==0],.90,method="higher"),np.inf))
            tp=pipe.predict_proba(X[test])[:,1]
            if models and d=="unit":
                scale,clf=pipe.steps[0][1],pipe.steps[1][1]
                params=dict(mean=scale.mean_,scale=scale.scale_,threshold=thr)
                if model=="scalar": params.update(W=clf.coef_,b=clf.intercept_)
                else: params.update(W0=clf.coefs_[0],W1=clf.coefs_[1],b0=clf.intercepts_[0],b1=clf.intercepts_[1])
                np.savez_compressed(OUT/f"model-{model}.npz",**params)
            out.append(dict(split=d,model=model,scores=scores(y[test],tp,thr),ci=boot(y[test],tp,u[test],thr,seed+5),threshold=thr,test_positive=int(y[test].sum()),train_positive=int(y[train].sum()),validation_positive=int(y[val].sum()),parents_train_test_overlap=parent_overlap,units_train_test_overlap=unit_overlap,units_test=len(np.unique(u[test])),parents_test=len(np.unique(p[test])),validation_false_alarm=float((vp[y[val]==0]>=thr).mean())))
    return out

def plot(rows, controls):
    plt.rcParams.update({"font.size":11,"axes.spines.top":False,"axes.spines.right":False,"figure.facecolor":"#f7faf8","axes.facecolor":"#f7faf8","svg.fonttype":"none"})
    labels=["Random windows","Held-out recordings","Unseen units"]
    fig,ax=plt.subplots(figsize=(8,4.3),layout="constrained")
    for k,(model,color) in enumerate([("scalar","#607985"),("spectrogram","#11715f")]):
        rs=[r for r in rows if r["model"]==model]
        xs=np.arange(3)+(.12 if k else -.12)
        ys=[r["scores"][0] for r in rs]; ci=[r["ci"][0] for r in rs]
        ax.errorbar(xs,ys,yerr=np.maximum(0,np.array([[v-lo for v,(lo,hi) in zip(ys,ci)],[hi-v for v,(lo,hi) in zip(ys,ci)]])),fmt="o",lw=2,color=color,label=model.capitalize(),capsize=4)
    ax.axhline(.5,linestyle="--",color="#777",linewidth=.9,label="50% reference")
    ax.set(xticks=range(3),xticklabels=labels,ylim=(.15,1.04),ylabel="Average precision",title="A stricter split changes what ‘good’ means")
    ax.legend(loc="lower left",frameon=False,ncol=3);fig.savefig(OUT/"split-ap.svg");plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(9,4.15),layout="constrained")
    r=[i for i in rows if i["model"]=="spectrogram"]
    for j,(key,color) in enumerate([("False alarm","#a24832"),("Fault recall","#11715f")]):
        axs[0].bar(np.arange(3)+(j-.5)*.30,[x["scores"][2+j] for x in r],width=.30,label=key,color=color)
    axs[0].axhline(.1,ls="--",lw=.9,color="#777")
    axs[0].set(xticks=range(3),xticklabels=["Window","Recording","Unit"],ylim=(0,1.02),title="Threshold transferred from validation",ylabel="Share of windows");axs[0].legend(frameon=False)
    for j,(name,color) in enumerate([("Fault injected","#11715f"),("No injected fault","#8b5b81"),("Same SNR regime","#607985")]):
        group=[r, [i for i in controls["null"] if i["model"]=="spectrogram"],[i for i in controls["no_stress"] if i["model"]=="spectrogram"]][j]
        axs[1].bar(np.arange(3)+(j-1)*.24,[i["scores"][0] for i in group],width=.24,label=name,color=color)
    axs[1].axhline(.5,ls="--",lw=.9,color="#777")
    axs[1].set(xticks=range(3),xticklabels=["Window","Recording","Unit"],ylim=(0,1.07),title="Controls change the interpretation",ylabel="Average precision");axs[1].legend(frameon=False,fontsize=9)
    fig.savefig(OUT/"controls.svg");plt.close(fig)

if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--seed",type=int,default=SEED);args=ap.parse_args()
    result=run(args.seed,models=True); controls={"null":run(args.seed,fault=False),"no_stress":run(args.seed,stress=False),"alternate_seed":run(args.seed+97)}
    evidence={"seed":args.seed,"stack":dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__), "metric_order":["AP","AUROC","false_alarm","fault_recall"],"main":result,"controls":controls}
    (OUT/"metrics.json").write_text(json.dumps(evidence,indent=2)+"\n")
    with (OUT/"metrics.csv").open("w",newline="") as f:
        wr=csv.writer(f);wr.writerow(["condition","split","model",*evidence["metric_order"],"test_positive","test_n","unit_count","parent_count","train_test_parent_overlap","train_test_unit_overlap"])
        for cond,rs in [("main",result),*controls.items()]:
            for r in rs: wr.writerow([cond,r["split"],r["model"],*r["scores"],r["test_positive"],1152,r["units_test"],r["parents_test"],r["parents_train_test_overlap"],r["units_train_test_overlap"]])
    plot(result,controls)
