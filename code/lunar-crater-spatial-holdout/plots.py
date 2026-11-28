"""Render publication figures from the machine-readable report."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

COLORS=['#17665c','#9e4423']
LABELS=['Ring template','Small CNN']


def plot(report,out):
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
                         'axes.spines.right':False,'axes.labelcolor':'#22313d',
                         'figure.facecolor':'#f7f9fa','axes.facecolor':'#f7f9fa'})
    out.mkdir(parents=True,exist_ok=True)
    fig,(ax,bx)=plt.subplots(1,2,figsize=(10,4.4),layout='constrained',gridspec_kw={'width_ratios':[1.15,1]})
    fig.suptitle('Crater candidates on unseen synthetic regions',fontsize=16,fontweight='bold')
    for i,(part,name) in enumerate([('test','Same-generator test'),('shift','Compound shift')]):
        d=report['splits'][part]
        ci=d['percentile_95_region_bootstrap']
        ax.text(.49,i-.30,f'{name} · {d["parents"]} regions',fontweight='bold')
        for j,m in enumerate(('ring','cnn')):
            y=i+j*.24
            v=d['balanced_accuracy'][m]
            a,b=ci[m]
            ax.errorbar(v,y,xerr=[[v-a],[b-v]],fmt='o',color=COLORS[j],capsize=4,
                        label=LABELS[j] if i==0 else None)
            ax.text(.77,y,f'{v:.1%}',va='center',color=COLORS[j],fontweight='bold')
        v=d['cnn_minus_ring']
        a,b=ci['cnn_minus_ring']
        bx.errorbar(100*v,i,xerr=[[100*(v-a)],[100*(b-v)]],fmt='D',color='#405573',capsize=4)
        for row in d['region_metrics']:
            bx.plot(100*(row['cnn']-row['ring']),i+.2,'.',color='#405573',alpha=.43)
    ax.axvline(.5,color='#747e84',ls='--',lw=1)
    ax.set(yticks=[],xlim=[.48,.84],ylim=[1.63,-.55],xlabel='Balanced accuracy',xticks=[.5,.6,.7,.8])
    ax.set_xticklabels(['50%','60%','70%','80%'])
    ax.legend(loc='lower center',ncols=2,frameon=False)
    bx.axvline(0,color='#747e84',ls='--',lw=1)
    bx.set(yticks=[0,1],yticklabels=['Test','Shift'],ylim=[1.63,-.55],xlim=[-27,27],
           xlabel='CNN minus ring (percentage points)',title='Paired differences')
    bx.text(.5,.04,'Faint dots = individual region differences',transform=bx.transAxes,ha='center',fontsize=8)
    fig.supxlabel('Error bars: 95% percentile bootstrap resampling entire regions',fontsize=9)
    fig.savefig(out/'01_spatial_holdout.png',dpi=160)
    plt.close(fig)

    fig,ax=plt.subplots(2,2,figsize=(10,7),layout='constrained',sharex=True)
    fig.suptitle('Where the models disagree',fontsize=16,fontweight='bold')
    for i,(part,name) in enumerate([('test','Test'),('shift','Shift')]):
        for j,(measure,kinds) in enumerate([
            ('Crater misses',['size=small','size=medium','size=large','terrain=rough','terrain=smooth','sun_band=low','sun_band=high']),
            ('False alarms',['kind=plain','kind=pit','kind=ridge','kind=albedo-ring','kind=scar','sun_band=low','sun_band=high'])]):
            a=ax[i,j]
            rows={s['slice']:s for s in report['splits'][part]['slices']}
            a.set(yticks=np.arange(len(kinds)),xlim=(0,.79),title=f'{name} · {measure}')
            a.set_yticklabels([f"{k.split('=')[1]} (n={rows[k]['positive' if j==0 else 'negative']})" for k in kinds])
            a.invert_yaxis()
            for kk,m in enumerate(('ring','cnn')):
                rates=[rows[k][m]['fn' if j==0 else 'fp']/rows[k]['positive' if j==0 else 'negative'] for k in kinds]
                a.barh(np.arange(len(kinds))+(kk-.5)*.32,rates,height=.29,
                       color=COLORS[kk],label=LABELS[kk],zorder=3)
            a.set_xticks([0,.2,.4,.6],['0%','20%','40%','60%'])
            a.grid(axis='x',alpha=.22,zorder=0)
    ax[0,1].legend(loc='upper right',frameon=False,fontsize=8)
    fig.supxlabel('Candidate-level descriptive rates; overlapping slices, not separate tests',fontsize=9)
    fig.savefig(out/'02_failure_slices.png',dpi=160)
    plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report',default='results/report.json')
    parser.add_argument('--out',default='figures')
    args=parser.parse_args()
    plot(json.loads(Path(args.report).read_text()),Path(args.out))
