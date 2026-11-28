import csv,json,math
from datetime import date,timedelta
from pathlib import Path
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent
W,H,REF,K,BUDGET=7,21,21,.35,8
LEVELS=(-.35,-.20,.20,.35)
GRIDS={'rolling':np.round(np.arange(.5,3.02,.10),5),'cusum':[1,2,3,4,5,6,8,10,12,16,20,24,30,36,45,60,90,120]}
def load():
    with (ROOT/'data/usgs-08170500.csv').open() as f: rows=list(csv.DictReader(f))
    assert all((r['monitoring_location_id'],r['parameter_code'],r['statistic_id'],r['unit_of_measure'])==('USGS-08170500','00060','00003','ft^3/s') for r in rows)
    by={date.fromisoformat(r['time']):r for r in rows}
    assert len(by)==len(rows)
    days=[min(by)+timedelta(days=i) for i in range((max(by)-min(by)).days+1)]
    q=np.array([float(by[d]['value']) if d in by and by[d]['approval_status']=='Approved' and by[d]['qualifier']=='' else np.nan for d in days])
    assert np.all(q[np.isfinite(q)]>0)
    return days,q
def residuals(days,q):
    p=np.array([2*np.pi*(d.timetuple().tm_yday-1)/date(d.year,12,31).timetuple().tm_yday for d in days])
    x=np.array([np.ones(len(days)),np.sin(p),np.cos(p),np.sin(2*p),np.cos(2*p)]).T
    log=np.log(q); tr=np.array([d.year<=2016 for d in days])&np.isfinite(log)
    xx=x[tr]; yy=log[tr]; b=np.linalg.lstsq(xx,yy,rcond=None)[0]
    for _ in range(6):
        r=yy-xx@b; mad=max(1e-8,1.4826*np.median(abs(r-np.median(r))))
        weight=np.sqrt(np.minimum(1,1.345*mad/np.maximum(abs(r),1e-8)))
        b=np.linalg.lstsq(xx*weight[:,None],yy*weight,rcond=None)[0]
    r=log-x@b; center=np.median(r[tr]); scale=1.4826*np.median(abs(r[tr]-center))
    assert scale>0
    return (r-center)/scale,b,center,scale
def detect(z,kind,h):
    pos=neg=0.; cooldown=0; buf=[]; alerts=np.zeros(len(z),np.int8)
    for i,v in enumerate(z):
        if cooldown: cooldown-=1; continue
        if not math.isfinite(v): buf.clear(); pos=neg=0.; continue
        v=max(-3.,min(3.,v)); buf.append(v)
        if len(buf)>W: buf.pop(0)
        pos=max(0.,pos+v-K); neg=max(0.,neg-v-K)
        if len(buf)<W: continue
        if kind=='rolling':
            s=sum(buf)/W
            hit=1 if s>=h else -1 if s<=-h else 0
        else: hit=(1 if pos>=neg else -1) if max(pos,neg)>=h else 0
        if hit: alerts[i]=hit; cooldown=REF; buf.clear(); pos=neg=0.
    return alerts
def rough(z,i):
    v=z[i-W:i]
    return float(np.median(abs(np.diff(v)))) if np.all(np.isfinite(v)) else np.nan
def score(z,a,b,scale,cutoff,kind,h):
    rows=[]
    for i in range(a+60,b-H+1,35):
        regime=rough(z,i)
        if not np.isfinite(regime) or not np.any(np.isfinite(z[i:i+H])): continue
        hist=z[a:i+H]; offset=i-a
        control=detect(hist,kind,h)
        for shift in LEVELS:
            seq=hist.copy(); seq[offset:]+=math.log1p(shift)/scale
            pert=detect(seq,kind,h); sign=1 if shift>0 else -1
            def delay(arr):
                h=np.flatnonzero(arr[offset:]==sign)
                return int(h[0]) if len(h) else H
            rows.append((i,shift,'rough' if regime>cutoff else 'quiet',delay(pert),delay(control)))
    return rows
def stats(rows):
    n=len(rows); hit=sum(x[3]<H for x in rows); null=sum(x[4]<H for x in rows)
    return dict(n=n,hits=hit,misses=n-hit,matched_null_hits=null,net_hit_rate=(hit-null)/n,restricted_mean_delay=float(np.mean([x[3] for x in rows])))
def main():
    days,q=load(); z,b,center,s=residuals(days,q)
    va=days.index(date(2017,1,1)); te=days.index(date(2021,1,1))
    cut=float(np.nanmedian([rough(z,i) for i in range(W,va)]))
    result=dict(archive_days=len(days),excluded=int(sum(~np.isfinite(q))),coefficients=b.tolist(),center=float(center),scale=float(s),rough_cutoff=cut,budget=BUDGET,methods={})
    evidence={}
    for kind,grid in GRIDS.items():
        cal=[]
        for h in grid:
            h=float(h); eligible=int(np.isfinite(z[va:te]).sum())
            alerts=int(np.count_nonzero(detect(z[va:te],kind,h)))
            cal.append(dict(threshold=h,alerts=alerts,rate=alerts*365.25/eligible,**stats(score(z,va,te,s,cut,kind,h))))
        best=min([v for v in cal if v['rate']<=BUDGET],key=lambda v:(-v['net_hit_rate'],v['restricted_mean_delay'],v['rate'],v['threshold']))
        h=best['threshold']; rows=score(z,te,len(days),s,cut,kind,h); evidence[kind]=rows
        alerts=detect(z[te:],kind,h); eligible=int(np.isfinite(z[te:]).sum())
        by_year={}
        for y in range(2021,2025):
            mask=np.array([d.year==y for d in days[te:]])
            by_year[y]={'alerts':int(np.count_nonzero(alerts[mask])),'eligible_days':int(np.isfinite(z[te:][mask]).sum())}
        result['methods'][kind]=dict(locked=best,calibration=cal,test=dict(eligible_days=eligible,alerts=int(np.count_nonzero(alerts)),rate=float(np.count_nonzero(alerts)*365.25/eligible),by_year=by_year,overall=stats(rows),by_shift={str(x):stats([y for y in rows if y[1]==x]) for x in LEVELS},by_roughness={r:stats([x for x in rows if x[2]==r]) for r in ('quiet','rough')}))
    a,b=evidence['rolling'],evidence['cusum']; assert [r[:3] for r in a]==[r[:3] for r in b]
    groups=defaultdict(list)
    net=lambda r:int(r[3]<H)-int(r[4]<H)
    for x,y in zip(a,b): groups[days[x[0]].year].append((net(y)-net(x),y[3]-x[3]))
    rng=np.random.default_rng(70500); years=sorted(groups); boot=[np.mean([x for y in ys for x in groups[y]],axis=0) for ys in rng.choice(years,(2000,len(years)))]
    result['paired_year_blocks']=dict(resamples=2000,year_effects={y:np.mean(groups[y],axis=0).tolist() for y in years},estimate=np.mean([r for vals in groups.values() for r in vals],axis=0).tolist(),percentiles=np.percentile(boot,[2.5,97.5],axis=0).tolist(),columns=['CUSUM minus rolling net hit rate','CUSUM minus rolling restricted mean delay days'])
    out=ROOT/'results'; out.mkdir(exist_ok=True)
    (out/'metrics.json').write_text(json.dumps(result,indent=2)+'\n')
    with (out/'trials.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['method','onset','shift_ratio','prior_roughness','injected_delay_or_21','matched_null_delay_or_21'])
        for kind,rows in evidence.items(): w.writerows((kind,str(days[i]),lev,reg,dl,nt) for i,lev,reg,dl,nt in rows)
    plot(days,q,result,out)
def plot(days,q,r,out):
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.18})
    fig,axs=plt.subplots(2,2,figsize=(12,7.4),layout='constrained')
    fig.suptitle('Detecting artificial step changes in river discharge',size=17,fontweight='bold')
    a,b,c,d=axs.ravel()
    a.plot(days,q,color='#126572',lw=.8); a.set_yscale('log');a.set_ylabel('Mean discharge (ft³/s, log axis)');a.set_title('A · USGS San Marcos River archive',loc='left')
    for y,lab,col in [(2010,'Fit','#398b80'),(2017,'Calibrate','#a45a14'),(2021,'Test','#68478c')]:
        a.axvline(date(y,1,1),ls='--',color=col,alpha=.75);a.text(date(y,5,1),.94,lab,transform=a.get_xaxis_transform(),color=col,va='top',weight='bold')
    names=['7-day rolling mean','Two-sided CUSUM']
    for j,((kind,m),col) in enumerate(zip(r['methods'].items(),['#126572','#ab502a'])):
        h=m['locked'];v=m['calibration']; name=names[j]
        b.scatter([z['rate'] for z in v],[100*z['net_hit_rate'] for z in v],s=14,color=col,alpha=.48,label=name)
        b.scatter(h['rate'],100*h['net_hit_rate'],s=85,marker='*',color=col,zorder=3)
        for i,lev in enumerate(LEVELS):
            dx=i+(j-.5)*.36; ss=m['test']['by_shift'][str(lev)]
            c.bar(dx,100*ss['hits']/ss['n'],width=.34,color=col,label=name if i==0 else None)
            c.plot(dx,100*ss['matched_null_hits']/ss['n'],marker='_',color='black',ms=12,mew=1.6)
        for i,reg in enumerate(('quiet','rough')):
            dx=i+(j-.5)*.36; ss=m['test']['by_roughness'][reg]; delay=ss['restricted_mean_delay']
            d.bar(dx,delay,width=.34,color=col);d.text(dx,delay+.38,f"{ss['hits']}/{ss['n']}",ha='center',fontsize=8)
    b.axvline(BUDGET,ls='--',color='#555');b.set_title('B · Calibration trade-off (stars = locked)',loc='left');b.set(xlabel='Archive alerts per eligible year',ylabel='Net hit rate (percentage points)');b.legend(fontsize=8)
    c.set_xticks(range(4),[f'{100*x:+.0f}%' for x in LEVELS]);c.set_ylim(0,106);c.set_title('C · Test shifts vs matched controls (black ticks)',loc='left');c.set(xlabel='Injected change in daily discharge',ylabel='Same-direction alert within 21 days (%)');c.legend(fontsize=8)
    d.set_xticks([0,1],['Quiet','Rough']);d.set_ylim(0,H+3);d.axhline(H,ls='--',color='#666',alpha=.6)
    d.set_title('D · Test delays with misses set to 21 days',loc='left');d.set(xlabel='Roughness before onset · Labels: detected / tested',ylabel='Restricted mean delay (days)')
    fig.savefig(out/'river-gauge-monitoring.png',dpi=145);plt.close(fig)
if __name__=='__main__': main()

