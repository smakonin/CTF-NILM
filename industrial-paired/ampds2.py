import os
from pathlib import Path
from types import SimpleNamespace
import numpy as np,pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier,RandomForestClassifier
from sklearn.cluster import KMeans
from scipy.signal import find_peaks
from threadpoolctl import threadpool_limits
threadpool_limits(1)
out=Path(__file__).resolve().parent
import sys
sys.path.insert(0,str(out.parent/'imdeld'))
from shift_benchmark import fit_shift_benchmark,predict_shift_benchmark
zone='America/Vancouver'
def clock(t):
 return pd.to_datetime(t,unit='ms',utc=True).tz_convert(zone)
def nearest(t,x):
 r=np.minimum(np.searchsorted(t,x),len(t)-1);l=np.maximum(r-1,0)
 return np.where(abs(x-t[l])<=abs(x-t[r]),l,r)
def segment(t,g):
 return np.cumsum(np.r_[True,(np.diff(t)>90000)|~(g[1:]&g[:-1])])
def aggregate(t,p,q):
 g=np.isfinite(p)&np.isfinite(q);seg=segment(t,g);ix=np.arange(len(t))
 if not len(t):return None
 def trail(v,span):
  a=np.searchsorted(t,t-span);c=np.r_[0,np.cumsum(np.nan_to_num(v))]
  return (c[ix]-c[a])/np.maximum(1,ix-a)
 F=np.column_stack([f for v in (p,q) for f in (trail(v,5000),trail(v,15000),trail(v,60000),np.maximum(0,trail(v*v,60000)-trail(v,60000)**2))])
 a=np.maximum(0,np.searchsorted(t,t-60000,'right')-1);end=(seg[a]==seg)&g&(t-t[a]>=60000)
 edges=[]
 for sign in (1,-1):
  ids=find_peaks(sign*np.diff(p,prepend=p[0]),height=5)[0]
  j=ids[(ids>0)&(ids<len(t)-1)]
  j=j[(seg[j-1]==seg[j+1])&(t[j]-t[j-1]<=90000)&(t[j+1]-t[j]<=90000)]
  fs=[]
  for v in [p,q]:
   w=v[j[:,None]+[-1,0,1]];fs.extend([w[:,0],np.ptp(w,axis=1),w[:,1]-w[:,0],w[:,2]-w[:,0]])
  edges.append((j,np.column_stack(fs)))
 return SimpleNamespace(t=t,g=g,seg=seg,F=F,end=end,edges=edges)
def classifier(x,y,edge):
 if not len(y) or len(np.unique(y))<2:return float(y.mean()) if len(y) else 0.
 clf=RandomForestClassifier(n_estimators=60,max_depth=6,min_samples_leaf=3,random_state=7,n_jobs=1) if edge else HistGradientBoostingClassifier(max_iter=65,max_leaf_nodes=15,early_stopping=False,random_state=1)
 return clf.fit(x,y)
def prob(clf,x):
 return np.full(len(x),clf) if isinstance(clf,float) or not len(x) else clf.predict_proba(x)[:,1]
def fit(days,sub):
 ts=sub['t'];pw=sub['p'];samples=[]
 for z in days:
  k=nearest(ts,z.t);v=pw[k];ok=z.g&np.isfinite(v)&(abs(ts[k]-z.t)<=30000);samples.append((v,ok))
 yy=np.concatenate([v[ok] for v,ok in samples])
 if not len(yy):return None
 u,c=np.unique(np.round(yy,1),return_counts=True)
 hi=np.percentile(yy,99.9)
 th=KMeans(2,n_init=1,random_state=7,init=np.array([[u[0]],[hi if hi>u[0] else u[-1]]])).fit(u[:,None],sample_weight=c).cluster_centers_.mean() if len(u)>1 else u[0]+1
 levels=[yy[yy<=th].mean(),yy[yy>th].mean() if np.any(yy>th) else yy.mean()]
 xs=[[],[],[]];ys=[[],[],[]];du=[[],[]];done=[[],[]];bv=[];bt=[]
 for z,(v,ok) in zip(days,samples):
  on=v>th;seg=segment(z.t,ok);tr=np.r_[False,(on[1:]!=on[:-1])&(seg[1:]==seg[:-1])]
  end=z.end&ok&np.r_[False,ok[:-1]&(seg[1:]==seg[:-1])]
  ids=np.flatnonzero(end);xs[2].append(z.F[ids]);ys[2].append(on[ids-1])
  for k,(j,x) in enumerate(z.edges):
   good=ok[j]&(seg[j-1]==seg[j+1]);j=j[good];xs[k].append(x[good]);actual=z.t[tr&(on==(k==0))]
   ys[k].append(abs(z.t[j]-actual[nearest(actual,z.t[j])])<=30000 if len(actual) else np.zeros(len(j),bool))
  bd=np.flatnonzero(tr|np.r_[True,np.diff(seg)!=0]);n=len(ok)
  for i,j in zip(bd,np.r_[bd[1:],n]):
   if tr[i]:
    completed=j<n and tr[j];du[int(on[i])].append((z.t[j if completed else j-1]-z.t[i])/1000);done[int(on[i])].append(completed)
  bv.extend(v[ok]);bt.extend(z.t[ok])
 models=[classifier(np.concatenate(x),np.concatenate(y),k!=2) for k,(x,y) in enumerate(zip(xs,ys))]
 hazards=[]
 for d,e in zip(du,done):
  arr=np.asarray(d);e=np.asarray(e,bool);rate=(sum(e)+1)/(arr.sum()+300)
  hz=[(sum(e&(arr>b)&(arr<=b+300))+300*rate)/(np.clip(arr-b,0,300).sum()+300) for b in np.arange(0,max(arr,default=0)+301,300)]
  hazards.append((np.array(hz),rate))
 b=pd.Series(bv,index=clock(bt));benchmark=fit_shift_benchmark(b,pd.Series(True,index=b.index))
 return levels,models,hazards,np.mean(yy>th),benchmark
def replay(z,model):
 levels,models,haz,prior,_=model
 changes=np.flatnonzero(np.r_[True,np.diff(z.seg)!=0]);ev=[]
 for a,b in zip(changes,np.r_[changes[1:],len(z.t)]):
  if not z.g[a]:continue
  ev.append((a,0,0));k=np.searchsorted(z.t,z.t[a]+60000)
  if k<b and z.end[k]:ev.append((k,3,prob(models[2],z.F[k:k+1])[0]))
 for k,(j,x) in enumerate(z.edges):
  j=j[prob(models[k],x)>=.5];i=np.searchsorted(z.t,z.t[j+1]);keep=i<len(z.t)
  ev.extend((v,k+1,0) for u,v in zip(j[keep],i[keep]) if z.seg[u]==z.seg[v])
 started=False;state=-1;last=-1;anchor=None;gap=None;h=[(-1,-1)]
 for i,k,p in sorted(ev):
  if not started:
   if k!=1:continue
   started=True
  t=z.t[i]/1000
  if k==0:
   if state>=0:last=state;gap=z.t[max(0,i-1)]/1000
   state=-1
  elif k==3:
   if state>=0:continue
   if last>=0 and anchor is not None and gap is not None:
    a=max(0,gap-anchor);b=max(a,t-anchor);j=np.arange(int(a//300),int(b//300)+1);w=np.maximum(0,np.minimum(b,(j+1)*300)-np.maximum(a,j*300))
    hz,r=haz[last];surv=np.exp(-np.dot(w,np.where(j<len(hz),hz[np.minimum(j,len(hz)-1)],r)))
    pr=np.clip(surv if last else 1-surv,.001,.999);pop=np.clip(prior,.001,.999)
    p=p*pr*(1-pop)/max(1e-12,p*pr*(1-pop)+(1-p)*(1-pr)*pop)
   state=int(p>=.5)
   if state!=last or anchor is None:anchor=t
  else:
   new=int(k==1)
   if state!=new:anchor=t
   state=new
  h.append((i,state))
 h=np.asarray(h);s=h[np.searchsorted(h[:,0],np.arange(len(z.t)),'right')-1,1]
 return np.choose(s+1,[0,*levels]),s>=0
def score(z,ts,pw,model,d):
 pred,av=replay(z,model)
 if len(ts)<2:return [0.]*6
 cuts=np.union1d(z.t,ts);a,b=cuts[:-1],cuts[1:]
 i=np.searchsorted(z.t,a,'right')-1;j=np.searchsorted(ts,a,'right')-1
 ok=(i>=0)&(i+1<len(z.t))&(j>=0)&(j+1<len(ts))
 i,j,a,b=(v[ok] for v in (i,j,a,b));dt=ts[j+1]-ts[j]
 ok=(dt<=90000)&np.isfinite(pw[j])&np.isfinite(pw[j+1])&z.g[i]&z.g[i+1]&(z.seg[i]==z.seg[i+1])
 i,j,a,b,dt=(v[ok] for v in (i,j,a,b,dt));w=(b-a)/1000
 y=pw[j]+(pw[j+1]-pw[j])*((a-ts[j])+(b-ts[j]))/(2*dt)
 bm=predict_shift_benchmark(model[-1],clock(a))
 return [w.sum(),w[av[i]].sum(),np.dot(w,y)/3.6e6,np.dot(w,pred[i])/3.6e6,np.dot(w,bm)/3.6e6,np.dot(w[~av[i]],y[~av[i]])/3.6e6]
if __name__ == "__main__":
 base=Path(os.environ.get('CTF_DATASETS', Path.home()/'ai/datasets'))/Path('AMPds.v2')
 data=pd.read_csv(base/'Electricity_P.csv')
 reactive=pd.read_csv(base/'Electricity_Q.csv',usecols=['UNIX_TS','MHE'])
 assert np.array_equal(data.UNIX_TS,reactive.UNIX_TS)
 t=data.UNIX_TS.to_numpy()*1000
 assert np.all(np.diff(t)==60000)
 p=data.MHE.to_numpy(float);q=reactive.MHE.to_numpy(float)
 dates=pd.date_range(clock(t[:1])[0],clock(t[-1:]+60000)[0],freq='D')
 bounds=dates.as_unit('ms').asi8
 def block(l,r):
  a,b=t.searchsorted([l,r]);return aggregate(t[a:b],p[a:b],q[a:b])
 setup=[block(l,r) for l,r in zip(bounds[:7],bounds[1:8])]
 test=block(bounds[7],bounds[-1]);first=t.searchsorted(bounds[7]);times=clock(test.t)
 offset=test.t.searchsorted(bounds[7:-1]);counts=np.diff(np.r_[offset,len(times)])
 assert np.array_equal(counts,np.diff(bounds[7:])/60000)
 rows=[]
 for load in data.columns[5:-1]:
  y=data[load].to_numpy(float);model=fit(setup,dict(t=t[:first],p=y[:first]))
  pred,av=replay(test,model)
  truth=y[first:];bm=predict_shift_benchmark(model[-1],times);ok=test.g & np.isfinite(truth)
  arr=np.column_stack([ok,ok&av,np.where(ok,truth,0)/60000,np.where(ok&av,pred,0)/60000,np.where(ok,bm,0)/60000])
  daily=np.add.reduceat(arr,offset,axis=0)
  for day,n,vals in zip(dates[7:-1],counts,daily):
   rows.append([load,str(day.date()),n,*vals])
 df=pd.DataFrame(rows,columns=['load','date','calendar_min','matched_min','available_min','measured_kWh','tracker_kWh','benchmark_kWh'])
 df.to_csv(out/'ampds2_mhe_daily.csv',index=False)
 for arm in ['tracker','benchmark']:df[arm+'_abs_kWh']=abs(df[arm+'_kWh']-df.measured_kWh)
 g=df.groupby('load').sum(numeric_only=True);g['tracker_pct']=100*g.tracker_abs_kWh/g.measured_kWh;g['benchmark_pct']=100*g.benchmark_abs_kWh/g.measured_kWh;g['coverage_pct']=100*g.matched_min/g.calendar_min;g['availability_pct']=100*g.available_min/g.matched_min
 g.to_csv(out/'ampds2_mhe_results.csv')
 print(len(dates)-8,counts.sum(),g.iloc[:,-4:].round(2).to_string())
