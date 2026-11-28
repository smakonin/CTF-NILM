import os
from pathlib import Path
import ast,csv,time
import numpy as np,pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier,RandomForestClassifier
from sklearn.cluster import KMeans
from scipy.signal import find_peaks
from threadpoolctl import threadpool_limits
threadpool_limits(1)
out=Path(__file__).resolve().parent
src=ast.parse((out/'reference_tracker.txt').read_text())
for f in src.body:
 if isinstance(f,ast.FunctionDef) and f.name in ['fit','prob','run']:
  exec(compile(ast.Module(body=[f],type_ignores=[]),'reference','exec'))
base=Path(os.environ.get('CTF_DATASETS', Path.home()/'ai/datasets'))/'R1Hz'
apps=pd.read_csv(base/'appliances.csv').query("is_mains=='N'").appliance_id.str.lower().tolist()
names={m:('kitchen_fridge' if m=='frdg' else m) for m in apps}
def blocks(file,cols):
 return pd.read_csv(base/file,usecols=cols,chunksize=86400,low_memory=False)
pcols=['unix_ts','marker','date','main',*apps]
training=[];refs={v:[] for v in names.values()};models={}
def numeric(s):
 return pd.to_numeric(s,errors='coerce').to_numpy(dtype=float)
def data(p,q,g):
 ix=np.arange(len(g)); F=[]
 def mean(v,k):
  a=np.r_[0,np.cumsum(v)];return (a[ix]-a[np.maximum(0,ix-k)])/k
 for v in [p,q]:
  for k in [1,5,15,60]:F.append(mean(v,k))
  F.append(np.maximum(0,mean(v*v,60)-mean(v,60)**2))
 end=mean(g,60)==1;edges=[]
 for sign in [1,-1]:
  ids=find_peaks(sign*np.diff(p,prepend=p[0]),height=5,distance=4)[0]
  ids=ids[(ids>=4)&(ids<len(g)-7)];off=np.arange(-4,8)
  ids=ids[g[ids[:,None]+off].all(axis=1)]
  feats=[]
  for v in [p,q]:
   w=v[ids[:,None]+off];b=np.median(w[:,:4],axis=1)
   feats.extend([b,np.ptp(w,axis=1),*(w[:,j]-b for j in range(4,12))])
  edges.append((ids,np.column_stack(feats)))
 return g,np.column_stack(F),end,edges
rows=[];first=1505286000
for d,(pp,qq) in enumerate(zip(blocks('power.csv',pcols),blocks('reactive.csv',['unix_ts','marker','main']),strict=True)):
 ts=pp.unix_ts.to_numpy()
 assert np.array_equal(ts,qq.unix_ts) and np.array_equal(ts,first+d*86400+np.arange(86400))
 p=numeric(pp.main);q=numeric(qq.main);g=np.isfinite(p)&np.isfinite(q)&pp.marker.isna().to_numpy()&qq.marker.isna().to_numpy()
 pack=data(np.where(g,p,0),np.where(g,q,0),g)
 if d<3:
  training.append(pack)
  for m in apps:
   y=numeric(pp[m]);refs[names[m]].append((np.isfinite(y),np.nan_to_num(y)))
  if d==2:
   models={m:fit(names[m],range(3)) for m in apps}
  continue
 dates=pp.date.to_numpy();cuts=np.r_[0,np.where(dates[1:]!=dates[:-1])[0]+1,len(g)]
 for m in apps:
  model=models[m];y=numeric(pp[m]);pred,avail=run(model,pack);good=g&np.isfinite(y)
  for a,b in zip(cuts[:-1],cuts[1:]):
   sl=slice(a,b);m1=good[sl];v=y[sl][m1];n=len(v)
   rows.append([dates[a],m,b-a,n,avail[sl][m1].sum(),v.sum()/3600000,pred[sl][m1].sum()/3600000,model[2]*n/3600000])
 if d%100==0:print(d,flush=True)
df=pd.DataFrame(rows,columns=['date','meter','seconds','matched','available','actual','pred','benchmark']).groupby(['date','meter']).sum().reset_index()
df['error']=(df.pred-df.actual).abs();df['benchmark_error']=(df.benchmark-df.actual).abs()
df.to_csv(out/'daily.csv',index=False)
print(df.groupby('meter')[['actual','pred','error','benchmark_error','matched','available']].sum().to_string())
