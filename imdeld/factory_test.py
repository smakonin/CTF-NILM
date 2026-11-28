import os
import ast,zipfile,time
from pathlib import Path
from contextlib import contextmanager
import numpy as np,pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier,HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits
from scipy.signal import find_peaks
from shift_benchmark import *
threadpool_limits(1)
out=Path(__file__).resolve().parent
old=out.parent/'r1hz-full'
for file,fn in [('reference_tracker.txt',('fit','run','prob')),('replay.py',('data',))]:
 for f in ast.parse((old/file).read_text()).body:
  if isinstance(f,ast.FunctionDef) and f.name in fn:
   exec(compile(ast.Module(body=[f],type_ignores=[]),file,'exec'))
base=Path(os.environ.get('CTF_DATASETS', Path.home()/'ai/datasets'))/'IMDELD'
start=pd.Timestamp('2018-02-20',tz='America/Sao_Paulo')
days=43
idx=pd.date_range(start,periods=days*86400,freq='s')
def read(f,cols):
 a=np.full((len(idx),len(cols)),np.nan,np.float32);seen=np.zeros(len(a),bool)
 for df in pd.read_csv(f,usecols=['timestamp',*cols],chunksize=250000):
  df=df[df.timestamp>='2018-02-20']
  if df.empty:continue
  t=pd.to_datetime(df.timestamp,utc=True,format='ISO8601')
  sec=(t-start).dt.total_seconds().to_numpy()
  assert (sec==sec.astype(int)).all()
  keep=(sec>=0)&(sec<len(a));i=sec[keep].astype(int); vals=df[cols].to_numpy()[keep]
  repeated=pd.Index(i).duplicated(keep=False)|seen[i]
  a[i]=vals;a[i[repeated]]=np.nan;seen[i]=True
 return a
p,q=read(base/'mvlv-transformer.csv',['active_power','reactive_power']).T
ys={}
with zipfile.ZipFile(base/'Appliances.zip') as z:
 for n in z.namelist():
  with z.open(n) as f:ys[n[:-4]]=read(f,['active_power'])[:,0]
g=np.isfinite(p)&np.isfinite(q)
def block(d):return slice(d*86400,(d+1)*86400)
def pack(d):
 sl=block(d);v=g[sl];return data(np.where(v,p[sl],0).astype(float),np.where(v,q[sl],0).astype(float),v)
training=[pack(d) for d in range(7)]
refs={m:[(np.isfinite(y[block(d)]),np.nan_to_num(y[block(d)])) for d in range(7)] for m,y in ys.items()}
models={};bm={};n=7*86400
for m,y in ys.items():
 model=list(fit(m,range(7)));model[5]=True;models[m]=model
 bm[m]=fit_shift_benchmark(pd.Series(y[:n],index=idx[:n]),pd.Series(g[:n],index=idx[:n]))
rows=[]
for d in range(7,days):
 sl=block(d);pkg=pack(d)
 for m,y in ys.items():
  pred,av=run(models[m],pkg);ok=g[sl]&np.isfinite(y[sl]); ix=idx[sl]
  rows.append((m,str(ix[0].date()),ok.sum(),(av&ok).sum(),y[sl][ok].sum(dtype=float)/3.6e6,pred[ok].sum()/3.6e6,predict_shift_benchmark(bm[m],ix)[ok].sum()/3.6e6))
df=pd.DataFrame(rows,columns=['machine','date','matched','available','actual','tracker','benchmark'])
df.to_csv(out/'factory_daily.csv',index=False)
for m,a in df.groupby('machine'):
 print(m,'observed days',sum(a.matched>0),'coverage',a.matched.sum()/len(a)/86400,'availability',a.available.sum()/a.matched.sum(),'reference kWh',a.actual.sum(),'error',normalized_daily_error(a.actual,a.tracker),'benchmark',normalized_daily_error(a.actual,a.benchmark))
