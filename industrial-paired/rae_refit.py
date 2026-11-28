from ampds2 import aggregate, clock, fit, replay, predict_shift_benchmark
import numpy as np, pandas as pd, os
from pathlib import Path
root=Path(__file__).resolve().parent
datasets=Path(os.environ.get('CTF_DATASETS',Path.home()/'ai/datasets'))
import re,sys
where=root/'rae_refit_daily';where.mkdir(exist_ok=True)
def minute_frame(files,israe):
 pieces=[]
 for f in files:
  cols=list(pd.read_csv(f,nrows=0).columns)
  cols=[c for c in cols if c.startswith('sub') or c in ('unix_ts','mains')] if israe else [c for c in cols if c.startswith('Appliance') or c in ('Unix','Aggregate')]
  for part in pd.read_csv(f,usecols=cols,chunksize=180000):
   stamp=part.pop('unix_ts' if israe else 'Unix').astype('int64')
   # One instantaneous observation from the first 1 s (RAE) or 12 s (REFIT) of a minute.
   keep=stamp%60<(1 if israe else 12)
   frame=part.loc[keep].copy();frame.index=(stamp[keep]//60)*60
   pieces.append(frame[~frame.index.duplicated()])
 f=pd.concat(pieces);return f[~f.index.duplicated()].sort_index()
def evaluate(ds,home,files):
 import ampds2
 israe=ds=='RAE';ampds2.zone='America/Vancouver' if israe else 'Europe/London'
 f=minute_frame(files,israe);agg=f.pop('mains' if israe else 'Aggregate')
 if israe:
  for i,j in ([(1,2),(3,4),(5,6),(13,14),(15,16),(17,18),(21,22)] if home==1 else [(4,5)]):
   f[f'sub{i}+{j}']=f.pop(f'sub{i}')+f.pop(f'sub{j}')
  if home==2:f=f.drop(columns=['sub1','sub2'])
 if israe:
  subs=pd.concat([pd.read_csv(where/('ctf_'+file.stem.replace('_power_','_subs_')+'_minute.csv'),names=['t','p','q'],index_col='t') for file in files])
  assert subs.index.is_unique
  matched_p=subs.p.reindex(agg.index)
  both=matched_p.notna()&agg.notna();np.testing.assert_allclose(matched_p[both],agg[both]);print("aggregate validation",home,int(both.sum()),"missing Q with P",int((matched_p.isna()&agg.notna()).sum()),flush=True)
 dates=pd.date_range(clock([f.index[0]*1000])[0].ceil('D'),clock([(f.index[-1]+60)*1000])[0].floor('D'),freq='D')
 b=dates.as_unit('ms').asi8;tt=np.arange(b[0],b[-1],60000);ix=tt//1000
 p=agg.reindex(ix).to_numpy(float);q=subs.q.reindex(ix).to_numpy(float) if israe else np.zeros(len(p));first=tt.searchsorted(b[7]);os=tt.searchsorted(b)
 def blk(l,r):return aggregate(tt[l:r],p[l:r],q[l:r])
 setup=[blk(l,r) for l,r in zip(os[:7],os[1:8])]
 z=blk(first,len(tt));dt=clock(z.t);offs=os[7:-1]-first;rows=[]
 for col in f:
  y=f[col].reindex(ix).to_numpy(float);model=fit(setup,dict(t=tt[:first],p=y[:first]))
  if model is None:pred=np.zeros(len(z.t));av=np.zeros(len(z.t),bool);bm=np.full(len(z.t),np.nan)
  else:
   pred,av=replay(z,model);bm=predict_shift_benchmark(model[-1],dt)
  yy=y[first:];ok=z.g&np.isfinite(yy)
  arr=np.column_stack([ok,ok&av,np.where(ok,yy,0)/60000,np.where(ok&av,pred,0)/60000,np.where(ok,bm,0)/60000])
  sums=np.add.reduceat(arr,offs,axis=0)
  for day,n,v in zip(dates[7:-1],np.diff(os[7:]),sums):
   rows.append([ds,home,col,str(day.date()),n,*v])
 out=pd.DataFrame(rows,columns=['dataset','home','load','date','calendar','matched','available','actual','tracker','benchmark'])
 out.to_csv(where/f'{ds}_{home}.csv',index=False);print(ds,home,len(out),flush=True)
if __name__=='__main__':
 ds=sys.argv[1]
 if ds=='RAE':
  for h in [1,2]:evaluate(ds,h,sorted((datasets/'RAE').glob(f'house{h}_power_blk*.csv')))
 else:
  for f in sorted((datasets/'REFIT_cleaned').glob('House_*.csv')):
   h=int(f.stem.split('_')[1]);evaluate(ds,h,[f])
