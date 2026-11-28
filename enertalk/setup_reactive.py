import csv,zipfile,json
from datetime import datetime,timezone,timedelta
from functools import lru_cache
import numpy as np
import pyarrow.parquet as pq
from measurement import canonicalize
from scipy.ndimage import gaussian_filter1d
from pathlib import Path
import sys,os
h,meter=sys.argv[1:]
base=Path.cwd()
s=json.loads((base/h/'setup_point_identities.json').read_text())['native']['start_ms']
meters=['00_total','01_TV',meter]
z=zipfile.ZipFile(Path(os.environ.get('CTF_DATASETS',Path.home()/'ai/datasets'))/'ENERTALK'/'archives'/f'enertalk-dataset-{h}.zip')
@lru_cache(3)
def chunk(day,m):
 key=f'{h}/{day}/{m}.parquet.gzip'
 if key not in z.NameToInfo:return np.array([],int),np.array([])
 tab=pq.read_table(z.open(key),columns=['timestamp','reactive_power'],filters=[('timestamp','>=',s),('timestamp','<',s+3*86400000)])
 c=canonicalize(*(a.to_numpy() for a in tab.columns))
 return c.t_ms,c.p_w
def daydata(start):
 edges=start+np.arange(86401)*1000
 valid=np.ones(86400,bool); signals=[]
 for m in meters:
  days=[datetime.fromtimestamp(x/1000,timezone.utc).strftime('%Y%m%d') for x in [start,start+86400000]]
  t,y=map(np.concatenate,zip(*(chunk(d,m) for d in days)))
  cut=(t>=start)&(t<start+86400000);t=t[cut];y=y[cut]
  if len(t)<2:return None
  k=np.clip(np.searchsorted(t,edges,side='right')-1,0,len(t)-2)
  dt=np.diff(t);bad=(dt>100)|~np.isfinite(y[1:])|~np.isfinite(y[:-1]); cnt=np.r_[0,np.cumsum(bad)]
  right=np.clip(np.searchsorted(t,edges[1:],side='left'),0,len(t)-1)
  valid&=(edges[:-1]>=t[0])&(edges[1:]<=t[-1])&(cnt[right]==cnt[k[:-1]])
  y=np.nan_to_num(y)
  def means(v):
   cum=np.r_[0,np.cumsum((v[:-1]+v[1:])*0.5*dt)]
   off=edges-t[k]
   return np.diff(cum[k]+off*(v[k]+0.5*(v[k+1]-v[k])*off/dt[k]))/1000
  if m==meters[0]:
   aggregate_valid=valid.copy()
   first=np.minimum(np.searchsorted(t,edges[:-1]),len(t)-1); signals.extend([t,y,y[first],means])
  else:signals.append(means(y))
 return valid,signals,aggregate_valid
