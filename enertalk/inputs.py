import sys,csv,json,zipfile
from pathlib import Path
from datetime import datetime,timezone,timedelta
import numpy as np
import pyarrow.parquet as pq
from scipy.ndimage import gaussian_filter1d
from measurement import canonicalize
from functools import lru_cache
import os
B=Path.cwd()
h=sys.argv[1];assert h in ['00', '01', '02', '03', '05', '07', '08', '09', '11', '13', '14', '16', '17', '18', '20', '21']
st=json.loads((B/h/'setup_point_identities.json').read_text())['native']['start_ms']
z=zipfile.ZipFile(Path(os.environ.get('CTF_DATASETS',Path.home()/'ai/datasets'))/'ENERTALK'/'archives'/f'enertalk-dataset-{h}.zip')
ns=[k for k in z.NameToInfo if k.endswith('parquet.gzip')]
meters=sorted({k.split('/')[-1].split('.')[0] for k in ns})
def utc(x):return datetime.fromtimestamp(x/1000,timezone.utc).strftime('%Y%m%d')
def local(x):return datetime.fromtimestamp(x/1000,timezone(timedelta(hours=9))).date().isoformat()
@lru_cache(2*len(meters))
def chunk(day,m,col="active_power"):
 key=f'{h}/{day}/{m}.parquet.gzip'
 if key not in z.NameToInfo:return np.empty(0,'int64'),np.empty(0)
 tab=pq.read_table(z.open(key),columns=['timestamp',col]);c=canonicalize(*(a.to_numpy() for a in tab.columns));return c.t_ms,c.p_w
def read(d,m,col="active_power"):
 start=st+86400000*d;edges=start+1000*np.arange(86401)
 chunks=[chunk(x,m,col) for x in [utc(start),utc(edges[-1])]]
 def slice_(pair):
  t,y=pair;l,r=np.searchsorted(t,[start,edges[-1]]);return t[l:r],y[l:r]
 t,y=map(np.concatenate,zip(*(slice_(p) for p in chunks)))
 if len(t)<2:return np.zeros(86400,bool),np.zeros(86400),t,y
 k=np.clip(np.searchsorted(t,edges,'right')-1,0,len(t)-2);r=np.clip(np.searchsorted(t,edges[1:]),0,len(t)-1);dt=np.diff(t)
 bad=np.r_[0,np.cumsum((dt>100)|~np.isfinite(y[:-1]+y[1:]))];ok=(edges[:-1]>=t[0])&(edges[1:]<=t[-1])&(bad[r]==bad[k[:-1]])
 y=np.nan_to_num(y);area=np.r_[0,np.cumsum((y[:-1]+y[1:])*.5*dt)];off=edges-t[k]
 v=np.diff(area[k]+off*(y[k]+.5*(y[k+1]-y[k])*off/dt[k]))/1000
 return ok,v,t,y
low=3;high=16
