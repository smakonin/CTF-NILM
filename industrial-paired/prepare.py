import os
from pathlib import Path
import zipfile,numpy as np,pandas as pd
out=Path(__file__).resolve().parent
with zipfile.ZipFile(Path(os.environ.get('CTF_DATASETS', Path.home()/'ai/datasets'))/'HIPE/hipe-full.zip') as z:
 for n in z.namelist():
  m=n.split('_')[0];dst=out/(m+'.npz')
  if dst.exists():continue
  with z.open(n) as f:
   a=pd.read_csv(f,usecols=['SensorDateTime','P_kW','Q_kvar'])
  t=pd.to_datetime(a.SensorDateTime,utc=True,format='ISO8601').array.as_unit('ms').asi8
  order=np.argsort(t,kind='stable');t=t[order];p=a.P_kW.to_numpy()[order]*1000;q=a.Q_kvar.to_numpy()[order]*1000
  dup=pd.Index(t).duplicated(keep=False);p[dup]=np.nan;q[dup]=np.nan
  unique=np.r_[True,np.diff(t)>0]
  np.savez(dst,t=t[unique],p=p[unique],q=q[unique])
  print(m,len(t),int(dup.sum()),np.quantile(np.diff(t),[.01,.5,.99]),np.isfinite(p).mean(),np.nanmin(q),np.nanmax(q),flush=True)
