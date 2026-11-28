from pathlib import Path
import pandas as pd,numpy as np
out=Path(__file__).resolve().parent
for plant,file in [('IMDELD','imdeld_diagnostic.csv'),('HIPE','hipe_daily.csv')]:
 d=pd.read_csv(out/file)
 if plant=='IMDELD':
  old=pd.read_csv(out.parent/'imdeld/factory_daily.csv')
  pd.testing.assert_frame_equal(d[old.columns],old)
  d['calendar']=86400
 rows=[]
 for m,g in d.groupby('machine'):
  a=g.actual.sum()
  def err(g,k):return 100*(g[k]-g.actual).abs().sum()/g.actual.sum() if g.actual.sum()>0 else np.nan
  base=err(g,'tracker');g=g.assign(credited=g.tracker+g.missing_kWh)
  hi=g[g.matched>=.9*g.calendar]
  rows.append((m,100*g.matched.sum()/g.calendar.sum(),100*g.available.sum()/g.matched.sum(),a,base,err(g,'benchmark'),g.missing_kWh.sum(),base-err(g,'credited'),len(hi),err(hi,'tracker'),err(hi,'benchmark')))
 s=pd.DataFrame(rows,columns=['machine','coverage_pct','availability_pct','reference_kWh','tracker_pct','benchmark_pct','missing_kWh','error_penalty_pp','days90','tracker90_pct','benchmark90_pct'])
 print(plant,s.round(2).to_string(index=False),flush=True);s.to_csv(out/(plant+'_results.csv'),index=False)
