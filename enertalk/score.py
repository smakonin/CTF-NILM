from pathlib import Path
import csv,json,math,statistics
B=Path.cwd()
def read(p):return list(csv.DictReader(open(p)))
def write(p,rows):
 with open(p,'w') as f:
  w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
rows=[];homes=[];fail=[]
for home in sorted(p for p in B.iterdir() if p.is_dir() and p.name.isdigit()):
 h=home.name;out={};ms=json.loads((home/'meters.json').read_text())
 for p in [home/'rice.csv',home/'other.csv']:
  if p.exists():
   for r in read(p):out[r['day'],r['meter']]=[float(r[k]) for k in ['hours','availability','ref','estimate']]
 for m in ms:
  p=B/(h+'_'+m)/'results.csv'
  if p.exists():
   for r in read(p):out[r['Seoul_day'],m]=[float(r[k]) for k in ['matched_hours','availability','reference_kWh','estimate_kWh']]
 rr=[]
 for r in read(home/'measurement.csv'):
  day,m=r['date'],r['meter'];hr,ref=float(r['hours']),float(r['ref']);bm=float(r['benchmark']) if r['benchmark'] else None
  status='available'
  if (day,m) in out:
   ch,av,cr,est=out[day,m];assert abs(hr-ch)<1e-6 and abs(ref-cr)<1e-6,(h,day,m,hr,ch)
   if not math.isfinite(est):av=0;est=0;status='nonfinite setup or estimate'
   if float(r['setup_hours'])==0:av=0;est=0;status='no matched setup'
  else:av=0;est=0;status='no matched setup' if float(r['setup_hours'])==0 else 'tracker unavailable'
  rr.append(dict(home=h,date=day,meter=m,setup_hours=r['setup_hours'],hours=hr,reference_kWh=ref,estimated_kWh=est,benchmark_kWh=bm,absolute_error_kWh=abs(est-ref),known_fraction=av,status=status))
 assert len(rr)==len(ms)*14 and len({(x['date'],x['meter']) for x in rr})==len(rr)
 def total(k):return sum(x[k] for x in rr)
 ref=total('reference_kWh');hr=total('hours');be=sum(abs(x['benchmark_kWh']-x['reference_kWh']) for x in rr if x['benchmark_kWh'] is not None)
 absent=sum(x['reference_kWh'] for x in rr if x['benchmark_kWh'] is None)
 homes.append(dict(home=h,appliances=len(ms),error_pct=100*total('absolute_error_kWh')/ref if ref else None,benchmark_pct=100*be/ref if ref and not absent else None,benchmark_comparable_error_pct=100*be/(ref-absent) if ref>absent else None,tracker_comparable_error_pct=100*sum(x['absolute_error_kWh'] for x in rr if x['benchmark_kWh'] is not None)/(ref-absent) if ref>absent else None,coverage_pct=100*hr/(24*len(rr)),availability_pct=100*sum(x['hours']*x['known_fraction'] for x in rr)/hr if hr else None,scorable=sum(x['reference_kWh']>0 for x in rr),hits=sum(x['reference_kWh']>0 and x['absolute_error_kWh']<=.2*x['reference_kWh'] for x in rr),benchmark_missing_ref=absent))
 for m in ms:
  a=[x for x in rr if x['meter']==m]
  if any(x['status']!='available' for x in a):fail.append([h,m,a[0]['status'],sum(x['reference_kWh'] for x in a)])
 rows+=rr
assert len(homes)==16
write(B/'heldout_daily.csv',rows);write(B/'heldout_homes.csv',homes)
print('fail',fail)
for x in homes:print(x['home'],*[round(x[k],2) if x[k]!=None else None for k in ['error_pct','benchmark_pct','coverage_pct','availability_pct','scorable','hits','benchmark_missing_ref']])
print('means',{k:statistics.mean(x[k] for x in homes if x[k] is not None) for k in ['error_pct','benchmark_pct','benchmark_comparable_error_pct','tracker_comparable_error_pct']},len(rows),sum(x['hits'] for x in homes),sum(x['scorable'] for x in homes))
