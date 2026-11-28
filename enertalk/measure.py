from inputs import *
tot={m:[0.,0] for m in meters[1:]};rows=[]
for d in range(17):
 ag=read(d,meters[0])[0];qg=read(d,meters[0],'reactive_power')[0]
 for m in tot:
  mg,v,*_=read(d,m);ok=ag&mg
  if d<3:
   tot[m][0]+=v[ok].sum();tot[m][1]+=int(ok.sum())
  else:
   if not m.endswith('_fridge'):ok &= qg
   n=ok.sum();rows.append([local(st+d*86400000),m,n/3600,v[ok].sum()/36e5,tot[m][0]/tot[m][1]*n/36e5 if tot[m][1] else '',tot[m][1]/3600])
with open(f'{h}/measurement.csv','w') as f:
 w=csv.writer(f);w.writerow(['date','meter','hours','ref','benchmark','setup_hours']);w.writerows(rows)
