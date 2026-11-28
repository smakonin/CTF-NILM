from tracker import *
apps=[n for n in apps if not n.endswith("rice-cooker")];models={n:fit(n,[0,1,2]) for n in apps};rows=[]
for d in range(3,high+1):
 date=local(st+d*86400000);data=features(d)
 for n in apps:
  pp,kk=run(models[n],data) if models[n] else (np.zeros(86400),np.zeros(86400,bool));mask,v,*_=read(d,n);ok=mask&data[0]
  rows.append([h,date,n,ok.sum()/3600,kk[ok].mean() if ok.any() else 0,v[ok].sum()/36e5,pp[ok].sum()/36e5])
with open(f'{h}/other.csv','w') as f:
 w=csv.writer(f);w.writerow(['home','day','meter','hours','availability','ref','estimate']);w.writerows(rows)
