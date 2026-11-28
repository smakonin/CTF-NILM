from pathlib import Path
import json,collections,re
root=Path(__file__).resolve().parent
import numpy as np,pandas as pd
from scipy.signal import find_peaks
from sklearn.ensemble import RandomForestClassifier,HistGradientBoostingClassifier
def classifier(x,y,edge):
 if not len(y) or len(np.unique(y))<2:return float(y.mean()) if len(y) else 0.
 clf=RandomForestClassifier(n_estimators=60,max_depth=6,min_samples_leaf=3,random_state=7,n_jobs=1) if edge else HistGradientBoostingClassifier(max_iter=65,max_leaf_nodes=15,early_stopping=False,random_state=1)
 return clf.fit(x,y)
def prob(clf,x):
 return np.full(len(x),clf) if isinstance(clf,float) or not len(x) else clf.predict_proba(x)[:,1]

out=root/'lilacd_transfer'
def get_clip(f):
 with np.load(f) as d:
  p=d['p'];seq=json.loads(str(d['labels']));source=str(d['name'])
 if not seq:return source,[],[]
 a=np.array(seq+[';'] if len(seq)%18 else seq).reshape(-1,18)
 prev=set();events=[]
 for row in a:
  if not row[0].strip().isdigit():continue
  t=10*int(row[0]);cur={' '.join(a[0,i].split()).casefold() for i in range(1,17) if row[i].strip()=='1'}
  cur={{'krypton glühlmape':'krypton glühlampe','gbm 10 re':'gbm 10re'}.get(n,n) for n in cur}
  for sign,change in [(1,cur-prev),(-1,prev-cur)]:
   events.extend((t,sign,n) for n in sorted(change))
  prev=cur
 if any(t<0 or t>=len(p) or not n for t,s,n in events) or prev:return source,[],[]
 edges=[]
 for s in [1,-1]:
  for i in find_peaks(s*np.diff(p,prepend=p[0]),height=5)[0]:
   edges.append((i,s,[p[i-1],np.ptp(p[i-1:i+2]),p[i]-p[i-1],p[i+1]-p[i-1]]))
 return source,events,edges
singles=[get_clip(f) for f in sorted(out.glob('single*.npz'))];doubles=[get_clip(f) for f in sorted(out.glob('double*.npz'))]
assert len(singles)==80 and len(doubles)==48
def roster(ev):return set(n for t,s,n in ev)
counts=collections.Counter(n for _,ev,_ in singles if len(roster(ev))==1 for n in roster(ev))
names=sorted(n for n,c in counts.items() if c>=2)
train=[c for c in singles if len(roster(c[1]))==1 and roster(c[1])<=set(names)]
test=[c for c in doubles if len(roster(c[1]))==2 and roster(c[1])<=set(names)]
prior=set(pd.read_csv(root/'lilacd_prior_pilot_names.csv').name)
assert not prior.intersection(c[0] for c in test)
models={}
for n in names:
 for s in [1,-1]:
  X=[];Y=[]
  for _,ev,edges in train:
   for i,sg,x in edges:
    if sg==s:X.append(x);Y.append(any(es==s and en==n and abs(et-i)<=1 for et,es,en in ev))
  models[n,s]=classifier(np.array(X),np.array(Y),True)
rows=[]
for name,ev,edges in test:
 calls=[]
 for (n,s),model in models.items():
  es=[(i,x) for i,sg,x in edges if sg==s]
  if es:
   for (i,_),score in zip(es,prob(model,np.array([x for _,x in es]))):
    if score>=.5:calls.append((i+2,s,n))
 state=set();left=list(ev)
 for t,s,n in sorted(calls):
  if (s==1)==(n in state):continue
  if s==1:state.add(n)
  else:state.remove(n)
  candidates=[e for e in left if e[1:]==(s,n) and abs(e[0]-t)<=5]
  hit=min(candidates,key=lambda e:abs(t-e[0])) if candidates else None
  if hit:left.remove(hit)
  rows.append((name,n,s,'correct' if hit else 'false',t/10,hit[0]/10 if hit else None))
 rows.extend((name,n,s,'missed',None,t/10) for t,s,n in left)
res=pd.DataFrame(rows,columns=['recording','appliance','direction','outcome','reported_s','relay_s'])
res.to_csv(out/'events.csv',index=False)
summary=pd.crosstab(res.direction,res.outcome).reindex(index=[1,-1],columns=['correct','missed','false'],fill_value=0);print(summary)
print('files',len(train),len(test),'names',len(names),len(set.union(*(roster(c[1]) for c in test))),'counts',counts)
pd.DataFrame([(c[0],split,'; '.join(sorted(roster(c[1]))),c in keep) for split,clips,keep in [('single',singles,train),('double',doubles,test)] for c in clips],columns=['source','split','appliances','included']).to_csv(out/'manifest.csv',index=False)
