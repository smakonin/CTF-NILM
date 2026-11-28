from setup_active import *
from scipy.signal import find_peaks
meters[:]=['00_total',meter]
A=[]; H=[]; D=[]; periods=[]
for d in range(3):
 st=s+d*86400000
 setup=daydata(st)
 if setup is None:
  print("Unavailable refrigerator setup",h,meter,d)
  sys.exit(0)
 ok,(t,y,one,_,fr),ag=setup
 eligible=np.convolve(ok.astype(int),np.ones(15,int),'same')==15
 # original window k-6 through k+8
 eligible=np.r_[eligible[1:],False]
 starts=np.flatnonzero((fr[1:]>75)&(fr[:-1]<=75))+1
 starts=np.array([k for k in starts if eligible[k] and (fr[k-4:k]<=75).all() and (fr[k:k+5]>75).all()])
 delta=np.r_[0,np.diff(one)]; cand=find_peaks(delta,height=25,distance=5)[0];cand=cand[eligible[cand]]
 l,r=np.searchsorted(t,st+1000*(cand-1)),np.searchsorted(t,st+1000*cand)
 ix=np.array([a+1+np.argmax(np.diff(y[a:b+1])) for a,b in zip(l,r)],dtype=int)
 waves=[np.interp((t[ix,None]+np.arange(-45,91)*1000/15).ravel(),t,y).reshape(len(ix),136),one[cand[:,None]+np.arange(-3,7)]]
 for v,n in zip(waves,[45,3]):
  v-=np.median(v[:,:n],axis=1)[:,None];v/=np.maximum(1e-9,np.linalg.norm(v,axis=1))[:,None]
 # candidate spacing >=5 seconds, disjoint +/-2s matching regions; reference starts separated by >=9s
 label=np.isin(cand[:,None]+np.arange(-2,3),starts).any(axis=1)
 dates=[datetime.fromtimestamp(x/1000,timezone.utc).strftime('%Y%m%d') for x in [st,st+86400000]]
 rt,ry=map(np.concatenate,zip(*(chunk(dt,meter) for dt in dates)))
 pv=[]
 for k in starts:
  windows=[np.median(ry[slice(*np.searchsorted(rt,st+1000*(k+np.array(offset))))]) for offset in [(2,5),(1,4),(3,5)]]
  match=np.flatnonzero(abs(cand-k)<=2)
  pv.append((k,*windows,int(match[0]) if len(match) else -1))
 periods.append(pv)
 # Mirror the start detector on falling aggregate edges.
 falls=find_peaks(-delta,height=25,distance=5)[0];falls=falls[eligible[falls]]
 fl,fu=np.searchsorted(t,st+1000*(falls-1)),np.searchsorted(t,st+1000*falls)
 fi=np.array([a+1+np.argmin(np.diff(y[a:b+1])) for a,b in zip(fl,fu)],dtype=int)
 fw=np.interp((t[fi,None]+np.arange(-45,91)*1000/15).ravel(),t,y).reshape(len(fi),136)
 pre=np.median(fw[:,:30],axis=1);post=np.median(fw[:,75:120],axis=1)
 x=np.column_stack([pre,post,post-pre,y[fi]-y[fi-1],np.percentile(fw,95,axis=1)-np.percentile(fw,5,axis=1),np.std(fw[:,:30],axis=1),np.std(fw[:,75:120],axis=1),*[np.median(fw[:,a:b],axis=1)-pre for a,b in [(45,48),(48,53),(53,60),(60,75),(90,120)]]])
 ref=np.interp((t[fi,None]+np.arange(-45,91)*1000/15).ravel(),rt,ry).reshape(len(fi),136)
 bef=np.median(ref[:,:30],axis=1);aft=np.median(ref[:,75:120],axis=1)
 A.append((x,(bef>75)&(aft<=10),(bef-aft>=25)&(aft>75),bef,aft))
 fw-=np.median(fw[:,:45],axis=1)[:,None];fw/=np.maximum(np.linalg.norm(fw,axis=1)[:,None],1e-9)
 ends=np.flatnonzero((fr[:-1]>75)&(fr[1:]<=75))+1
 ends=np.array([k for k in ends if eligible[k] and (fr[k-4:k]>75).all() and (fr[k:k+5]<=75).all()])
 off=np.isin(falls[:,None]+np.arange(-2,3),ends).any(axis=1)
 H.append((t[ix],t[fi],fw,off,len(ends),ag,st))
 D.append((waves,label,len(starts),ok.sum(),eligible.sum()))
 print(d,len(cand),label.sum(),len(starts),ok.sum(),eligible.sum())

from setup_reactive import chunk as qchunk
from sklearn.ensemble import RandomForestClassifier
labels=[];X=[];T=[];V=[]

for d in range(3):
 fd=H[d][1]; dates=[datetime.fromtimestamp((H[d][6]+off)/1000,timezone.utc).strftime('%Y%m%d') for off in [0,86399999]]
 grid=fd[:,None]+np.arange(-45,91)*1000/15
 qt,qy=map(np.concatenate,zip(*(qchunk(dt,'00_total') for dt in dates)))
 ix=np.clip(np.searchsorted(qt,grid,'right')-1,0,len(qt)-2)
 qb=np.r_[0,np.cumsum((np.diff(qt)>100)|~np.isfinite(qy[:-1]+qy[1:]))]
 assert np.all(qb[ix[:,-1]+1]==qb[ix[:,0]])
 wave=np.interp(grid.ravel(),qt,qy).reshape(grid.shape);b=np.median(wave[:,:30],axis=1);a=np.median(wave[:,75:120],axis=1)
 Q=np.column_stack([b,a,a-b,*[np.median(wave[:,i:j],axis=1)-b for i,j in [(45,48),(48,53),(53,60),(60,75),(90,120)]]])
 X.append([A[d][0],np.column_stack((A[d][0],Q))])
def pred(train,d,r):
 if not len(X[d][r]):return np.empty(0)
 x=np.concatenate([X[k][r] for k in train]);z=np.concatenate([H[k][3] for k in train])
 if not z.any():return np.zeros(len(X[d][r]))
 if z.all():return np.ones(len(X[d][r]))
 return RandomForestClassifier(n_estimators=160,max_depth=6,min_samples_leaf=4,class_weight='balanced',random_state=7,n_jobs=1).fit(x,z).predict_proba(X[d][r])[:,1]
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score,balanced_accuracy_score,confusion_matrix
from threadpoolctl import threadpool_limits
threadpool_limits(1)
meters[:]=['00_total',meter]; ds=[]; levels=[]
for d in range(3):
 st=s+d*86400000; setup=daydata(st)
 if setup is None:
  print("Unavailable refrigerator setup",h,meter,d)
  sys.exit(0)
 ok,(t,y,one,_,fr),ag=setup
 sec=(t-st)//1000
 n=np.bincount(sec,minlength=86400);avg=np.bincount(sec,weights=y,minlength=86400)/np.maximum(1,n)
 lo=np.full(86400,np.inf);hi=-lo.copy();np.minimum.at(lo,sec,y);np.maximum.at(hi,sec,y)
 width=np.where(n,hi-lo,0);ix=np.arange(60,86400)
 # exclusive endpoint: entire immediately preceding second is included
 def mean(x,k):
  c=np.r_[0,np.cumsum(x)];return (c[ix]-c[ix-k])/k
 valid=(mean(ag.astype(int),60)==1)&ok[ix-1]
 x=np.column_stack([avg[ix-1],width[ix-1],*[mean(avg,k) for k in (5,15,60)],*[mean(width,k) for k in (5,15,60)],avg[ix-1]-avg[ix-6],avg[ix-1]-avg[ix-16],mean(avg**2,60)-mean(avg,60)**2])
 levels.append(fr[valid.nonzero()[0]+59] if False else fr[ok & (fr>75)])
 ds.append((x,fr[ix-1]>75,valid,ix))
import setup_reactive as qi
qi.meters[:]=['00_total',meter]; qds=[]
for d in range(3):
 st=s+d*86400000; ok,(t,y,one,_,fr),ag=qi.daydata(st)
 sec=(t-st)//1000
 n=np.bincount(sec,minlength=86400);avg=np.bincount(sec,weights=y,minlength=86400)/np.maximum(1,n)
 lo=np.full(86400,np.inf);hi=-lo.copy();np.minimum.at(lo,sec,y);np.maximum.at(hi,sec,y)
 width=np.where(n,hi-lo,0);ix=np.arange(60,86400)
 # exclusive endpoint: entire immediately preceding second is included
 def mean(x,k):
  c=np.r_[0,np.cumsum(x)];return (c[ix]-c[ix-k])/k
 valid=(mean(ag.astype(int),60)==1)&ok[ix-1]
 x=np.column_stack([avg[ix-1],width[ix-1],*[mean(avg,k) for k in (5,15,60)],*[mean(width,k) for k in (5,15,60)],avg[ix-1]-avg[ix-6],avg[ix-1]-avg[ix-16],mean(avg**2,60)-mean(avg,60)**2])
 qds.append((x,mean(ag.astype(int),60)==1))
rows=[]

import full_active as P,full_reactive as Q
from sklearn.ensemble import RandomForestClassifier
def read(m,st,module=P):
 module.meters[:]=[m];data=module.daydata(st)
 if data is None:return None
 ag,(t,y,one,means),_=data
 return t,y,one,ag,means(y)
def threshold(v,y,total):
 assert len(v) and y.any(), 'No observed training examples for detector threshold';idx=np.argsort(-v);sv=v[idx];f=2*np.cumsum(y[idx])/(np.arange(len(v))+1+total)
 return sv[np.argmax(np.where(np.r_[np.diff(sv)!=0,True],f,-1))]
tr=[0,1,2]
def startscore(teachers,j):
 examples=np.concatenate([D[k][0][0][D[k][1]] for k in teachers]);
 if not len(examples):return np.full(len(D[j][1]),-1.0)
 u=np.median(examples,axis=0);return D[j][0][0]@(u/np.linalg.norm(u))
other=lambda j:[k for k in tr if k!=j]
scut=threshold(np.concatenate([startscore(other(j),j) for j in tr]),np.concatenate([D[j][1] for j in tr]),sum(D[j][2] for j in tr))
thr=threshold(np.concatenate([pred(other(j),j,1) for j in tr]),np.concatenate([H[j][3] for j in tr]),sum(H[j][4] for j in tr))
forest=RandomForestClassifier(n_estimators=160,max_depth=6,min_samples_leaf=4,class_weight='balanced',random_state=7,n_jobs=1).fit(np.concatenate([xx[1] for xx in X]),np.concatenate([h[3] for h in H]))
ztrain=np.concatenate([ds[j][1][ds[j][2]] for j in tr])
train2=np.concatenate([np.column_stack((ds[j][0],qds[j][0]))[ds[j][2]] for j in tr])
alt=HistGradientBoostingClassifier(max_iter=70,max_leaf_nodes=15,early_stopping=False,random_state=1).fit(train2[::3],ztrain[::3])
trainwatts=np.concatenate([v[1][-1][v[0]] for v in [daydata(H[j][6]) for j in tr]])
low,high=[np.mean(trainwatts[(trainwatts>75)==k]) for k in [0,1]];typical=np.median(trainwatts[trainwatts>75])
template=np.median(np.concatenate([D[j][0][0][D[j][1]] for j in tr]),axis=0);template/=np.linalg.norm(template)
durations=[];exits=[]
for j in tr:
 select=(startscore(other(j),j)>=scut)&D[j][1]
 mask,(_,_,_,_,meter_watts),_=daydata(H[j][6])
 for edge in H[j][0][select]:
  sec0=int((edge-H[j][6])//1000)
  near=[n for n in range(max(1,sec0-2),min(86399,sec0+4)) if mask[n-1:n+1].all() and meter_watts[n-1]<=75<meter_watts[n]]
  if not near:continue
  n=min(near,key=lambda k:abs(k-sec0));end=n+1
  while end<86400 and mask[end] and meter_watts[end]>75:end+=1
  durations.append(end-n);exits.append(end<86400 and mask[end])
assert durations,"No matched durations from setup for memory model"
dur=np.array(durations);ex=np.array(exits); pooled=(sum(ex)+1)/(sum(dur)+300)
def hazard_age(age):
 band=int(age//300)*300; exposure=np.clip(dur-band,0,300).sum()
 return (sum(ex&(dur>band)&(dur<=band+300))+300*pooled)/(exposure+300)
# Residual lifetime following a left-censored active observation, assuming
# observation at a random point within an ON duration.
limit=int(np.ceil(max(dur)/300)*300+300);hz=np.array([hazard_age(v) for v in range(0,limit,300)]).repeat(300)
S=np.exp(-np.r_[0,np.cumsum(hz)]);tail=S[-1]/(-np.expm1(-pooled))
residual=np.r_[np.cumsum(S[:-1][::-1])[::-1]+tail,tail]
def log_remaining(k):
 return np.log(residual[min(k,limit)])-pooled*max(0,k-limit)
def recoveryfeatures(t,y,st):
 sec=(t-st)//1000
 n=np.bincount(sec,minlength=86400);avg=np.bincount(sec,weights=y,minlength=86400)/np.maximum(1,n)
 lo=np.full(86400,np.inf);hi=-lo.copy();np.minimum.at(lo,sec,y);np.maximum.at(hi,sec,y)
 width=np.where(n,hi-lo,0);ix=np.arange(60,86400)
 # exclusive endpoint: entire immediately preceding second is included
 def mean(x,k):
  c=np.r_[0,np.cumsum(x)];return (c[ix]-c[ix-k])/k
 x=np.column_stack([avg[ix-1],width[ix-1],*[mean(avg,k) for k in (5,15,60)],*[mean(width,k) for k in (5,15,60)],avg[ix-1]-avg[ix-6],avg[ix-1]-avg[ix-16],mean(avg**2,60)-mean(avg,60)**2])
 return x

def fridge(inp,react,st):
 t,y,one,ag,_=inp;qt,qy,_,qag,_=react;ag=ag&qag
 eligible=np.r_[np.convolve(ag.astype(int),np.ones(15,int),'same')[1:]==15,False];delta=np.r_[0,np.diff(one)]
 cand=find_peaks(delta,height=25,distance=5)[0];cand=cand[eligible[cand]]
 l,r=np.searchsorted(t,st+1000*(cand-1)),np.searchsorted(t,st+1000*cand)
 ix=np.array([a+1+np.argmax(np.diff(y[a:b+1])) for a,b in zip(l,r)],dtype=int)

 wav=np.interp((t[ix,None]+np.arange(-45,91)*1000/15).ravel(),t,y).reshape(len(ix),136)
 wav-=np.median(wav[:,:45],axis=1)[:,None];sc=wav@template/np.maximum(np.linalg.norm(wav,axis=1),1e-9)
 falls=find_peaks(-delta,height=25,distance=5)[0];falls=falls[eligible[falls]]
 fl,fu=np.searchsorted(t,st+1000*(falls-1)),np.searchsorted(t,st+1000*falls)
 fi=np.array([a+1+np.argmin(np.diff(y[a:b+1])) for a,b in zip(fl,fu)],dtype=int)
 fw=np.interp((t[fi,None]+np.arange(-45,91)*1000/15).ravel(),t,y).reshape(len(fi),136)
 pre=np.median(fw[:,:30],axis=1);post=np.median(fw[:,75:120],axis=1)
 x=np.column_stack([pre,post,post-pre,y[fi]-y[fi-1],np.percentile(fw,95,axis=1)-np.percentile(fw,5,axis=1),np.std(fw[:,:30],axis=1),np.std(fw[:,75:120],axis=1),*[np.median(fw[:,a:b],axis=1)-pre for a,b in [(45,48),(48,53),(53,60),(60,75),(90,120)]]])

 grid=t[fi,None]+np.arange(-45,91)*1000/15
 wave=np.interp(grid.ravel(),qt,qy).reshape(grid.shape);b=np.median(wave[:,:30],axis=1);a=np.median(wave[:,75:120],axis=1)
 Q=np.column_stack([b,a,a-b,*[np.median(wave[:,i:j],axis=1)-b for i,j in [(45,48),(48,53),(53,60),(60,75),(90,120)]]])

 c=forest.predict_proba(np.column_stack((x,Q)))[:,1]>=thr
 gapq=alt.predict_proba(np.column_stack((recoveryfeatures(t,y,st),recoveryfeatures(qt,qy,st))))[:,1]
 extend=memory=variant=1;veto=0
 first_active=None;onset=None;last_active=None;active_prior=ztrain.mean()
 ev=[(x+6000,1,i) for i,x in enumerate(t[ix]) if sc[i]>=scut]+[(x+6000,2,i) for i,x in enumerate(t[fi]) if c[i]]
 ev += [(st+k*1000,0,k) for k in np.flatnonzero(~ag & np.r_[True,ag[:-1]])]
 ev += [(st+(k+60)*1000,3,k+60) for k in np.flatnonzero(ag & ~np.r_[True,ag[:-1]]) if k+60<86400 and ag[k:k+61].all()]
 state=-1;pending=False;anchor=np.nan;hist=[(st-1,-1)];lastgap=-np.inf
 for tm,k,i in sorted(ev):
  if k in [1,2] and tm-6000<=lastgap:continue
  if k==0 and state==1:last_active=tm
  if k==0:pending=bool(variant) or state==1 or (pending and state==-1);state=-1;lastgap=tm
  elif k==3:
   q=gapq[i-60];surv=None
   if memory and pending and state==-1 and onset is not None and last_active is not None:
    ages=np.arange((last_active-onset)/1000,(tm-onset)/1000,1)
    bands,cnt=np.unique(np.floor(ages/300).astype(int),return_counts=True)
    surv=np.exp(-sum(n*hazard_age(b*300) for b,n in zip(bands,cnt)))
    odds=q/(1-q)*surv/max(1e-12,1-surv)*(1-active_prior)/active_prior
    q=odds/(1+odds)
   if extend and pending and state==-1 and onset is None and first_active is not None and last_active is not None:
    a=int((last_active-first_active)/1000);b=int((tm-first_active)/1000)
    surv=np.exp(log_remaining(b)-log_remaining(a))
    odds=q/(1-q)*surv/max(1e-12,1-surv)*(1-active_prior)/active_prior
    q=odds/(1+odds)
   if pending and state==-1 and q>=.5:
    if onset is None and first_active is None:first_active=tm
    state=1;anchor=np.median(y[slice(*np.searchsorted(t,tm+np.array([-5000,0])))])-typical
   elif variant and pending and state==-1:state=0;onset=None;last_active=None;first_active=None
   pending=False
  elif k==1:
   onset=tm-6000;last_active=None;first_active=None
   if state!=1:anchor=np.median(y[slice(*np.searchsorted(t,tm+np.array([-9000,-7000])))])
   state=1;pending=False
  else:
   if veto and state==1 and A[d][0][i,1]-anchor>5:continue
   state=0;pending=False;onset=None;last_active=None;first_active=None
  hist.append((tm,state))

 h=np.array(hist);return h[np.searchsorted(h[:,0],st+np.arange(86400)*1000,'right')-1,1]

rows=[]
for d in range(3,17):
 st=s+d*86400000;day=datetime.fromtimestamp(st/1000,timezone(timedelta(hours=9))).date().isoformat()
 inp=read('00_total',st);react=read('00_total',st,Q);ref=read(meter,st)
 if inp is None or react is None or ref is None or not (inp[3]&ref[3]).any():rows.append([day,0,0,0,0]);continue
 states=fridge(inp,react,st);ok=inp[3]&ref[3]
 rows.append([day,ok.sum()/3600,(states[ok]>=0).mean(),ref[4][ok].sum()/36e5,np.choose(states[ok]+1,[0,low,high]).sum()/36e5])
with (Path.cwd()/(h+'_'+meter)/'results.csv').open('w') as fp:
 wr=csv.writer(fp);wr.writerow(['Seoul_day','matched_hours','availability','reference_kWh','estimate_kWh']);wr.writerows(rows)
