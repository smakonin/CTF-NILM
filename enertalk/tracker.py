from inputs import *
from sklearn.ensemble import HistGradientBoostingClassifier,RandomForestClassifier
from sklearn.cluster import KMeans
from scipy.signal import find_peaks
from threadpoolctl import threadpool_limits
threadpool_limits(1)
out=B/'unified_pq'
def features(d):
 start=st+86400000*d
 ag,p,t,y=read(d,meters[0]);qg,q,qt,qy=read(d,meters[0],'reactive_power')
 good=ag&qg
 def window(v):return np.diff(np.r_[0,np.cumsum(np.nan_to_num(v))][np.maximum(0,np.arange(86401)-0)]) if False else np.r_[0,np.cumsum(v)]
 def trailing(v,n):
  c=window(v);ix=np.arange(86400);return (c[ix]-c[np.maximum(0,ix-n)])/n
 end=trailing(good,60)==1
 recovery=[]
 for v,ts,ys in [(p,t,y),(q,qt,qy)]:
  sec=(ts-start)//1000;l=np.full(86400,np.inf);u=-l.copy();np.minimum.at(l,sec,ys);np.maximum.at(u,sec,ys);spread=np.where(np.isfinite(l),u-l,0)
  for k in [1,5,15,60]:recovery.extend([trailing(v,k),trailing(spread,k)])
  recovery.append(np.maximum(0,trailing(v*v,60)-trailing(v,60)**2))
 F=np.column_stack(recovery)
 valid=np.r_[np.convolve(good.astype(int),np.ones(15,int),'same')[1:]==15,False]
 edges=[]
 for sign in [1,-1]:
  inds=find_peaks(sign*np.r_[0,np.diff(p)],height=5,distance=4)[0];inds=inds[valid[inds]]
  if not len(inds):edges.append((inds,np.empty((0,24))));continue
  lr=np.searchsorted(t,start+1000*(inds[:,None]+[-1,0]))
  anchor=np.array([t[a+1+np.argmax(sign*np.diff(y[a:b+1]))] for a,b in lr])
  grid=anchor[:,None]+np.arange(-45,91)*1000/15;fs=[]
  for ts,ys in [(t,y),(qt,qy)]:
   v=np.interp(grid.ravel(),ts,ys).reshape(grid.shape);pre=np.median(v[:,:30],axis=1)
   fs.extend([pre,np.median(v[:,75:120],axis=1),np.ptp(v,axis=1),np.std(v[:,:30],axis=1),np.std(v[:,75:120],axis=1)])
   fs.extend([np.median(v[:,a:b],axis=1)-pre for a,b in [(44,46),(46,49),(49,53),(53,60),(60,75),(75,90),(90,120)]])
  edges.append((inds,np.column_stack(fs)))
 return good,F,end,edges
training=[features(i) for i in range(3)]
apps=[m for m in meters[1:] if not m.endswith('_fridge')] # ordinary fridge already ran with P+Q and duration
refs={m:[read(i,m)[:2] for i in range(3)] for m in apps}
def fit(m,days):
 yy=np.concatenate([refs[m][d][1][refs[m][d][0]&training[d][0]] for d in days])
 if len(yy)<2:return None
 # Two setup-derived power states; use sorted samples to retain rare high values.
 uniq,counts=np.unique(np.round(yy,1),return_counts=True)
 if len(uniq)>1:
  km=KMeans(2,n_init=1,random_state=7,init=np.array([[uniq[0]],[np.percentile(yy,99.9) if np.percentile(yy,99.9)>uniq[0] else uniq[-1]]])).fit(uniq[:,None],sample_weight=counts)
  threshold=km.cluster_centers_.mean()
 else:threshold=uniq[0]+1
 levels=[yy[yy<=threshold].mean(),yy[yy>threshold].mean() if np.any(yy>threshold) else yy.mean()]
 x=[];lab=[];edgeX=[[],[]];edgeY=[[],[]];recur=[];dur=[[],[]];done=[[],[]]
 for d in days:
  good,F,end,edges=training[d];mask,v=refs[m][d];valid=mask&good;on=v>threshold
  use=np.flatnonzero(end&np.r_[False,valid[:-1]])[::3];x.append(F[use]);lab.append(on[use-1])
  ep=np.r_[False,valid[:-1]]&valid&(on!=np.roll(on,1))
  for k in [0,1]:
   dest=not k;actual=np.flatnonzero(ep&(on==dest));inds,fx=edges[k]
   ok=np.r_[np.convolve(valid.astype(int),np.ones(7,int),'same')==7]
   edgeX[k].append(fx[ok[inds]]);edgeY[k].append(np.isin(inds[ok[inds],None]+np.arange(-2,3),actual).any(axis=1))
  boundaries=np.flatnonzero(np.r_[True,valid[1:]!=valid[:-1]]|ep)
  for i,j in zip(boundaries,np.r_[boundaries[1:],86400]):
   if valid[i] and ep[i]:
    state=int(on[i]);dur[state].append(j-i);done[state].append(j<86400 and valid[j])
  # Repeated rising changes inside uninterrupted setup data, with comparable spacing.
  rises=np.flatnonzero(ep&on); intervals=np.diff(rises);bad=np.r_[0,np.cumsum(~valid)]
  keep=(bad[rises[1:]]==bad[rises[:-1]])&(intervals>=10)
  if keep.sum()>=3:
   periods=intervals[keep];med=np.median(periods);recur.append((d,med,np.mean((periods>=med*.7)&(periods<=med*1.3))))
 cyc='fridge' in m or sum(f>=.6 for _,_,f in recur)>=2
 def classify(xx,zz,edge):
  if not len(zz) or len(np.unique(zz))<2:return float(np.mean(zz)) if len(zz) else 0.
  clf=(RandomForestClassifier(n_estimators=60,max_depth=6,min_samples_leaf=3,random_state=7,n_jobs=1) if edge else HistGradientBoostingClassifier(max_iter=65,max_leaf_nodes=15,early_stopping=False,random_state=1))
  return clf.fit(xx,zz)
 recovery=classify(np.concatenate(x),np.concatenate(lab),False)
 detectors=[classify(np.concatenate(edgeX[i]),np.concatenate(edgeY[i]),True) for i in (0,1)]
 # Age-dependent one-second exit probabilities with right-censored setup durations.
 hazard=[]
 for state in (0,1):
  arr=np.asarray(dur[state],int);terminal=np.asarray(done[state],bool);rate=(sum(terminal)+1)/(arr.sum()+300)
  grid=np.arange(0,max(arr,default=0)+301,300)
  hz=np.array([(sum(terminal&(arr>b)&(arr<=b+300))+300*rate)/(np.clip(arr-b,0,300).sum()+300) for b in grid])
  hazard.append((hz,rate))
 return levels,threshold,yy.mean(),recovery,detectors,cyc,hazard,float(np.mean(yy>threshold)),recur
def prob(clf,X):return (np.full(len(X),clf) if isinstance(clf,float) else clf.predict_proba(X)[:,1]) if len(X) else np.empty(0)
def run(model,data):
 levels,th,bm,recovery,det,cyc,haz,prior,_=model;g,F,end,edges=data
 resets=np.flatnonzero(~g & np.r_[True,g[:-1]])
 starts=np.flatnonzero(g&np.r_[True,~g[:-1]])+60;starts=starts[starts<86400];starts=starts[end[starts]&g[starts]]
 ev=[(i,0,0.) for i in resets]+[(i,3,v) for i,v in zip(starts,prob(recovery,F[starts]))]
 for k in (0,1):
  inds,x=edges[k]; ev.extend((i+7,1+k,0.) for i in inds[prob(det[k],x)>=.5] if i+7<86400 and g[i:i+8].all())
 state=-1;before=-1;anchor=None;gap=None;hist=[(-1,-1)]
 for i,k,p0 in sorted(ev):
  if k==0:
   if state>=0:before=state;gap=i
   state=-1
  elif k==3:
   if state>=0:continue
   if cyc and before>=0 and anchor is not None and gap is not None:
    hz,rate=haz[before];a=max(0,gap-anchor);b=max(a,i-anchor);idx=np.arange(a//300,b//300+1)
    lengths=np.maximum(0,np.minimum(b,(idx+1)*300)-np.maximum(a,idx*300))
    surv=np.exp(-np.dot(lengths,np.where(idx<len(hz),hz[np.minimum(idx,len(hz)-1)],rate)))
    pr=surv if before else 1-surv
    pr=np.clip(pr,.001,.999);pop=np.clip(prior,.001,.999)
    p0=p0*pr*(1-pop)/max(1e-12,p0*pr*(1-pop)+(1-p0)*(1-pr)*pop)
   state=int(p0>=.5)
   if state!=before or anchor is None:anchor=i
  else:
   new=int(k==1)
   if state!=new:anchor=i
   state=new
  hist.append((i,state))
 hh=np.array(hist);state=hh[np.searchsorted(hh[:,0],np.arange(86400),'right')-1,1]
 return np.choose(state+1,[0,*levels]),state>=0
