from tracker import *

from scipy.ndimage import minimum_filter1d
m=next(x for x in apps if x.endswith("rice-cooker"));model=fit(m,[0,1,2]);levels,th=model[:2];pi=model[7]
switches=0;seconds=0
for d in range(3):
 mask,v=refs[m][d];ok=mask&training[d][0];pairs=ok[:-1]&ok[1:]
 switches+=np.count_nonzero(pairs&((v[1:]>th)!=(v[:-1]>th)));seconds+=pairs.sum()
rate=switches/(2*seconds*pi*(1-pi))
print('setup',switches,seconds,pi,rate,flush=True)
from scipy.signal import find_peaks
def paired(model,data,relaxation_rate,calls):
 levels,th,bm,recovery,det,cyc,haz,prior,_=model;g,F,end,edges=data
 resets=np.flatnonzero(~g & np.r_[True,g[:-1]])
 starts=np.flatnonzero(g&np.r_[True,~g[:-1]])+60;starts=starts[starts<86400];starts=starts[end[starts]&g[starts]]
 ev=[(i,0,0.) for i in resets]+[(i,3,v) for i,v in zip(starts,prob(recovery,F[starts]))]
 for k in (0,1):
  inds,x=edges[k]; ev.extend((i+7,1+k,0.) for i in inds[prob(det[k],x)>=.5] if i+7<86400 and g[i:i+8].all())
 ev.extend((s,4,0.) for s in calls)
 state=-1;before=-1;anchor=None;gap=None;hist=[(-1,-1)]
 for i,k,p0 in sorted(ev):
  if k==0:
   if state>=0:before=state;gap=i
   state=-1
  elif k==3:
   if state>=0:continue
   if cyc and before>=0 and anchor is not None and gap is not None:
    # Two-state continuous-time transition probability, summing over all switch counts.
    elapsed=max(0,i-gap)
    pr=prior+(before-prior)*np.exp(-relaxation_rate*elapsed)
    pr=np.clip(pr,.001,.999);pop=np.clip(prior,.001,.999)
    p0=p0*pr*(1-pop)/max(1e-12,p0*pr*(1-pop)+(1-p0)*(1-pr)*pop)
   state=int(p0>=.5)
   if state!=before or anchor is None:anchor=i
  else:
   new=int(k in (1,4))
   if state!=new:anchor=i
   state=new
  hist.append((i,state))
 hh=np.array(hist);state=hh[np.searchsorted(hh[:,0],np.arange(86400),'right')-1,1]
 return np.choose(state+1,[0,*levels]),state>=0

def rawday(d,react):
 a=st+d*86400000;b=a+86400000
 vals=[]
 for day in [utc(a),utc(b)]:
  ts,y=chunk(day,meters[0],'reactive_power' if react else 'active_power');l,r=np.searchsorted(ts,[a,b]);vals.append(y[l:r])
 return np.concatenate(vals)
def tight(d):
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
  inds=find_peaks(sign*np.r_[0,np.diff(p)],height=5,distance=4)[0];inds=inds[(inds>=2)&(inds<86398)];inds=inds[ag[inds-2]&ag[inds-1]&ag[inds]&ag[inds+1]]
  if not len(inds):edges.append((inds,np.empty((0,24))));continue
  lr=np.searchsorted(t,start+1000*(inds[:,None]+[-1,0]))
  anchor=np.array([t[a+1+np.argmax(sign*np.diff(y[a:b+1]))] for a,b in lr])
  keep=np.ones(len(inds),bool)
  for ts,exposure in [(t,ag),(qt,qg)]:
   # Original canonical values before the day reader replaces invalid markers.
   raw=rawday(d,ts is qt)
   bad=np.r_[0,np.cumsum((np.diff(ts)>100)|~np.isfinite(raw[:-1]+raw[1:]))]
   a=np.searchsorted(ts,anchor-3000,'right')-1;b=np.searchsorted(ts,anchor+6000)
   keep&=(a>=0)&(b<len(ts))&(bad[np.clip(a,0,len(ts)-1)]==bad[np.minimum(b,len(ts)-1)])
  inds=inds[keep];anchor=anchor[keep]
  grid=anchor[:,None]+np.arange(-45,91)*1000/15;fs=[]
  for ts,ys in [(t,y),(qt,qy)]:
   v=np.interp(grid.ravel(),ts,ys).reshape(grid.shape);pre=np.median(v[:,:30],axis=1)
   fs.extend([pre,np.median(v[:,75:120],axis=1),np.ptp(v,axis=1),np.std(v[:,:30],axis=1),np.std(v[:,75:120],axis=1)])
   fs.extend([np.median(v[:,a:b],axis=1)-pre for a,b in [(44,46),(46,49),(49,53),(53,60),(60,75),(75,90),(90,120)]])
  edges.append((inds,np.column_stack(fs)))
 return good,F,end,edges

L=levels[1]-levels[0]

apps=[m];models={}
rows=[]
for d in range(3,high+1):
 date=local(st+d*86400000);base=st+d*86400000;data=tight(d);g=data[0];_,_,t,y=read(d,meters[0])
 fall=find_peaks(y[:-4]-y[4:],height=.65*L,distance=7)[0]+4
 calls={}
 for i in fall:
  a=t[i];ix=np.searchsorted(t,a+np.array([-1200,-400,180,450,1900,2900]))
  if ix[-1]>=len(t) or t[ix[0]]>a-1100:continue
  if max(np.diff(t[ix[0]:ix[-1]+1]),default=999)>100:continue
  u,w,b,c,e,f=ix
  pre=np.median(y[u:w]);bottom=np.median(y[b:c]);post=np.median(y[e:f])
  if not (.7*L<=pre-bottom<=1.3*L and abs(post-pre)<=.18*L):continue
  above=np.flatnonzero(y[c:e]>=pre-.25*L)
  if not len(above):continue
  rt=t[c+above[0]];lag=(rt-a)/1000
  if not .55<=lag<=1.8:continue
  s=int(np.ceil((rt-base)/1000))+8
  if s>=86400 or not data[0][max(0,int((a-base)//1000)-2):s+1].all():continue
  if calls and s-max(calls)<=2:continue
  calls[s]=dict(second=s,return_second=(rt-base)/1000)
 ev=list(calls.values())
 for r in ev:
  s=r['second'];rt=base+round(r['return_second']*1000)
  def segment(a,b):
   i,j=np.searchsorted(t,[a,b]);return y[i:j]
  hi=np.median(segment(rt+400,rt+1000));last=np.median(segment(base+s*1000-400,base+s*1000))
  # Require a heater-sized downward step AND a low aggregate level at commit.
  wave=segment(rt+400,base+s*1000);step=max(wave[:-4]-wave[4:],default=0)
  veto=step>=.65*L and hi-last>=.65*L
  r['veto']=str(int(veto))
 q,known=paired(model,data,rate,[int(r['second']) for r in ev if r['veto']=='0'])
 native=[]
 for k in [0,1]:
  inds,x=data[3][k];hits=[]
  for i in inds[prob(model[4][k],x)>=.5]:
   if i+7>=86400 or not g[i:i+7].all():continue
   a,b=np.searchsorted(t,base+1000*np.array([i-1,i]));j=a+1+np.argmax((1-2*k)*np.diff(y[a:b+1]));u=(t[j]-base)/1000;hits.append((u,i+7))
  native.append(np.array(hits).reshape(-1,2))
 credited=np.zeros(86400)
 for r in ev:
  if r['veto']!='1':continue
  s=int(r['second']);rise,fall=native;pos=rise[(rise[:,0]>=s)&(rise[:,1]<=s+60)]
  if not len(pos):continue
  u,c=pos[0]
  if not g[s:int(c)].all():continue
  ff=fall[(fall[:,0]>u)&(fall[:,0]<c)];end=min(c,ff[0,0]) if len(ff) else c
  ii=np.arange(int(u),int(np.ceil(end)));credited[ii]=np.maximum(credited[ii],np.minimum(ii+1,end)-np.maximum(ii,u))
 credited*=q==levels[0]
 for n in apps:
  pp,kk=(q+credited*L,known) if n==m else run(models[n],orig)
  mask,v,*_=read(d,n);ok=mask&g
  rows.append([h,date,n,ok.sum()/3600,kk[ok].mean() if ok.any() else 0,v[ok].sum()/36e5,pp[ok].sum()/36e5])
with open(f'{h}/rice.csv','w') as f:
 w=csv.writer(f);w.writerow(['home','day','meter','hours','availability','ref','estimate']);w.writerows(rows)
