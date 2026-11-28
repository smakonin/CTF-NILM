from pathlib import Path
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt, matplotlib.dates as md
from matplotlib.patches import Patch
plt.rcParams.update({'font.family':'Times New Roman','font.size':9,'pdf.fonttype':42})
daily=pd.read_csv('fan-daily-figure.csv',parse_dates=['date'])
fans=sorted(daily.fan.unique())
data=pd.read_csv('fan-run-figure.csv',parse_dates=['local_start'])
runs=[]
for (m,t,duration),group in data.groupby(['fan','local_start','duration_s']):
    x=np.arange(group.from_s.min(),group.until_s.max())
    states=[]
    for method in ['Meter','CTF-NILM','Shift benchmark','Hart85']:
        a=np.full(len(x),-99)
        for row in group[group.method==method].itertuples():
            a[(x>=row.from_s)&(x<row.until_s)]=row.state
        assert np.isin(a,[-1,0,1]).all()
        states.append(a)
    runs.append((m,t,duration,x,states,None))
colors=['#252525','#0072B2','#D55E00','#6A4595']
F,axes=plt.subplots(4,1,figsize=(6.3,4.4),sharex=True,gridspec_kw={'height_ratios':[3,1,3,1]},layout='constrained')
for i,m in enumerate(fans):
 v=daily[daily.fan==m];ax,bar=axes[2*i:2*i+2]
 for j,k in enumerate(v.columns[3:]):ax.plot(v.date,v[k],label=k,marker=['o','s','^','x'][j],ms=3,lw=1,color=colors[j],alpha=.9)
 ax.set_title('Exhaust Fan '+m.split('-')[1],loc='left',fontsize=10);ax.set_ylabel('kWh');ax.grid(axis='y',alpha=.22)
 bar.bar(v.date,v.observed_s/864,width=.85,color='#77918e');bar.set_ylim(0,100);bar.set_yticks([0,100]);bar.set_ylabel('Cov. %');bar.set_xlim(v.date.min()-pd.Timedelta(days=.6),v.date.max()+pd.Timedelta(days=.6))
axes[0].legend(ncol=4,fontsize=8,loc='upper left');axes[-1].xaxis.set_major_formatter(md.DateFormatter('%d %b'));axes[-1].set_xlabel('Local evaluation date, 2018');F.savefig('fan-daily.pdf');plt.close(F)
F,axs=plt.subplots(2,2,figsize=(6.25,4.1),layout='constrained');record=[]
for ax,(m,t,dur,x,states,rec) in zip(axs.flat,sorted(runs,key=lambda row:row[1])):
 for j,arr in enumerate(states):
  for a,b in zip((br:=np.r_[0,np.flatnonzero(np.diff(arr))+1,len(arr)])[:-1],br[1:]):
   val=arr[a];c={0:'#dde1e3',1:'#006783',-1:'#c99047'}[val];ax.barh(3-j,b-a,left=x[a],height=.72,color=c)
   record.append([m,t,dur,['Meter','CTF-NILM','Shift benchmark','Hart85'][j],x[a],x[b-1]+1,val])
 ax.axvline(0,color='black',lw=.65,ls=':');ax.axvline(dur,color='black',lw=.65,ls=':');ax.set_xlim(x[0],x[-1]+1);ax.set_yticks(range(4),['Hart85','Shift','CTF-NILM','Meter']);ax.set_title(f"Fan {m.split('-')[1]}   {t:%d %b %H:%M:%S}\nMetered ON duration {dur:,} s",fontsize=9);ax.set_xlabel('Seconds from metered start',fontsize=8)
F.legend(handles=[Patch(color=c,label=k) for c,k in [('#006783','ON'),('#dde1e3','OFF'),('#c99047','Unavailable')]],loc='outside lower center',ncol=3);F.savefig('fan-runs.pdf');plt.close(F)

s=pd.read_csv('paired-energy.csv')
order=['ENERTALK','R1Hz','AMPds2','RAE','REFIT','COMBED','IMDELD','HIPE']
plot=[r'\begin{tikzpicture}[x=0.81cm,y=.51cm,font=\footnotesize]']
for v in [-100,-10,-1,0,1,10,100]:
 x=np.arcsinh(v);plot.append(r'\draw[%s] (%.4f,-.45)--(%.4f,7.5);\node[below] at (%.4f,-.45) {%s};'%('black!65' if v==0 else 'black!16',x,x,x,v))
for i,ds in enumerate(order):
 g=s[s.dataset==ds];print(ds,g.coverage.min(),g.coverage.max(),g.gain.min(),g.gain.max(),g.gain.median())
 y=7-i;plot.append(r'\node[anchor=east] at (-6.65,%d) {%s};'%(y,ds))
 vals=np.sort(g.gain.dropna().values)
 for j,v in enumerate(vals):
  x=np.arcsinh(v);off=0.21*np.sin(j*2.39996);plot.append(r'\fill[%s,opacity=.65] (%.4f,%.4f) circle (1.1pt);'%('teal!80!black' if v>0 else 'black!55',x,y+off))
 plot.append(r'\draw[black,line width=1.2pt] (%.4f,%.3f)--(%.4f,%.3f);'%(np.arcsinh(np.median(vals)),y-.29,np.arcsinh(np.median(vals)),y+.29))
plot.append(r'\end{tikzpicture}');Path('energy-figure.tex').write_text('\n'.join(plot))
assert (s.gain>0).sum()==85 and (s.gain<0).sum()==227 and (s.gain==0).sum()==11
