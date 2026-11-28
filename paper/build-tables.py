"""Regenerate the three results tables from archived analysis summaries."""
import pandas as pd
from pathlib import Path
def emit(name, rows):
    Path(name+'.tex').write_text('\n'.join(' & '.join(map(str,row))+r'\\' for row in rows)+'\n')
order=['ENERTALK','R1Hz','AMPds2','RAE','REFIT','COMBED','IMDELD','HIPE']
scores=pd.read_csv('passing_load_traits.csv')
rows=[]
for ds in order+['Total']:
    a=scores if ds=='Total' else scores[scores.dataset==ds]
    n=a.benchmark_pct.notna().sum()
    rows.append([ds,f'{(a.error_pct<=20).sum()}/{len(a)}',f'{(a.benchmark_pct<=20).sum()}/{n}',f'{(a.error_pct<a.benchmark_pct).sum()}/{n}'])
assert rows[-1][1:]==['28/325','50/323','85/323']
emit('results-rows',rows)
sites=pd.read_csv('site-sensitivity.csv')
def format_site(row):
    if row.sites==0:return 'No eligible loads'
    return f'{row.pct_site_weighted_improved:.1f}'+r'\%'+f' ({row.sites}, {row.paired_loads})'
emit('site-rows',[[ds,*[format_site(row) for row in sites[sites.dataset==ds].itertuples()]] for ds in order])
events=pd.read_csv('fan-event-sensitivity.csv').query('tolerance_s==30')
hart=pd.read_csv('hart-event-counts.csv')
rows=[]
for fan in ['I','II']:
    for name,key in [('CTF-NILM','tracker'),('Hart85','hart'),('Clock benchmark','benchmark')]:
        frame=hart if key=='hart' else events
        r=frame[(frame.fan=='exhaustfan-'+fan)&(frame.method==key)].iloc[0]
        rows.append([fan,name,r.matched_starts,r.meter_starts-r.matched_starts,r.false_starts,r.matched_stops,r.meter_stops-r.matched_stops,r.false_stops])
emit('fan-rows',rows)
