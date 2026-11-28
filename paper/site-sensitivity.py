"""Compute site-balanced improvement frequency from the manuscript's paired-load data."""
import csv
from collections import defaultdict
from statistics import mean
from pathlib import Path
from math import isfinite
root = Path(__file__).resolve().parent
rows = []
for r in csv.DictReader((root/'paired-energy.csv').open()):
    if not r['gain'] or not isfinite(float(r['gain'])):
        continue
    dataset = r['dataset']
    site = r['load'].split('/')[0] if dataset in ('ENERTALK','REFIT','RAE') else 'single'
    rows.append((dataset, site, float(r['coverage']), float(r['gain']) > 0))
assert len(rows) == 323 and sum(r[3] for r in rows) == 85
order = ['ENERTALK','R1Hz','AMPds2','RAE','REFIT','COMBED','IMDELD','HIPE']
with (root/'site-sensitivity.csv').open('w') as out:
    writer = csv.writer(out)
    writer.writerow(['coverage_min_pct','dataset','sites','paired_loads','improved','pct_loads_improved','pct_site_weighted_improved'])
    for threshold in (0,90):
        rates = {}
        for dataset in order:
            sites = defaultdict(list)
            for name, site, coverage, improved in rows:
                if name == dataset and coverage >= threshold:
                    sites[site].append(improved)
            loads = [value for values in sites.values() for value in values]
            rate = mean(mean(values) for values in sites.values()) if loads else None
            if loads:
                rates[dataset] = rate
            writer.writerow([threshold,dataset,len(sites),len(loads),sum(loads),100*mean(loads) if loads else '',100*rate if loads else ''])
        for excluded in (None,'REFIT','IMDELD'):
            v = [r[3] for r in rows if r[2]>=threshold and r[0]!=excluded]
            print(threshold,excluded,len(v),sum(v),100*mean(v),100*mean(x for k,x in rates.items() if k!=excluded))
