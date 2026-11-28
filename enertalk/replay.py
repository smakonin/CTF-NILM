"""Replay the frozen evaluation in a new output directory."""
import json,os,subprocess,sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
src=Path(__file__).resolve().parent
periods=json.loads((src/'periods.json').read_text())
out=Path(sys.argv[1]).resolve()
out.mkdir(parents=True,exist_ok=False)
env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1')
def run(home):
    info=periods[home]
    folder=out/home
    folder.mkdir()
    (folder/'setup_point_identities.json').write_text(json.dumps({'native':{'start_ms':info['start_ms']}}))
    loads=info['meters']
    (folder/'meters.json').write_text(json.dumps(loads))
    jobs=[('measure',)]
    if any(not x.endswith(('_fridge','rice-cooker')) for x in loads):jobs.append(('other',))
    if any(x.endswith('rice-cooker') for x in loads):jobs.append(('rice',))
    for m in loads:
        if m.endswith('_fridge'):
            (out/(home+'_'+m)).mkdir()
            jobs.append(('fridge',m))
    for name,*args in jobs:
        subprocess.run([sys.executable,src/(name+'.py'),home,*args],cwd=out,env=env,check=True)
    print('Finished home',home,flush=True)
with ThreadPoolExecutor(max_workers=2) as pool:
    list(pool.map(run,periods))
subprocess.run([sys.executable,src/'score.py'],cwd=out,check=True)
