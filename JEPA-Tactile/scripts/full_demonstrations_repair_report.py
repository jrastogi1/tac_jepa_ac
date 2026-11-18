"""Summarize physical pilot outcomes without treating job exit as success."""
import argparse,json
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('directories',type=Path,nargs='+')
a=p.parse_args();rows=[]
for directory in a.directories:
 result=directory/'results.json'
 if not result.exists():
  rows.append(dict(directory=str(directory),complete=False));continue
 r=json.loads(result.read_text());eps=r['attempts'];n=len(eps);k=sum(e['success'] for e in eps)
 rows.append(dict(directory=str(directory),complete=r['complete'],attempts=n,successful_placements=k,
  transport_successes=sum(e.get('transport_success',False) for e in eps),steps=sum(e['steps'] for e in eps),
  seeds=[e['seed'] for e in eps],phase_counts={phase:sum(e['phase_counts'].get(phase,0) for e in eps)
   for phase in sorted({phase for e in eps for phase in e['phase_counts']})}))
print(json.dumps(rows,indent=2))
