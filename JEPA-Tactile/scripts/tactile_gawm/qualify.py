"""Verify teacher physical coverage on all registered G0 banks."""
import json
from pathlib import Path

root=Path("runs/tactile-gawm/G0")
cohorts={"mixed":512,"half-turn":256,"haar":512,"hold":128}
rows={}
for cohort,n in cohorts.items():
    data=json.loads((root/cohort/"complete.json").read_text())
    e=data["episodes"]
    if len(e)!=n or data["ticks"]!=600 or data["criterion"]!="10cm+stock" or data["stock_policy"]:
        raise ValueError(f"Incompatible G0 scoring in {cohort}")
    rows[cohort]=dict(n=n,terminal=sum(int(r["terminal"]) for r in e),strict=sum(int(r["strict"]) for r in e),
                      drops=sum(int(r["drop"]) for r in e),
                      dwell_30=sum(r["longest_dwell"]>=30 for r in e))
ok=rows["mixed"]["terminal"]>=.85*512 and rows["half-turn"]["terminal"]>=.7*256
tmp=root/"teacher_qualification.pending"
tmp.write_text(json.dumps(dict(qualified=ok,results=rows),indent=2))
tmp.replace(tmp.with_suffix(".json"))
if not ok:
    raise SystemExit("Teacher did not pass the predefined qualified-source floor")
