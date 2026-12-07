"""Report completion by stage and make all unmeasured experiments visible."""
import json
from pathlib import Path
import sys

from inventory import ROOT

inv=json.loads((ROOT/"canonical_inventory.json").read_text())
jobs_path=ROOT/"jobs.json"
jobs=json.loads(jobs_path.read_text()) if jobs_path.exists() else {}
result={}
lines=["# Allegro goal-control execution ledger","",
       "| Stage | State | Actual / required | Artifact | Outstanding issue |",
       "| --- | --- | ---: | --- | --- |"]
for stream in "ABCD":
    path=ROOT/stream/"ledger.json"
    measured=json.loads(path.read_text()) if path.exists() else {}
    result[stream]=dict(jobs=jobs.get(stream,[]),verified=0,required=0)
    for stage in (x for x in inv["stages"] if x["stream"]==stream):
        name=stage["stage_id"]
        record=measured.get(name,{})
        state=record.get("status","pending" if stage["command"] else "blocked")
        actual=record.get("actual_budget",0)
        result[stream]["required"]+=1
        result[stream]["verified"]+=state=="verified_complete" and actual>=stage["planned_budget"]
        link=f"`{stage['output']}`" if stage["output"] and state=="verified_complete" else ""
        issue=str(record.get("blocker") or stage["blocker"] or "").replace("|","/")
        lines.append(f"| {name} | {state} | {actual:,} / {stage['planned_budget']:,} {stage['unit']} | {link} | {issue} |")
for name,value in (("combined.md","\n".join(lines)+"\n"),("audit.json",json.dumps(result,indent=2)+"\n")):
    target=ROOT/name
    tmp=target.with_suffix(".pending")
    tmp.write_text(value)
    tmp.replace(target)
for stream,x in result.items():
    print(stream,f"{x['verified']}/{x['required']}",[j["id"] for j in x["jobs"]])
sys.exit(any(x["verified"]<x["required"] for x in result.values()))
