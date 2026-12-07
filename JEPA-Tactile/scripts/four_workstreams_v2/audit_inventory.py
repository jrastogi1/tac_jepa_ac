"""Publish all verified and outstanding stages from the canonical inventory."""
import json
from pathlib import Path
import sys

from inventory import ROOT

stages=json.loads((ROOT/"required-stages.json").read_text())["stages"]
lines=["# Allegro v2 execution ledger","",
       "| Stage | Status | Actual / required budget | Blocker |",
       "| --- | --- | ---: | --- |"]
count=0
for stream in "ABCD":
    p=ROOT/stream/"ledger.json"
    ledger=json.loads(p.read_text()) if p.exists() else {}
    for s in (x for x in stages if x["stream"]==stream):
        name=s["stage_id"]
        row=ledger.get(name,{})
        state=row.get("state","pending" if s["command"] else "blocked")
        actual=row.get("actual_budget",0)
        count+=state==s["expected_state"] and actual>=s["planned_budget"]
        blocker=row.get("blocker") or s.get("blocker") or ""
        lines.append(f'| {name} | {state} | {actual:,} / {s["planned_budget"]:,} {s["unit"]} | {blocker} |')
tmp=ROOT/"combined.pending"
tmp.write_text("\n".join(lines)+"\n")
tmp.replace(ROOT/"combined.md")
print(f"{count}/{len(stages)} canonical entries verified")
sys.exit(count!=len(stages))
