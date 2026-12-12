"""Publish verification status and available outcomes for the full GAWM inventory."""
import collections
import json
from pathlib import Path

ROOT=Path("runs/tactile-gawm")
if __name__=="__main__":
    inventory=ROOT/"parallel_inventory.json"
    if not inventory.is_file():
        inventory=ROOT/"canonical_inventory.json"
    inv=json.loads(inventory.read_text())
    path=ROOT/"ledger.json"
    ledger=json.loads(path.read_text()) if path.exists() else {}
    jobs=json.loads((ROOT/"jobs.json").read_text()) if (ROOT/"jobs.json").exists() else []
    counts=collections.Counter()
    lines=["# Recurrent tactile GAWM execution ledger","",
           "Slurm job IDs: "+", ".join(r["id"] for r in jobs),"",
           "| Stage | State | Actual / required | Physical result | Artifact or blocker |",
           "| --- | --- | ---: | --- | --- |"]
    for s in inv["stages"]:
        name=s["stage_id"]
        recorded=ledger.get(name,{})
        state=recorded.get("status","pending" if s["entry"] else "blocked")
        counts[state]+=1
        n=recorded.get("actual_budget",0)
        body=""
        p=Path(s["artifact"]) if s["artifact"] else None
        if state=="verified_complete" and p and p.is_file():
            data=json.loads(p.read_text())
            if isinstance(data.get("episodes"),list):
                e=data["episodes"]
                total=sum(bool(row.get("terminal")) for row in e)
                strict=sum(bool(row.get("strict")) for row in e)
                drop=sum(bool(row.get("drop",row.get("dropped"))) for row in e)
                body=f"{total}/{len(e)} terminal, {strict} strict, {drop} drops"
            reference=f"[{p.name}]({p.relative_to(ROOT)})"
        else:
            reference=(recorded.get("blocker") or s.get("blocker") or "").replace("|","/")
        budget=f"{n:,} / {s['required_budget']:,} {s['unit']}" if s["unit"] else ""
        lines.append(f"| {name} | {state} | {budget} | {body} | {reference} |")
    lines += ["",f"Verified **{counts['verified_complete']}/{len(inv['stages'])}** stages. "
              "Pending and blocked entries have no measured outcomes."]
    temp=ROOT/"combined.pending"
    temp.write_text("\n".join(lines)+"\n")
    temp.replace(ROOT/"combined.md")
    print(dict(counts))
    raise SystemExit(counts["verified_complete"]!=len(inv["stages"]))
