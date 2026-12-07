"""Select a compatible checkpoint from published development outcomes."""
import argparse
import json
from pathlib import Path
from statistics import median


def rank(path):
    x=json.loads(path.read_text())
    rows=x["episodes"]
    error=lambda e: e.get("final_active_error_deg",e.get("error_final",180.))
    dropped=lambda e:e.get("dropped",e.get("drop",False))
    progress=[1-error(e)/e.get("angle",e.get("requested_angle",0)) for e in rows
              if e.get("angle",e.get("requested_angle",0))>=5 and not dropped(e)]
    n=len(rows)
    return [sum(bool(e["terminal"]) for e in rows)/n,
            *[sum(not dropped(e) and error(e)<=d for e in rows)/n for d in (10,20)],
            median(progress) if progress else -100,
            sum(bool(e["strict"]) for e in rows)/n,
            sum(not dropped(e) for e in rows)/n]


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--candidate",action="append",nargs=3,required=True)
    a=p.parse_args()
    candidates=[]
    for name,checkpoint,report in a.candidate:
        if Path(checkpoint).is_file() and Path(report).is_file():
            candidates.append(dict(arm=name,checkpoint=checkpoint,report=report,rank=rank(Path(report))))
    if not candidates:
        raise RuntimeError("No evaluated development candidates")
    candidates.sort(reverse=True,key=lambda x:x["rank"])
    a.out.parent.mkdir(parents=True,exist_ok=True)
    tmp=a.out.with_suffix('.tmp')
    tmp.write_text(json.dumps(dict(**candidates[0],candidates=candidates,selection=1),indent=2))
    tmp.replace(a.out)
