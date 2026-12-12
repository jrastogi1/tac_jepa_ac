"""Aggregate initialization outcomes over all development resets."""
import json
from pathlib import Path
import sys

import numpy as np

root = Path(sys.argv[1])
rank = []
for p in sorted(root.glob("screen-128/evaluation/stock/*/complete.json")):
    data = json.loads(p.read_text())
    rows = data["episodes"]
    ready = [r for r in rows if r["contact_ticks"][2] >= 0]
    events = []
    for i in range(3):
        observed = [r for r in rows if r["contact_ticks"][i] >= 0]
        if observed:
            rot = np.array([r["rotation_at_contact_deg"][i] for r in observed])
            events.append(dict(count=len(observed), ticks=float(np.median([r["contact_ticks"][i] for r in observed])),
                               rotation=np.quantile(rot, [.5, .9, .95]).tolist(),
                               below={str(x):float((rot < x).mean()) for x in (1, 2, 5)}))
        else:
            events.append(dict(count=0))
    rank.append(dict(mode=p.parent.name, n=len(rows), ready=len(ready), events=events,
                     initial_drops=sum(r["dropped"] and r["active_ticks"] <= 30 for r in rows),
                     terminal=sum(r["terminal"] for r in rows), retained=sum(not r["dropped"] for r in rows)))
rank.sort(key=lambda x:(x["initial_drops"], -x["ready"], -x["terminal"]))
tmp = root / "init-ranking.pending"
tmp.write_text(json.dumps(dict(expected=6, observed=len(rank), ranking=rank), indent=2))
tmp.replace(root / "init-ranking.json")
if len(rank) != 6:
    sys.exit(1)
