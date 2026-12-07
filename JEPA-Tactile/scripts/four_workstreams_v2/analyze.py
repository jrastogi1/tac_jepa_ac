"""Summarize full trajectories without including post-failure frames."""
import json
from pathlib import Path
import sys

import numpy as np

root=Path(sys.argv[1])
def distance(a,b):
    return np.rad2deg(2*np.arccos(np.clip(np.abs(np.sum(a*b,axis=-1)),0,1)))

panels={}
initials={}
for path in sorted((root/"rollouts").glob("evaluation/stock/*/trace.npz")):
    model=path.parent.name
    rows=json.loads((path.parent/"complete.json").read_text())["episodes"]
    with np.load(path) as f:
        if model.startswith("A2-"):
            # The goal differs by design. Physical reset fields precede its quaternion.
            state = f["initial"][:, :-4]
            base = initials.setdefault("A2", state.copy())
            if not np.array_equal(state, base):
                raise RuntimeError(f"Unmatched physical state in {model}")
        for i,row in enumerate(rows):
            active=f["active"][:,i] & ~f["dropped"][:,i]
            q=np.concatenate((f["reset_quaternion"][None,i],f["quaternion"][active,i]))
            q=q/np.linalg.norm(q,axis=-1,keepdims=True)
            displacement=distance(q,q[:1])
            length=distance(q[1:],q[:-1]).sum()
            errors=f["errors_deg"][active,i]
            initial=abs(row["angle"])
            best=(1-errors.min()/initial) if initial>=5 and errors.size else None
            final=(1-errors[-1]/initial) if initial>=5 and errors.size else None
            panels.setdefault(model,[]).append(dict(lane=i,angle=row["angle"],
                path_deg=float(length),net_deg=float(displacement[-1]),max_deg=float(displacement.max()),
                best_progress=float(best) if best is not None else None,
                final_progress=float(final) if final is not None else None,
                stationary_like=bool(displacement.max()<10 and length<30),
                approaching=bool(initial>=30 and best is not None and best>=.5),
                strict=row["strict"],terminal=row["terminal"],drop=row["dropped"]))
tmp=root/"motion.pending"
tmp.write_text(json.dumps(dict(audit=len(panels),panels=panels),allow_nan=False))
tmp.replace(root/"motion.json")
