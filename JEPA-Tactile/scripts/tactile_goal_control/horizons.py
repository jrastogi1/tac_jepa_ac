"""Score all recorded trials at each physical deadline and tolerance."""
import argparse
import json
from pathlib import Path

import numpy as np

HORIZONS = (150, 300, 450, 600)
THRESHOLDS = (30, 20, 15, float(np.degrees(.2)), 10, 7.5, 5)
DWELLS = (3, 10, 15, 30)


def score(source):
    meta = json.loads((source / "complete.json").read_text())
    with np.load(source / "trajectory.npz") as pack:
        trace = pack["trace"]
    if len(meta["episodes"]) != trace.shape[1] or trace.shape[0] != 600:
        raise ValueError(f"Unexpected rollout shape at {source}")
    error = np.degrees(trace[:, :, 0])
    drop = trace[:, :, 5].astype(bool) & trace[:, :, 6].astype(bool)
    active = trace[:, :, 6].astype(bool) & ~np.maximum.accumulate(drop,axis=0)
    speed = np.linalg.norm(trace[:, :, 7:10], axis=-1)
    categories = np.array([row["category"] for row in meta["episodes"]])
    outcomes = {}
    for name in ["all", *np.unique(categories)]:
        select = np.ones(len(categories),bool) if name=="all" else categories==name
        values = []
        for tolerance in THRESHOLDS:
            hits = (error[:,select]<=tolerance) & active[:,select]
            dwell = np.zeros(hits.shape[1],np.int16)
            longest = dwell.copy()
            for t, hit in enumerate(hits,1):
                dwell = np.where(hit,dwell+1,0)
                longest = np.maximum(longest,dwell)
                if t in HORIZONS:
                    values.append(dict(tolerance=tolerance,decisions=t,
                                       terminal=int(hit.sum()),n=int(select.sum()),
                                       retained=int(active[t-1,select].sum()),
                                       reached={str(d):int((longest>=d).sum()) for d in DWELLS}))
        outcomes[str(name)] = values
    within = (error<=5) & active
    first = np.where(within.any(0),within.argmax(0),-1)
    first_drop = np.where(drop.any(0),drop.argmax(0),-1)
    maximum = np.zeros(len(categories),np.int16)
    dwell = maximum.copy()
    for hit in within:
        dwell = np.where(hit,dwell+1,0)
        maximum = np.maximum(maximum,dwell)
    details = []
    for i, row in enumerate(meta["episodes"]):
        valid = np.flatnonzero(active[:,i])
        close = active[:,i] & (error[:,i]<=20)
        future = valid[valid>=first[i]] if first[i]>=0 else np.array([],dtype=int)
        details.append(dict(lane=i, category=row["category"], first_acquisition=int(first[i]+1) if first[i]>=0 else None,
                            first_drop=int(first_drop[i]+1) if first_drop[i]>=0 else None,
                            longest_dwell=int(maximum[i]),
                            near_goal_mean_rad_s=float(speed[close,i].mean()) if close.any() else None,
                            post_acquisition_peak_deg=float(error[future,i].max()) if len(future) else None,
                            acquisition_then_failed=bool(first[i]>=0 and not within[-1,i])))
    return dict(source=str(source),episodes=details,thresholds=outcomes)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    a.output.parent.mkdir(parents=True,exist_ok=True)
    temp=a.output.with_suffix(".tmp")
    temp.write_text(json.dumps(score(a.source),indent=2,allow_nan=False))
    temp.replace(a.output)
