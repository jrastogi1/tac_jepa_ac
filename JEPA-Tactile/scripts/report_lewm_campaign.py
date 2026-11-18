"""Summarize locked evaluation episodes and uncertainty across independent starting grasps."""
import argparse
import json
from pathlib import Path
import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('run',type=Path)
    a=p.parse_args()
    results={}
    for path in sorted(a.run.glob('*-test/test.npz')):
        with np.load(path) as f:
            grasp,goals,group=f['grasp'],f['goal_deg'],f['group']
            success,error,drops=f['success'],f['error'],f['drop']
            per_grasp=[success[grasp==i].mean() for i in np.unique(grasp)]
            rng=np.random.default_rng(7252)
            boot=rng.choice(per_grasp,(5000,len(per_grasp)),replace=True).mean(1)
            cases={}
            for goal in np.unique(goals,axis=0):
                mask=np.all(goals==goal,axis=1)
                cases[str(goal.tolist())]=dict(episodes=int(mask.sum()),successes=int(success[mask].sum()),
                                               error_deg=float(error[mask].mean()),drop=float(drops[mask].mean()))
            results[path.parent.name]=dict(episodes=len(grasp),independent_grasps=len(per_grasp),
                successes=int(success.sum()),success=float(success.mean()),error_deg=float(error.mean()),
                drop=float(drops.mean()),grasp_bootstrap_95=np.quantile(boot,[.025,.975]).tolist(),
                legacy_signed_y=float(success[group=='legacy_y'].mean()),
                worst_command=min(c['successes']/c['episodes'] for c in cases.values()),commands=cases)
    if len(results)!=8:
        raise ValueError(f'Expected zero, CEM, two teachers and four students; found {len(results)}')
    (a.run/'heldout-results.json').write_text(json.dumps(results,indent=2))
    for name,row in results.items():
        print(name,row['successes'],row['episodes'], 'worst command',row['worst_command'])


if __name__=='__main__':
    main()
