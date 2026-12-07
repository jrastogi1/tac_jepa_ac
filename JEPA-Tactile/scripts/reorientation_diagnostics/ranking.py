"""Matched-state candidate ranking for the bounded pose-anchored LeWM pilot."""
import argparse
from pathlib import Path

import torch

from scripts.progressive_masking_lewm.offline import DATA, atomic, read
from scripts.rotation_supervised_lewm.planner import Planner
from scripts.tactile_gawm.sim import launch
from .grounded import Grounded


class ResetReferencePlanner(Planner):
    """Express a relative request in the estimated world frame using reset RGB."""
    initial_pose=None

    def observe(self, frame, last_action):
        z=super().observe(frame,last_action)
        if self.initial_pose is None:
            self.initial_pose=self.model.decode(z)["accum"]
        return z

    def score(self, sequence, previous, goal):
        return super().score(sequence,previous,goal@self.initial_pose)


def run(args):
    from scripts.rotation_supervised_lewm.simulator import closed_loop, counterfactual
    torch.set_num_threads(2)
    torch.cuda.set_device(0)
    base=args.output
    model=Grounded(read(DATA/"stats.json"),base/"absolute"/"best.pt").cuda(0).eval()
    checkpoint=torch.load(base/"grounded"/"best.pt",map_location="cuda:0",weights_only=True)
    model.load_state_dict(checkpoint["model"])
    outcome=counterfactual(model,base/"grounded"/"ranking",933278100,ResetReferencePlanner)
    state=read(base/"grounded"/f"validation-{checkpoint['step']:04}.json")
    outcome_summary=dict(step=checkpoint["step"],current_median=state["reset_relative"]["median"],
         current_p90=state["reset_relative"]["p90"],relative8=state["relative_8"]["mean"],
         persistence8=state["persistence_8"]["mean"],recorded=state["predicted_rotation"]["mean"],
         shuffled=state["shuffled_rotation"]["mean"],spearman=outcome["median_spearman"],
         n=outcome["n"],selected=outcome["selected"],random=outcome["random"],oracle=outcome["oracle"])
    gates=dict(pose=outcome_summary["current_median"]<=10 and outcome_summary["current_p90"]<=25,
               beats_persistence=outcome_summary["relative8"]<outcome_summary["persistence8"],
               beats_action_shuffle=outcome_summary["recorded"]<outcome_summary["shuffled"],
               real_rank=outcome["n"]>=32 and outcome["median_spearman"]>=.4 and outcome["selected"]<outcome["random"])
    root=base/"grounded"
    record=dict(metrics=outcome_summary,criteria=gates,review_ready=all(gates.values()))
    atomic(root/"decision.json",record)
    if record["review_ready"]:
        from scripts.tactile_gawm.sim import goal_bank
        import numpy as np
        rng=np.random.default_rng(933366300)
        axes,angles=goal_bank(rng,16,"mixed")
        angles[8:]=180
        bank=[dict(axis=a.tolist(),angle=float(d),kind="mixed" if i<8 else "half-turn")
              for i,(a,d) in enumerate(zip(axes,angles))]
        episode_results=closed_loop(model,root/"control-pilot",bank,933366300,
                                    planner_factory=ResetReferencePlanner)
        record["controller"]=episode_results
        atomic(root/"decision.json",record)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--output",type=Path,required=True)
    launch(run,p.parse_args())
