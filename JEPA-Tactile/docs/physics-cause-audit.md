# Why the native reproduction did not recover the historical validation score

Audit date: November 12, 2026. This audit uses frozen policies, a recreated historical Isaac Sim 5.1 / Isaac Lab reference process, and the pinned native TacSL Isaac Gym runtime. It changes no production physics settings or trained weights. The results identify validation-distribution drift and a simulator-dependent transfer loss. The specific internal contact/solver mechanism behind the remaining simulator effect is not isolated.

## Controlled validation comparison

The original PPO+JEPA policy was evaluated in both simulators on both saved grasp banks, with the original 128-episode validation assignment, four signed 15/30-degree goals, deterministic means, five-step held actions, 50 control steps, and the same success/drop definitions. Each condition ran twice. All runs used RTX A4000 GPUs. These are diagnostic validation comparisons, not new held-out generalization scores.

| Frozen policy | Simulator | Original bank | Regenerated native bank |
| --- | --- | ---: | ---: |
| Original PPO+JEPA | Isaac Lab | **70.7%** | **52.3%** |
| Original PPO+JEPA | Native Isaac Gym | **53.9%** | **42.6%** |
| Native anchored PPO | Isaac Lab | 43.0% | 43.4% |
| Native anchored PPO | Native Isaac Gym | 45.3% | 47.7% |
| Native iteration-550 fork | Isaac Lab | 64.1% | 36.3% |
| Native iteration-550 fork | Native Isaac Gym | 58.2% | 42.2% |

The original policy's first reference repeat reproduced **71.875% exactly**; its second repeat scored 69.531%. Its corresponding native repeats on the original bank scored 56.25% and 51.563%.

Holding the original policy and simulator fixed, changing the bank lowers the mean by **18.36 percentage points**. Holding the original policy and bank fixed, changing the simulator stack lowers it by **16.80 points**. Changing both lowers it by 28.125 points. These effects interact and must not be added. They measure the original frozen controller's transfer, not an additive explanation of the separately retrained policy's learning curve.

The cohorts are small: ten original and twelve native validation grasps. Paired grasp-cluster bootstrap intervals for the original policy's Lab-minus-Gym effect are 0.0–34.8 points on the original bank and 0.8–17.9 points on the new bank. Two physical repeats do not constitute two training seeds.

## The same seed did not preserve the validation benchmark

The original stable bank contained 67 grasps; the new search selected 85. Matching the underlying 1,024 seeded candidate hand-pose targets shows **65 shared stable candidates**, but just **one shared validation candidate**. Six new validation candidates previously belonged to the original training split. Thus the crossed-policy numbers above are useful diagnostics, but are not independent unseen-data comparisons for every policy.

The collector applies `rng.permutation(number_of_stable_grasps)`, then splits the resulting bank indices. A different bank size and ordering changes membership even with seed 1200. Reproducing the recipe reproduced a split procedure, rather than preserving the old validation problem.

Shared candidate targets also do not guarantee identical settled states. Among the 65 common candidates, the median object-position difference is 0.70 mm and the median orientation difference is 1.74 degrees; the 95th-percentile orientation difference is 18.56 degrees. The commanded hand-pose targets match, while the measured equilibria differ.

## The backend difference appears in physical contact-driven rollouts

There are 924 open-loop episodes per baseline backend, including both banks, zero and repeated-zero commands, positive/negative synergy commands, persistent random commands, loss/recovery commands, two reset conditions, and unloaded-hand/free-fall controls. No policy inference chooses these actions.

For 456 episodes with zero warmup, the initial joint positions match exactly and the largest object-state component difference is `2.38e-7`. All action arrays match exactly. Nevertheless, after 50 steps the original-bank orientation difference has median 2.34 degrees and 95th percentile 46.42 degrees; the corresponding native-bank values are 1.99 and 52.29 degrees. These tails include a few different drop/flip outcomes. The task requires error at most five degrees, so these rollouts are not physically equivalent for this task.

With the ordinary ten-frame warmup, the original-bank initial orientation difference has median 1.45 degrees and 95th percentile 7.70 degrees. Maximum initial joint differences reach 0.050 rad on the old bank and 0.158 rad on the new bank. The target is recomputed after warmup in both implementations: this is a change in the physical starting contact configuration, not an unaccounted initial-angle scoring penalty. Snapshot resets restore state variables but do not restore identical PhysX contact/solver caches.

Unloaded default joint configurations match exactly, and link-frame positions agree within 0.72 micrometers. Unloaded commanded-joint trajectories are much closer than contact-driven object trajectories: baseline cross-backend joint RMS difference is about 0.00215 rad. The observation points toward contact-coupled dynamics/reset settling; it does not establish whether convex cooking, friction-patch handling, or articulation-contact solver details contribute most.

## Parameter and implementation hypotheses tested

The runtime audit confirms matching body masses, object mass/inertia, joint limits and maximum velocities, stiffness 3.0, damping 0.1, effort limit 0.5, zero armature, surface friction 1.0, restitution zero, and effective shape contact/rest offsets. Current hand offsets are 2 mm / zero and object offsets are 1 mm / zero. The old joint-friction API's deprecated getter exposes the source asset value 0.035; the active Isaac Sim 5.1 getter reports static/dynamic/viscous values 0.01/0/0. The deprecated getter alone would give a misleading mismatch.

A separate matched control sequence tests isolated alternatives, with all checkpoints frozen:

| Native variant | Original policy on original bank | Original policy on native bank |
| --- | ---: | ---: |
| Control | 55.9% | 43.8% |
| Reference COM and principal-frame parameters | 56.6% | 43.0% |
| Reference COM and full body-frame inertia | 54.3% | 42.2% |
| Explicitly exclude adjacent-link collisions | 55.9% | 43.8% |
| Zero joint friction | 57.0% | 41.0% |

The control sequence includes an unloaded mechanics probe before policy evaluation, so it has different scene preconditioning from the first table. Compare alternatives to their control, rather than mixing baseline sequences.

The baseline canonical joint-space mass matrix differs from the reference by only **0.124%** at the identical unloaded joint configuration. Expressing the reference inertia in link coordinates reduces that error to **0.000281%**, yet does not recover the policy score. Explicit neighbor collision filtering reproduces the control scores exactly. Removing joint friction also does not recover the gap. These experiments do not support a major mass, drive-gain, or neighbor-collision coefficient explanation. Native COM-frame inertia getters and Lab body-frame tensors must not be compared as though their coordinate conventions were interchangeable.

Independent SciPy rescoring reproduces every baseline success and drop decision. Replaying both simulators' recorded tactile/action histories through all three actors in the pinned runtime reproduces saved commands with maximum absolute difference **4.92e-6**. This rules out an actor-loading, held-action timing, or scorer bookkeeping error as the large effect.

## Correction to the earlier retention explanation

The historical dataset's `next_retained` agrees **exactly** with “at least two fingers have normal force above 0.05 N.” The regenerated dataset's field instead agrees with “object position remains within 0.1 m of the episode's initial position.” Consequently, the previously cited **54.7% versus 99.3%** difference compares different labels and is not evidence that the object drops much less in the new simulator.

Recomputing the same position-based definition gives **99.36%** on the original data and **99.27%** on the aligned native episodes. The two-finger contact fractions are 54.74% and 56.10%. One ambiguous native episode is excluded from the position-origin audit; its longer temporal horizons were already masked by the original indexer.

Selected terminal-residual JEPA pretraining loads only force/action histories, split and episode/grasp identifiers. It does not load these retained labels. PPO computes drops online, and BC uses separate teacher-branch retention arrays, which are essentially all retained in both datasets. The label-definition mismatch invalidates the earlier explanatory statistic; it does not explain this selected policy's learning gap. Other models that use shared retained labels need an explicit schema migration before comparison.

## Practical conclusions

Preserve the original validation snapshots and membership as the common parity benchmark, with the regenerated native cohort reported separately. A future regenerated split should retain stable candidate identities and explicit role assignments, rather than deriving roles again from a different-sized filtered bank. Cross-bank diagnostic scores should not be presented as untouched generalization results.

Further physics work should use matched training-state contact probes to distinguish cooked mesh contacts from articulation/contact solver behavior. The existing scalar parameter and mass-property controls do not justify selecting a coefficient merely because it raises validation success. Full matched-cohort training repetitions would be needed to allocate the retrained policy's learning gap among data coverage, representation learning, and stochastic optimization.

The investigation identifies concrete benchmark drift and backend-dependent transfer loss. It does not establish one remaining PhysX coefficient that restores the old result.

## Evidence and reproduction

The committed [structured results](physics-cause-audit-results.json) include all crossed scores, parameter-control results, initial-state checks, trajectory differences, retention-label checks, inference replay errors, and uncertainty. Raw local outputs are in `runs/physics-cause-audit-v1/`; large arrays/checkpoints are excluded from Git.

Validated source records are `lab/open-loop.npz`, `lab-policies/policy-results.json`, `lab-mechanics/runtime-properties.json`, `gym-v2/`, and the five control/variant folders. The initial reference process completed its property/open-loop stages before a diagnostic inference-context error; policy comparisons were rerun successfully using `torch.no_grad()`. A native exporter was likewise corrected to use Gym's COM vector API. Incomplete attempts remain preserved and are not used as policy results.

Recompute scores and checks on this machine:

```bash
bash scripts/jai_python.sh scripts/summarize_physics_cause_audit.py \
  --root runs/physics-cause-audit-v1 \
  --output /tmp/physics-cause-summary.json
bash scripts/jai_python.sh scripts/audit_physics_policy_replay.py \
  --root runs/physics-cause-audit-v1 \
  --output /tmp/physics-cause-inference-replay.json
```

`scripts/audit_reorientation_physics.sbatch` reruns both backends against the frozen audit inputs, writing to a new `repeat-JOBID/` directory. `prepare_physics_cause_variants.py` reconstructs the isolated experimental assets from the reference runtime export; `run_physics_cause_variants.py` runs those controls. Reference container use is isolated from the native training environment; no package versions were changed.
