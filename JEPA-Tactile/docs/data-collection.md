# Proposal training data

The source is `CMSC848X_Proposal.pdf`, III.A–C. Data collection targets the
representation and action-conditioned predictor separately; CEM searches action
sequences at runtime and does not need action-class labels or an offline
"optimal action" dataset.

| Component | Best data for this project | Initial collection |
| --- | --- | --- |
| Released frozen Xela encoder | Its original measured magnetic domain, or paired per-taxel force/magnetic measurements with sensor frames, zero-load baselines and held-out calibration trials | Reuse verified released weights; no encoder pretraining dataset is needed. Simulation forces are not magnetic measurements. Calibration remains unavailable. |
| Taxel positions + tactile/proprioception fusion | Many independent grasps across geometry, contact locations and hand configurations; synchronized 100 Hz tactile history and 10 Hz proprioception | Nine training/validation YCB objects, with clean/noisy contact-directed attempts and random exploration. Three further objects are quarantined for transfer testing. InfoNCE positives are the existing two augmentations of the same synchronized observation; negatives come from independent reset groups. |
| Action-conditioned predictor + observable heads | Causal sequences spanning approach, first contact, motion under contact, loss of contact and failed attempts; absolute joint commands aligned with following observations | All three tasks, successful and failed contact-directed trajectories, plus random walks. Four-step training windows stay within complete episodes. Grasp attempts include a wrist probe/return and release where the environment permits. |
| CEM and online predictor updates | Fresh tactile/proprioception interaction under the current planner, including mistakes and recovery | Collect after initial representation/predictor training. Offline teachers seed dynamics, not a behavior-cloning policy. Held-out resets remain excluded from gradient updates. |
| Evaluation and matched baselines | Shared held-out seeds, identical object/task configurations, observations, action budgets and recorded exploration/contact counts | Hash-selected validation reset groups and three unseen grasp objects. This initial pilot is too small for final success-rate claims. Use fresh final evaluation seeds after model selection. |

## Initial bounded collection

`configs/data-collection-v1.json` is the executable plan: 68 new episodes, up to
195 actions each (13,260 transitions maximum; early termination/IK failures can
reduce this). Every reset uses the existing full task randomization. No easier
spawn range, altered success threshold, object attachment, external object
force or object-state write is introduced.

- 12 YCB objects × 4 episodes: unperturbed teacher, teacher with 0.01 rad joint
  command noise, teacher with 0.03 rad noise, random joint walk. Teacher grasp
  offsets/orientations vary per seed. The first nine objects enter replay.
- `007_tuna_fish_can`, `025_mug`, `036_wood_block`: four episodes each, held in
  `data/proposal-v1/test_objects/`; never pass this directory to training.
- Door and valve: eight full-workspace episodes each, repeating the four-policy mixture.
- Door coverage curriculum: four extra normal resets selected by geometry; see the addition below.
- Within the shared replay: three training and one validation reset per grasp
  object, and six training/two validation resets per door/valve task. Seeds are
  chosen before running using the existing replay hash rule, never by success.

The manifest groups every policy variant of a task/object/seed together.
Near-duplicate windows and repeated reset groups must not cross train/validation.
Object-ID and task/seed are metadata, not model inputs. Contact labels are derived
from actor tactile forces. Task success appears only as diagnostic metadata.

The contact teachers use privileged target poses/hinge state to reach contact.
This is explicit in each episode's provenance and must be disclosed in experiments.
It is not a demonstration of tactile-only exploration. Random-only pretraining
is a separate control; do not describe the mixed dataset as random-only proposal
initialization. Keep failures instead of selecting only successful seeds.

## Reproduce, resume and audit

From the project root:

```bash
# Plan already generated and checked into source; regeneration is deterministic.
.venv/bin/python scripts/prepare_training_dataset.py plan
sbatch scripts/collect_training_data.sbatch
.venv/bin/python scripts/prepare_training_dataset.py audit
```

Resubmitting skips schema-valid episodes with the same collector source hash.
A collector change requires a new output directory/dataset version unless an explicitly reviewed compatible source is archived under the dataset provenance directory. The shutdown-only fix applied during this run is archived with its predecessor; per-episode source hashes remain intact. The batch
stops on simulator errors; episodes already written remain usable. `manifest.json`
contains file SHA-256 checksums, reset splits, actual transitions, contact coverage,
active taxels, phase counts, end reasons, successes and missing planned episodes.
A partial collection is explicitly reported incomplete (audit exits 2).

## Training use and scale-up gates

Train on `data/proposal-v1/replay/` with
`configs/pipeline-force-development.json` only. Existing `Replay.load` selects
train/validation by reset hash. The planned 56 replay episodes fit under its
100-episode cap. The primary `pipeline-proposal.json` still correctly rejects
these uncalibrated forces. The force-native encoder is initialized from scratch;
this fallback does not test transfer from pretrained Xela.

Before substantial training, inspect `manifest.json`: each task and split should
contain multiple contact-bearing episodes, changing contact patterns and diverse
joint motion. Contact-free random sequences are useful onset negatives but must
not dominate fusion batches. Existing samplers are uniform over episodes/frames;
contact/phase-balanced sampling and hard negatives need a separate, measured
training change if the audit shows sparse contacts. No such sampling improvement
is claimed by collection alone.

Scale only after inspecting the pilot: target roughly 100 independent attempts
per training object and 200 per articulated task, with at least half of contact-
directed attempts producing measured tactile contact. These are starting coverage
budgets, not validated sample-complexity estimates. Expand contact locations,
grip configurations and failure/recovery actions before repeating the same path.
Keep all three original evaluation tasks and full randomized workspace. More
random actions alone are unlikely to solve the reset-to-contact gap.

The two pre-existing successful valve smoke episodes and the old contact-free
pipeline smoke replay stay separate. They are not counted as newly collected
training data. Real Xela calibration, online CEM rollouts, larger-scale collection
and a final held-out evaluation dataset remain distinct follow-up stages.

## First simulator check

Before the planned batch, a separate seed-0 foam-brick check wrote 173 causal
transitions with current-contact fraction 0.1954 and no transport success.
It is stored under `data/collection-validation/` and is excluded from the planned
training/validation/test counts. `logs/collection-check-audit.json` records the
schema and contact audit. This validates collection with measured simulator
contact; it does not establish contact coverage for other objects or tasks.

The Slurm collector groups the 15 object/task entries into eight array elements,
with at most three allocated GPUs. Each element runs two separate simulator
processes using four CPU cores (two per simulator) and 32 GB RAM, with a 30-minute allocation and
an 1100-second bound per scene. Every completed episode is saved immediately.
Run the global audit after all elements finish; individual array completion
does not imply that the whole dataset is complete.

## Component-specific replay views

After a complete audit:

```bash
.venv/bin/python scripts/prepare_training_dataset.py fusion-view
# Explicit simulation fallback; the primary magnetic config remains unchanged.
.venv/bin/python scripts/pipeline.py --config configs/pipeline-force-development.json pretrain --replay data/proposal-v1/fusion_replay --steps 1000 --output runs/proposal-v1/fusion.pt
.venv/bin/python scripts/pipeline.py --config configs/pipeline-force-development.json train --replay data/proposal-v1/replay --checkpoint runs/proposal-v1/fusion.pt --steps 2000 --output runs/proposal-v1/world.pt
```

Training commands are examples, not training runs performed by collection.
`fusion_replay/` takes the longest contiguous contact segment from each
contact-bearing replay episode, with one adjacent frame on each side. It
preserves actual consecutive actions, T+1 observations, source checksums and
reset groups. No held-out objects enter this view. Entirely contact-free
trajectories stay in dynamics replay as useful negatives. This improves fusion
batch contact coverage without changing the model's existing sampler. Contact
with supports can still occur: the actor force threshold is not a target-contact
semantic label. The audit should be inspected before claiming useful grasps.

The collector uses the installed SDK immediate-exit path (`fast_shutdown=True`
at startup and `close(skip_cleanup=True)`) only after all data writes succeed.
Earlier workers needed manual release after their archives passed validation,
because Kit waited indefinitely during teardown; a late setting change and an
in-process timeout did not reliably release it. These shutdown fixes do not
alter collected physics or convert failed episodes into successes.

For an unattended run, submit `scripts/finalize_training_data.sbatch` with an
`afterany` dependency on the collection array. It refuses an incomplete replay,
then exports the fusion view and runs `scripts/validate_training_data.py`.
The final `training-readiness.json` records real train/validation loader shapes,
a finite force-native representation forward pass, parent/reset integrity and
held-out-object exclusion. It performs no model training.

## Calibration acquisition still needed for the primary encoder

A hardware calibration recording should pair `force_local[T,368,3]` with
`magnetic_residual[T,368,3]`, timestamps, native units, taxel IDs/local frames,
zero-load baseline records and independent trial IDs. Cover compression and both
shear directions at several loads and contact locations. Hold out entire physical
trials when fitting/validating the adapter's `[368,3,3]` matrices and `[368,3]`
biases; adjacent time samples are not an independent validation set. Record drift
and out-of-range behavior rather than assuming an affine map is sufficient.
These are acquisition requirements, not measurements created by this collection.
No hardware magnetic/force pairs exist in the available project, so this stage
cannot be supplied by re-labelling simulator forces or encoder normalization.

## Door coverage addition

The initial 64-episode full-workspace plan exposed sparse door training contact.
Four extra normal resets (seeds 0, 6, 22, 26) were selected by geometry and the
existing hash split, before their new rollouts: horizontal offset within 0.20 m
and vertical offset between -0.18 and -0.04 m. The environment distribution and
physics are unchanged; this is an explicitly curated subset for training-data
coverage. It adds two contact teachers to training, one to validation and one
random training episode. No failed original reset is removed or reassigned.
The resulting plan is 68 episodes: 42 train, 14 validation, 12 unseen-object
test episodes. The door curriculum must not be reported as uniform-workspace
benchmark evaluation. `manifest.json` records each row’s curriculum.

## Stored arrays

Every NPZ is readable with `allow_pickle=False`. `history[T+1,10,368,3]`
contains causal simulated local force histories; `proprio[T+1,69]` contains the
existing robot-only observation; `actions[T,22]` contains the absolute normalized
joint commands actually sent to the environment. `contact[T+1]` is the observable
force-threshold label. `terminated[T]`, `truncated[T]`, `bounds[22,2]` and JSON
metadata preserve reset boundaries, action scaling and collection provenance.
Object poses and hinge angles are not actor arrays. The schema and these shape,
finite-value and boundary contracts are checked by the existing replay loader.
