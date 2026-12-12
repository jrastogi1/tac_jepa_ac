# Tactile Push-T Follow-Up Experiments (Experiments 1–5)

> **Scope & Status Snapshot:** This document covers **Experiments 1–5** of the targeted Push-T follow-up suite ([FOLLOWUP.md](FOLLOWUP.md)), all of which completed under Slurm job `8766838` (two RTX A4000 GPUs on `tron38`, `PUSHT_FOLLOWUP_GPUS=2`) and are logged in [`runs/tactile-pusht/followup/REPORT.md`](../../runs/tactile-pusht/followup/REPORT.md) and [`progress.json`](../../runs/tactile-pusht/followup/progress.json). Experiment 6 (extended blind training from `12,000` to `21,000` updates) and the locked 100-episode final evaluation bank were still in progress/pending at the time of writing.

---

## Executive Summary

1. **More frequent replanning hurts blind control (Experiment 1):** Decreasing the execution interval from `25` actions to `10`, `5`, or `1` caused closed-loop success on the 50-episode validation bank to fall from **`38.0%` (`19/50`) to `10.0%–14.0%`** for `curriculum` (`-24` to `-28 pp`) and from **`22.0%` (`11/50`) to `8.0%–10.0%`** for `abrupt` (`-12` to `-14 pp`). Crucially, final block-position error stayed comparable or decreased (`37.1 → 26.0–27.8` for `curriculum`), while **final combined pusher+block error more than doubled (`64.3 → 132.7`)**, driven by higher `no_contact`, `block_goal_without_pusher`, and `unrecovered_contact_loss` rates.
2. **Contact initialization substantially boosts blind performance, especially when paired with sensory history (Experiment 2):** Starting rollouts from an active-contact state with its 8-step sensory history (`contact`) raised blind validation success from `38.0%` (`19/50`) to **`52.0%` (`26/50`)** for `curriculum` and from `22.0%` (`11/50`) to **`44.0%` (`22/50`)** for `abrupt`, while the full teacher stayed at `90.0%–96.0%`. Stripping the 7 preceding history frames at the same contact start (`contact-only`) dropped `curriculum` by `-16.0 pp` (`52.0% → 36.0%`, 95% CI `+2.0` to `+30.0 pp`) and `abrupt` by `-14.0 pp` (`44.0% → 30.0%`, 95% CI `-2.0` to `+30.0 pp`), directly isolating the contribution of short-horizon sensory history.
3. **Validation prediction MSE mis-selects checkpoints relative to closed-loop control (Experiment 3):** For both students, the end-of-training checkpoint (`latest.pt` at `12,000` updates) outperformed the MSE-selected `best.pt` on 50-episode blind control: **`+2.0 pp`** for `curriculum` (`10,500 → 12,000`: `38.0% → 40.0%`, 95% CI `-14.0` to `+18.0 pp`) and **`+8.0 pp`** for `abrupt` (`9,250 → 12,000`: `22.0% → 30.0%`, 95% CI `-6.0` to `+22.0 pp`).
4. **Shared-bank validation establishes exact paired baselines (Experiment 4):** Evaluated under identical CEM seeding (`42 + episode_id`) and validation episodes (`execute=25`), `vision` (pretrained Fast-LeWM backbone) achieved **`94.0%` (`47/50`)**, the multimodal `teacher` **`92.0%` (`46/50`)**, control-selected `curriculum` (`12k`) **`40.0%` (`20/50`)**, and control-selected `abrupt` (`12k`) **`30.0%` (`15/50`)** (`+10.0 pp`, 95% CI `-6.0` to `+26.0 pp`).
5. **The multimodal teacher relies almost exclusively on pixels and ignores touch/proprioception (Experiment 5):** On a 10-episode validation slice, zeroing or shuffling `tactile`, `proprio`, `both`, or `past_action` left teacher success at **`90%–100%`** (`9/10–10/10`), whereas removing `vision` collapsed success to **`0%` (`0/10`)**. Across 128 offline validation windows, the median multimodal residual norm was **`1.90%`** (`0.0190`) of the visual latent norm, and zeroing or shuffling touch/proprio/action changed **`0.0%`** of top-8 candidate plan selections (vs. **`87.5%`** contact / **`82.5%`** non-contact when dropping vision).

---

## Experimental Setup & Common Protocol

All follow-up runs share the configuration in [`config.json`](config.json) and implementation in [`followup.py`](followup.py) and [`evaluate.py`](evaluate.py):

- **Models evaluated (`seed=42`, single training seed):**
  - `vision`: Pretrained Fast-LeWM `192`-d visual JEPA backbone (`load_model(..., checkpoint=None)`, visual-only goals and inputs).
  - `teacher`: Adapted & jointly fine-tuned multimodal teacher ([`teacher-joint/best.pt`](../../runs/tactile-pusht/teacher-joint/best.pt), `2,000` adapt + `3,000` joint updates; offline full-modality goal latent).
  - `curriculum`: Progressive visual-masking/dropout student ([`curriculum-42/best.pt`](../../runs/tactile-pusht/curriculum-42/best.pt) at update `10,500`, `1,500` exclusively blind updates; and `latest.pt` at update `12,000`, `3,000` exclusively blind updates).
  - `abrupt`: Abrupt vision-removal student ([`abrupt-42/best.pt`](../../runs/tactile-pusht/abrupt-42/best.pt) at update `9,250`; and `latest.pt` at update `12,000`).
- **Planner & success criteria:** Cross-Entropy Method (CEM) with `300` candidates, `30` elites, `30` iterations, planning `5` blocks × `5` 2D actions (`25`-step horizon) within a `50`-action episode budget (`0.0` consistency cost). Success requires combined pusher + block position error `< 20` simulator units and block orientation error `< 20°` (`π/9 rad`) at any step (`first_success`); rollouts always run to `50` actions.
- **Paired seeding fix relative to pilot:** In the follow-up suite, each rollout seeds the planner (and stochastic encoder RNG) with `42 + episode_id`, ensuring identical CEM sampling noise across controllers on every paired episode (`curriculum-42/validation/bank.json`, `50` episodes). Paired differences and `95%` bootstrap CIs use `10,000` episode-level resamples (`seed=42`).
- **Note on checkpoint used in Experiments 1 & 2:** By pipeline order, Experiments 1 and 2 evaluated the pilot's MSE-selected `best.pt` checkpoints (`curriculum` at `10,500`, `abrupt` at `9,250`) prior to Experiment 3 selecting `latest.pt` (`12,000`).

---

## Experiment 1 — Replanning Frequency

### Motivation & Protocol
In the pilot, the CEM planner generated `25` actions and executed all `25` open-loop (`execute=25`, `2` planning calls per 50-step episode). To test whether blind control failed due to open-loop drift over 25 steps—or whether online tactile/proprioceptive feedback could correct trajectories mid-push—Experiment 1 swept `execute ∈ {25, 10, 5, 1}` (`2, 5, 10, 50` planning calls/episode) across the full `50`-episode validation bank after a `5`-episode smoke check (`projection.json` projected `913.2 s` total across 100 interval-1 episodes).

### Results

![Replanning frequency comparison](../../runs/tactile-pusht/followup/replanning/comparison.png)

| Condition | Exec interval | Calls / ep | Success | Mean pos err (med) | Mean angle err (rad) | Mean combined err | Mean min combined | Contact recovery | Mean s / ep |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `curriculum-25` | 25 | 2.0 | **38.0% (19/50)** | 37.10 (23.90) | 0.359 | **64.29** | **44.79** | **71.2%** | 0.43 |
| `curriculum-10` | 10 | 5.0 | 10.0% (5/50) | 26.70 (20.71) | 0.347 | 97.86 | 57.52 | 67.6% | 0.99 |
| `curriculum-5` | 5 | 10.0 | 12.0% (6/50) | **25.97** (20.92) | **0.290** | 106.64 | 60.63 | 66.3% | 1.89 |
| `curriculum-1` | 1 | 50.0 | 14.0% (7/50) | 27.79 (23.00) | 0.328 | 132.72 | 64.71 | 64.5% | 9.06 |
| `abrupt-25` | 25 | 2.0 | **22.0% (11/50)** | 36.97 (26.61) | 0.393 | **81.38** | **45.53** | 68.1% | 0.53 |
| `abrupt-10` | 10 | 5.0 | 8.0% (4/50) | 36.38 (24.03) | 0.421 | 109.52 | 65.61 | 66.9% | 1.14 |
| `abrupt-5` | 5 | 10.0 | 10.0% (5/50) | **33.50** (22.17) | 0.386 | 111.98 | 62.48 | **68.8%** | 1.84 |
| `abrupt-1` | 1 | 50.0 | 8.0% (4/50) | 34.55 (25.66) | **0.373** | 143.47 | 75.49 | 51.4% | 9.08 |

**Paired episode comparisons (`execute=25` minus faster replanning):**
- `curriculum-25 − curriculum-10`: **`+28.0 pp`** (95% CI `+16.0` to `+40.0 pp`; `14` wins, `0` losses, `36` ties)
- `curriculum-25 − curriculum-5`: **`+26.0 pp`** (95% CI `+12.0` to `+40.0 pp`; `14` wins, `1` loss, `35` ties)
- `curriculum-25 − curriculum-1`: **`+24.0 pp`** (95% CI `+10.0` to `+38.0 pp`; `14` wins, `2` losses, `34` ties)
- `abrupt-25 − abrupt-10`: **`+14.0 pp`** (95% CI `+2.0` to `+26.0 pp`; `9` wins, `2` losses, `39` ties)
- `abrupt-25 − abrupt-1`: **`+14.0 pp`** (95% CI `0.0` to `+28.0 pp`; `10` wins, `3` losses, `37` ties)

### Failure Diagnostics & Interpretation
| Condition | `no_contact` | `limited_block_motion` | `block_moved_away` | `block_goal_without_pusher` | `unrecovered_contact_loss` |
|---|---:|---:|---:|---:|---:|
| `curriculum-25` | 6 | 3 | 13 | 13 | 23 |
| `curriculum-10` | 9 | 5 | 11 | 21 | 32 |
| `curriculum-5` | 12 | 4 | 10 | 21 | 28 |
| `curriculum-1` | 12 | 6 | 10 | 20 | 27 |
| `abrupt-25` | 1 | 6 | 15 | 12 | 29 |
| `abrupt-10` | 7 | 8 | 12 | 24 | 35 |
| `abrupt-5` | 7 | 7 | 12 | 23 | 31 |
| `abrupt-1` | 14 | 10 | 11 | 19 | 31 |

Even though `curriculum-5` and `curriculum-1` achieved *lower* final block position errors (`25.97–27.79` vs. `37.10`) and `abrupt-1` had lower block angle error (`0.373` vs. `0.393`), overall success collapsed because **combined pusher+block error doubled (`64.29 → 132.72` for `curriculum`, `81.38 → 143.47` for `abrupt`)**:
- `block_goal_without_pusher` jumped from `13 → 20–21` (`curriculum`) and `12 → 19–24` (`abrupt`).
- `no_contact` episodes surged from `6 → 12` (`curriculum`) and `1 → 14` (`abrupt`), and `contact_fraction` fell monotonically with faster replanning (`0.232 → 0.182` for `curriculum`; `0.241 → 0.124` for `abrupt`).
- *Inference from code + diagnostics:* Because `Planner` has no warm start and re-solves from scratch every `execute` steps using only blind history—where block pose is weakly observable during free motion—re-encoding from blind history every 1–10 steps repeatedly re-anchors onto drifting latent estimates, pulling the pusher away from the block or failing to initiate contact (`replanning/selected.json` retained `execute=25` for all subsequent experiments).

---

## Experiment 2 — Contact Initialization & Sensory History

### Motivation & Protocol
When initialized from arbitrary replay starts (`standard`), the pusher begins out of contact with the block (`initial_combined_error = 126.84`, `no_contact` failures present). Experiment 2 separated **initial localization without touch** from **closed-loop pushing once contact has occurred**, and tested whether the 8-step sensory history is genuinely used. Using replayed validation episodes (`50` episodes per bank, matched on initial combined difficulty and excluding already-solved starts), five conditions were evaluated at `execute=25`:
- **`standard`:** Default validation starts (`1`-step initial `SensoryHistory` with zero velocity/action).
- **`contact`:** Expert prefix replayed up to an active-contact frame (`t >= 7`), retaining the authentic **8-step sensory history** (`tactile`, `proprio`, `past_action`).
- **`contact-only`:** Identical initial states and episodes (`init_comb = 127.41`) as `contact`, except history before the current frame is discarded (`1`-step current contact reading with zeroed `past_action`).
- **`recent`:** Prefix ends out of contact, but tactile contact occurred within the preceding `7` frames (`init_comb = 117.14`), keeping the 8-step history.
- **`no-history`:** Prefix ends out of contact with **no** tactile contact in the preceding `7` frames (`init_comb = 133.05`), keeping the 8-step history.

### Results

![Contact initialization comparison](../../runs/tactile-pusht/followup/contact_initialized/comparison.png)

| Bank (`n=50`) | Model | Success | Success / contacted | Mean pos err (med) | Mean angle err | Mean comb err | Mean init err | Contact frac | Losses / Recovery |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `standard` | `teacher` | 92.0% (46/50) | 37/41 | 7.13 (4.04) | 0.099 | 16.14 | 126.84 | 0.230 | 87 / 64.4% |
| `standard` | `curriculum` | 38.0% (19/50) | 15/40 | 37.10 (23.90) | 0.359 | 64.29 | 126.84 | 0.232 | 118 / 71.2% |
| `standard` | `abrupt` | 22.0% (11/50) | 11/49 | 36.97 (26.61) | 0.393 | 81.38 | 126.84 | 0.241 | 116 / 68.1% |
| `contact` | `teacher` | 90.0% (45/50) | 45/50 | 7.83 (3.56) | 0.099 | 13.05 | 127.41 | 0.218 | 85 / 50.6% |
| `contact` | `curriculum` | **52.0% (26/50)** | **26/50** | **23.29** (17.02) | **0.278** | **48.42** | 127.41 | **0.264** | 141 / 68.8% |
| `contact` | `abrupt` | **44.0% (22/50)** | **22/50** | **28.89** (23.54) | **0.258** | 64.68 | 127.41 | **0.261** | 111 / 64.9% |
| `contact-only` | `teacher` | 90.0% (45/50) | 45/50 | 8.34 (3.96) | 0.109 | 13.02 | 127.41 | 0.217 | 94 / 56.4% |
| `contact-only` | `curriculum` | 36.0% (18/50) | 18/50 | 34.07 (24.23) | 0.309 | 59.12 | 127.41 | 0.228 | 131 / 67.2% |
| `contact-only` | `abrupt` | 30.0% (15/50) | 15/50 | 35.24 (27.58) | 0.296 | 69.31 | 127.41 | 0.238 | 120 / 63.3% |
| `recent` | `teacher` | 96.0% (48/50) | 40/42 | 8.22 (3.71) | 0.043 | 13.32 | 117.14 | 0.154 | 61 / 54.1% |
| `recent` | `curriculum` | 48.0% (24/50) | 21/42 | 33.72 (17.82) | 0.286 | 57.63 | 117.14 | 0.202 | 98 / 66.3% |
| `recent` | `abrupt` | 40.0% (20/50) | 19/44 | 28.98 (23.90) | 0.290 | 62.04 | 117.14 | 0.191 | 96 / 70.8% |
| `no-history` | `teacher` | 94.0% (47/50) | 37/40 | 6.40 (4.43) | 0.057 | 15.14 | 133.05 | 0.220 | 74 / 55.4% |
| `no-history` | `curriculum` | 44.0% (22/50) | 20/46 | 30.07 (22.03) | 0.342 | 57.83 | 133.05 | 0.234 | 93 / 62.4% |
| `no-history` | `abrupt` | 34.0% (17/50) | 16/45 | 37.43 (25.16) | 0.387 | 85.35 | 133.05 | 0.252 | 93 / 64.5% |

### Key Takeaways
- **Localization vs. manipulation:** Even with roughly matched initial combined error (`127.41` vs. `126.84`), starting in contact raised `curriculum` from `38% → 52%` (`+14 pp`) and doubled `abrupt` from `22% → 44%` (`+22 pp`), cutting mean block position error from `37.10 → 23.29` (`curriculum`) and `36.97 → 28.89` (`abrupt`). Meanwhile, `recent` (`init_comb = 117.14`) achieved `48% / 40%`, and `no-history` (`init_comb = 133.05`, where the expert replay already built causal state/action history even without touch) still outperformed `standard` (`44% / 34%`).
- **Controlled isolation of 8-step history (`contact` vs. `contact-only` on identical start states):** Keeping the preceding 7 frames improved `curriculum` by **`+16.0 pp`** (`52% vs. 36%`, 95% CI `+2.0` to `+30.0 pp`; `11` wins, `3` losses, `36` ties) and `abrupt` by **`+14.0 pp`** (`44% vs. 30%`, 95% CI `-2.0` to `+30.0 pp`; `12` wins, `5` losses, `33` ties), while leaving the visual teacher unchanged (`90%` vs. `90%`).
- **Remaining bottleneck:** Even under `contact`, `curriculum` and `abrupt` still suffered `21` and `22` `unrecovered_contact_loss` failures respectively (out of `50`), compared to just `1` for the teacher (`contact_losses` `141 / 111` vs. `85`).

---

## Experiment 3 — Checkpoint Selection (Validation MSE vs. Closed-Loop Control)

### Motivation & Protocol
In the pilot, checkpoints were selected strictly by lowest held-out blind prediction MSE (`best.pt`: update `10,500` for `curriculum`, `9,250` for `abrupt`), even though checkpoint progression snapshots in [`RESULTS.md`](RESULTS.md) hinted at later-update improvement and `latest.pt` (`12,000`) had higher blind teacher alignment. Experiment 3 evaluated both saved weight checkpoints (`best.pt` and `latest.pt`) per student on a 15-episode screen and the full 50-episode validation bank ([`manifest.json`](../../runs/tactile-pusht/followup/checkpoint_selection/manifest.json)).

### Results

![Checkpoint selection comparison](../../runs/tactile-pusht/followup/checkpoint_selection/comparison.png)

| Model | Update | Exclusively blind updates | Val pred MSE | Alignment | Train GPU h | 15-ep screen | 50-ep val success | Mean pos err | Mean angle err | Recovery |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `curriculum` (`best.pt`) | 10,500 | 1,500 | **0.40150** | 0.9175 | 6.07 | 46.7% (7/15) | 38.0% (19/50) | 37.10 | 0.359 | 71.2% |
| `curriculum` (`latest.pt`) | **12,000** | 3,000 | 0.41550 | **0.9254** | 6.93 | **60.0% (9/15)** | **40.0% (20/50)** | **30.16** | **0.345** | **71.7%** |
| `abrupt` (`best.pt`) | 9,250 | 9,250 | **0.37705** | 0.9164 | 3.04 | **33.3% (5/15)** | 22.0% (11/50) | 36.97 | 0.393 | 68.1% |
| `abrupt` (`latest.pt`) | **12,000** | 12,000 | 0.40127 | **0.9273** | 3.93 | 26.7% (4/15) | **30.0% (15/50)** | **33.69** | **0.364** | **72.3%** |

**Paired control-selected vs. MSE-selected differences (50 validation episodes):**
- **`curriculum` (`12,000 − 10,500`):** **`+2.0 pp`** (`40.0% vs. 38.0%`, 95% CI `-14.0` to `+18.0 pp`; `9` wins, `8` losses, `33` ties; block position error improved `37.10 → 30.16`).
- **`abrupt` (`12,000 − 9,250`):** **`+8.0 pp`** (`30.0% vs. 22.0%`, 95% CI `-6.0` to `+22.0 pp`; `9` wins, `5` losses, `36` ties; `unrecovered_contact_loss` dropped `29 → 20`).

Notice that **lower held-out blind prediction MSE inversely ordered control quality** within both training runs: `latest.pt` had higher prediction MSE (`0.4155` vs `0.4015`; `0.4013` vs `0.3770`) yet higher same-state alignment (`0.9254 / 0.9273` vs `0.9175 / 0.9164`) and higher closed-loop validation success (`+2.0 pp` and `+8.0 pp`), justifying `latest.pt` selection and motivating Experiment 6's `12k → 21k` continuation.

---

## Experiment 4 — Shared Validation Bank Evaluation

### Motivation & Protocol
In the pilot ([`RESULTS.md`](RESULTS.md)), `Original Fast-LeWM` and `teacher` were evaluated only on the 50 official bank episodes (`98%`), whereas blind students were evaluated on the separate `validation` (`50`) and `test` (`100`) banks. Experiment 4 evaluated all active baselines and student checkpoints side-by-side on the exact same 50-episode validation bank (`execute=25`, `seed = 42 + episode_id`).

### Results

| Controller | Checkpoint / Mode | Success | Mean pos err (med) | Mean angle err | Mean comb err | Mean min comb | Losses / Recovery |
|---|---|---:|---:|---:|---:|---:|---:|
| `vision` | Base Fast-LeWM (`vision`) | **94.0% (47/50)** | **5.90** (3.11) | **0.054** | **12.71** | **7.01** | 75 / 57.3% |
| `teacher` | `teacher-joint/best.pt` (`full`) | 92.0% (46/50) | 7.13 (4.04) | 0.099 | 16.14 | 8.76 | 87 / 64.4% |
| `curriculum-control-selected` | `curriculum-42/latest.pt` (`12k`, `blind`) | 40.0% (20/50) | 30.16 (21.42) | 0.345 | 67.58 | 38.98 | 113 / 71.7% |
| `curriculum` | `curriculum-42/best.pt` (`10.5k`, `blind`) | 38.0% (19/50) | 37.10 (23.90) | 0.359 | 64.29 | 44.79 | 118 / 71.2% |
| `abrupt-control-selected` | `abrupt-42/latest.pt` (`12k`, `blind`) | 30.0% (15/50) | 33.69 (24.69) | 0.364 | 70.20 | 45.29 | 119 / 72.3% |
| `abrupt` | `abrupt-42/best.pt` (`9.25k`, `blind`) | 22.0% (11/50) | 36.97 (26.61) | 0.393 | 81.38 | 45.53 | 116 / 68.1% |

- **`teacher` vs. `vision`:** `-2.0 pp` (`92.0% vs. 94.0%`, 95% CI `-10.0` to `+6.0 pp`; `2` wins, `3` losses, `45` ties), confirming the multimodal adaptation (`stage 1 + 2`) preserved Fast-LeWM's closed-loop performance on a shared bank.
- **`curriculum-12k` vs. `abrupt-12k`:** `+10.0 pp` (`40.0% vs. 30.0%`, 95% CI `-6.0` to `+26.0 pp`; `12` wins, `7` losses, `31` ties) — substantially narrower than the `Best-MSE` `16.0 pp` gap (`38% vs. 22%`) once checkpoint selection mismatch was corrected, and not statistically separated on 50 episodes.

---

## Experiment 5 — Teacher Modality Utilization (Online Ablations & Offline Diagnostics)

### Motivation & Protocol
Because blind students distill latents and predictions from the frozen multimodal `teacher`, student quality hinges on whether the teacher itself actually encodes and uses tactile, proprioceptive, and past-action streams when planning—or whether its multimodal residual is a small perturbation on top of pixels. Experiment 5 tested both:
1. **Closed-loop rollouts (`10` validation episodes, `execute=25`):** Ablating or donor-shuffling online modalities of `teacher-joint/best.pt` while keeping the same full-modality offline goal latents:
   - `full` (unmodified), `tactile` (zeroed/masked), `proprio` (zeroed/masked), `both` (both zeroed), `vision` (online pixels removed), `shuffle-tactile`, `shuffle-proprio`, `shuffle-action` (consecutive stream substituted from a held-out donor episode `(i + 1) % n`).
2. **Offline representation & action-ranking diagnostics (`128` validation windows = `16` minibatches × `8` samples; `48` with active contact, `80` without):** Measuring L2/cosine shift relative to `base = teacher.encode(x)`, 5-block prefix prediction MSE against `base` targets, residual ratio `||base - visual|| / ||visual||`, and how often substituting the ablated latent `z` changed the argmin across `8` candidate action sequences.

### Results — Closed-Loop Rollouts (`n = 10` episodes)

| Condition | Online inputs altered | Success | Mean pos err (med) | Mean angle err | Mean comb err | Mean min comb | Losses / Recovery |
|---|---|---:|---:|---:|---:|---:|---:|
| `full` | None | **90.0% (9/10)** | 5.80 (3.50) | 0.087 | 12.39 | 8.31 | 17 / 58.8% |
| `tactile` | Tactile disabled | **90.0% (9/10)** | 5.92 (3.57) | 0.097 | 11.61 | 8.76 | 20 / 70.0% |
| `proprio` | Proprio disabled | **90.0% (9/10)** | 7.75 (6.08) | 0.098 | 15.10 | 10.18 | 20 / 70.0% |
| `both` | Tactile + proprio disabled | **90.0% (9/10)** | 5.83 (3.52) | 0.082 | 12.19 | 8.66 | 19 / 68.4% |
| `shuffle-tactile` | Donor tactile stream | **90.0% (9/10)** | 9.28 (2.79) | 0.133 | 15.43 | 8.84 | 19 / 63.2% |
| `shuffle-proprio` | Donor proprio stream | **100.0% (10/10)** | 4.33 (2.93) | 0.037 | 9.01 | 6.17 | 20 / 65.0% |
| `shuffle-action` | Donor past-action stream | **100.0% (10/10)** | 4.00 (3.79) | 0.047 | 8.91 | 5.67 | 15 / 53.3% |
| `vision` | **Online pixels removed** | **0.0% (0/10)** | 40.56 (41.75) | 0.287 | 154.12 | 81.66 | 18 / 61.1% |

### Results — Offline Teacher Diagnostics (`128` validation windows; [`offline.json`](../../runs/tactile-pusht/followup/teacher_ablations/offline.json))

| Ablation | Contact | Mean latent L2 change | Mean cosine sim | Prefix MSE | Top-8 candidate changed |
|---|---|---:|---:|---:|---:|
| `full` | True | 0.0000 | 1.0000 | 0.0149 | 0.0% |
| `full` | False | 0.0000 | 1.0000 | 0.0091 | 0.0% |
| `tactile` | True | 0.0877 | 1.0000 | 0.0156 | 0.0% |
| `tactile` | False | 0.0480 | 1.0000 | 0.0090 | 0.0% |
| `proprio` | True | 0.1273 | 0.9999 | 0.0166 | 0.0% |
| `proprio` | False | 0.1219 | 1.0000 | 0.0091 | 0.0% |
| `both` | True | 0.1807 | 0.9999 | 0.0168 | 0.0% |
| `both` | False | 0.1499 | 0.9999 | 0.0091 | 0.0% |
| `shuffle-tactile` | True | 0.0890 | 1.0000 | 0.0154 | 0.0% |
| `shuffle-tactile` | False | 0.0434 | 1.0000 | 0.0091 | 0.0% |
| `shuffle-proprio` | True | 0.1262 | 0.9999 | 0.0167 | 0.0% |
| `shuffle-proprio` | False | 0.1275 | 1.0000 | 0.0092 | 0.0% |
| `shuffle-action` | True | 0.0351 | 1.0000 | 0.0149 | 0.0% |
| `shuffle-action` | False | 0.0528 | 1.0000 | 0.0093 | 0.0% |
| `vision` | True | **13.3677** | **-0.0553** | **1.0281** | **87.5%** |
| `vision` | False | **13.9840** | **-0.0417** | **1.0705** | **82.5%** |

* **Median multimodal residual norm / visual latent norm:** **`0.0190`** (`mean = 0.0195`).
* **Interpretation:** Although tactile residual L2 shift nearly doubles during active contact (`0.0877` vs. `0.0480`), the multimodal residual remains under `2%` of the visual embedding magnitude. Even removing or corrupting touch, proprioception, and past actions simultaneously produces `> 0.9999` cosine similarity, virtually identical prefix prediction MSE (`0.0149 → 0.0168` in contact, `0.0091 → 0.0091` out of contact), `0.0%` changes to offline top-8 action ranking, and zero drop in closed-loop success (`9/10` or `10/10`). Conversely, dropping pixels causes complete collapse (`0/10`, cosine `-0.05`, `82.5%–87.5%` action flips). Because the multimodal teacher had no visual dropout/masking during its own training, it stayed almost purely vision-driven—explaining why blind students cannot inherit strong contact-localization geometry solely by regressing to teacher latents without dedicated blind adaptation (the focus of Experiment 6 and the running `scratch` / `blind-self` controls).

---

## Synthesis & Implications for Remaining Runs

Taken together, **Experiments 1–5** diagnose the blind student performance ceiling (`30%–40%` on standard validation vs. `92%` teacher) as a combination of three concrete factors:
1. **Teacher modality collapse onto vision (Exp 5):** Only `~1.9%` of the teacher latent norm comes from the tactile/proprio/action residual, so student distillation targets carry weak tactile/proprioceptive signal during early training.
2. **Initial localization & history dependence (Exp 2):** When given contact + 8-step sensory history (`contact`), blind success reaches `52%` (`curriculum`) / `44%` (`abrupt`), and discarding history drops both by `14–16 pp`; free-space initial localization and `unrecovered_contact_loss` (`~20–29` episodes) remain the dominant failures.
3. **Objective–control mismatch & under-training (Exp 1 & 3):** Shorter replanning intervals amplify blind state drift rather than fixing it, while continuing blind optimization from `9.25k/10.5k` to `12k` already yielded `+2 pp` and `+8 pp` despite slightly higher validation MSE—motivating **Experiment 6 (`12,000 → 21,000` blind updates)** and the **locked 100-episode final comparison** currently running in `8766838`.
