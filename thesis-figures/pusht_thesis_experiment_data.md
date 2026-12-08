# Push-T thesis experiment data — updated results

This update incorporates the saved LeWAM DAgger 12k, 17k, 27k, and separate integration-initialized 15k runs, plus deterministic DAgger through 26k. The tables below are generated directly from experiment statistics and episode records. Percentages are official any-step success unless labeled otherwise. Each reported evaluation uses 100 episodes. The regular generated held-out bank and random OOD bank are distinct. These are single-seed experiments; repeated evaluations of the same held-out bank are not independent validation.

LeWAM DAgger student steps exclude 5,000 teacher-adaptation updates. Equal downstream update counts do not establish equal GPU-hours: architecture, online labeling, training examples, prior pretraining, and planning inference differ. The 15k integration-initialized run starts from a different checkpoint and is not a continuation of the 12k/17k/27k sequence. Contact initialization also changes pusher position and observation history; it is not a touch-only intervention. Visual teacher results use observations unavailable to blind policies.

## Latest checkpoint results

### BC and LeWAM on generated held-out bank

| Method / condition | Checkpoint / method | Official success | Episodes | Source under runs/tactile-pusht |
|---|---|---:|---:|---|
| Official | BC 17k | 48% | 100 | `pusht-bc-17k/statistics.json` |
| Official | BC-Flow 17k | 17% | 100 | `pusht-flow-imitation-baselines/statistics.json` |
| Official | LeWAM Direct | 38% | 100 | `lewam-curriculum-dagger-12k/statistics.json` |
| Official | LeWAM Best-of-K | 52% | 100 | `lewam-curriculum-dagger-12k/statistics.json` |
| Official | LeWAM Gradient | 57% | 100 | `lewam-curriculum-dagger-12k/statistics.json` |

### DAgger policies and LeWAM on generated held-out bank

| Method / condition | Checkpoint / method | Official success | Episodes | Source under runs/tactile-pusht |
|---|---|---:|---:|---|
| Official | DAgger policy 17k | 56% | 100 | `pusht-extended-training-dagger/evaluations/deterministic-dagger/step-17000` |
| Official | DAgger-Flow 17k | 39% | 100 | `pusht-flow-imitation-baselines/statistics.json` |
| Official | LeWAM + DAgger Direct | 62% | 100 | `lewam-curriculum-dagger-12k/statistics.json` |
| Official | LeWAM + DAgger Best-of-K | 61% | 100 | `lewam-curriculum-dagger-12k/statistics.json` |
| Official | LeWAM + DAgger Gradient | 63% | 100 | `lewam-curriculum-dagger-12k/statistics.json` |

### Random OOD bank: all methods with recorded results

| Method / condition | Checkpoint / method | Official success | Episodes | Source under runs/tactile-pusht |
|---|---|---:|---:|---|
| Official | Standard BC 12k | 4% | 100 | `pusht-heldout-diagnostics/statistics.json` |
| Official | Fast-LeWM CEM 12k | 4% | 100 | `pusht-heldout-diagnostics/statistics.json` |
| Official | Fast-LeWM + BC 12k | 5% | 100 | `pusht-heldout-diagnostics/statistics.json` |
| Official | Fast-LeWM + BC 21k | 5% | 100 | `pusht-heldout-diagnostics/statistics.json` |
| Official | LeWAM direct 12k | 9% | 100 | `pusht-heldout-diagnostics/statistics.json` |
| Official | LeWAM best-of-K 12k | 11% | 100 | `pusht-heldout-diagnostics/statistics.json` |
| Official | LeWAM gradient 12k | 5% | 100 | `pusht-heldout-diagnostics/statistics.json` |
| Official | Visual Fast-LeWM teacher | 20% | 100 | `pusht-heldout-diagnostics/statistics.json` |
| Official | Visual LeWAM teacher | 28% | 100 | `pusht-heldout-diagnostics/statistics.json` |
| Official | LeWAM DAgger Direct 12k | 12% | 100 | `lewam-curriculum-dagger-12k/statistics.json` |
| Official | LeWAM DAgger Direct 17k | 14% | 100 | `lewam-curriculum-dagger-27k/statistics.json` |
| Official | LeWAM DAgger Direct 27k | 17% | 100 | `lewam-curriculum-dagger-27k/statistics.json` |
| Official | LeWAM DAgger Direct init-2k 15k | 16% | 100 | `lewam-curriculum-dagger-integration2k-15k/statistics.json` |
| Official | LeWAM DAgger Best-of-K 12k | 11% | 100 | `lewam-curriculum-dagger-12k/statistics.json` |
| Official | LeWAM DAgger Best-of-K 17k | 13% | 100 | `lewam-curriculum-dagger-27k/statistics.json` |
| Official | LeWAM DAgger Best-of-K 27k | 17% | 100 | `lewam-curriculum-dagger-27k/statistics.json` |
| Official | LeWAM DAgger Best-of-K init-2k 15k | 9% | 100 | `lewam-curriculum-dagger-integration2k-15k/statistics.json` |
| Official | LeWAM DAgger Gradient 12k | 7% | 100 | `lewam-curriculum-dagger-12k/statistics.json` |
| Official | LeWAM DAgger Gradient 17k | 17% | 100 | `lewam-curriculum-dagger-27k/statistics.json` |
| Official | LeWAM DAgger Gradient 27k | 10% | 100 | `lewam-curriculum-dagger-27k/statistics.json` |
| Official | LeWAM DAgger Gradient init-2k 15k | 11% | 100 | `lewam-curriculum-dagger-integration2k-15k/statistics.json` |

### DAgger checkpoint learning curves (held-out, not validation)

| Method / condition | Checkpoint / method | Official success | Episodes | Source under runs/tactile-pusht |
|---|---|---:|---:|---|
| DAgger deterministic policy | 12 | 48% | 100 | `pusht-extended-training-dagger/evaluations/deterministic-dagger/step-12000` |
| DAgger deterministic policy | 17 | 56% | 100 | `pusht-extended-training-dagger/evaluations/deterministic-dagger/step-17000` |
| DAgger deterministic policy | 26 | 51% | 100 | `pusht-extended-training-dagger/evaluations/deterministic-dagger/step-26000` |
| LeWAM DAgger Direct | 12 | 62% | 100 | `lewam-curriculum-dagger-12k/statistics.json` |
| LeWAM DAgger Direct | 17 | 67% | 100 | `lewam-curriculum-dagger-27k/statistics.json` |
| LeWAM DAgger Direct | 27 | 68% | 100 | `lewam-curriculum-dagger-27k/statistics.json` |
| LeWAM DAgger Best-of-K | 12 | 61% | 100 | `lewam-curriculum-dagger-12k/statistics.json` |
| LeWAM DAgger Best-of-K | 17 | 62% | 100 | `lewam-curriculum-dagger-27k/statistics.json` |
| LeWAM DAgger Best-of-K | 27 | 72% | 100 | `lewam-curriculum-dagger-27k/statistics.json` |
| LeWAM DAgger Gradient | 12 | 63% | 100 | `lewam-curriculum-dagger-12k/statistics.json` |
| LeWAM DAgger Gradient | 17 | 63% | 100 | `lewam-curriculum-dagger-27k/statistics.json` |
| LeWAM DAgger Gradient | 27 | 70% | 100 | `lewam-curriculum-dagger-27k/statistics.json` |

### Progressive versus abrupt masking

| Method / condition | Checkpoint / method | Official success | Episodes | Source under runs/tactile-pusht |
|---|---|---:|---:|---|
| Progressive curriculum | 12k | 41% | 100 | `frozen-jepa-policy/REPORT.md` |
| Progressive curriculum | 21k | 43% | 100 | `frozen-jepa-policy/REPORT.md` |
| Abrupt removal | 12k | 28% | 100 | `frozen-jepa-policy/REPORT.md` |
| Abrupt removal | 21k | 37% | 100 | `frozen-jepa-policy/REPORT.md` |

### OOD contact initialization

| Method / condition | Checkpoint / method | Official success | Episodes | Source under runs/tactile-pusht |
|---|---|---:|---:|---|
| Standard start | Standard BC | 4% | 100 | `pusht-heldout-diagnostics/statistics.json` |
| Contact initialized | Standard BC | 6% | 100 | `pusht-heldout-diagnostics/statistics.json` |
| Standard start | Fast-LeWM CEM | 4% | 100 | `pusht-heldout-diagnostics/statistics.json` |
| Contact initialized | Fast-LeWM CEM | 5% | 100 | `pusht-heldout-diagnostics/statistics.json` |
| Standard start | Fast-LeWM + BC 12k | 5% | 100 | `pusht-heldout-diagnostics/statistics.json` |
| Contact initialized | Fast-LeWM + BC 12k | 5% | 100 | `pusht-heldout-diagnostics/statistics.json` |
| Standard start | Fast-LeWM + BC 21k | 5% | 100 | `pusht-heldout-diagnostics/statistics.json` |
| Contact initialized | Fast-LeWM + BC 21k | 5% | 100 | `pusht-heldout-diagnostics/statistics.json` |
| Standard start | LeWAM direct | 9% | 100 | `pusht-heldout-diagnostics/statistics.json` |
| Contact initialized | LeWAM direct | 19% | 100 | `pusht-heldout-diagnostics/statistics.json` |
| Standard start | LeWAM best-of-K | 11% | 100 | `pusht-heldout-diagnostics/statistics.json` |
| Contact initialized | LeWAM best-of-K | 17% | 100 | `pusht-heldout-diagnostics/statistics.json` |
| Standard start | LeWAM gradient | 5% | 100 | `pusht-heldout-diagnostics/statistics.json` |
| Contact initialized | LeWAM gradient | 17% | 100 | `pusht-heldout-diagnostics/statistics.json` |

### lewam-curriculum-dagger-12k: full reported evaluation summary

**expert bank**

| Policy | Official | Object only | Initially unsolved | Final block error | Contact fraction | No-contact episodes | Inference ms/query | n |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| DAgger Direct | 62.0% | 73.0% | 53.1 | 27.4 | 34.3% | 9.0% | 47.5 | 100 |
| Original Direct | 38.0% | 59.0% | 23.4 | 40.6 | 33.5% | 6.0% | 47.8 | 100 |
| DAgger Best-of-K | 61.0% | 71.0% | 50.0 | 25.5 | 35.2% | 9.0% | 118.8 | 100 |
| Original Best-of-K | 52.0% | 66.0% | 42.2 | 31.2 | 30.6% | 9.0% | 115.7 | 100 |
| DAgger Gradient | 63.0% | 75.0% | 54.7 | 25.9 | 32.9% | 8.0% | 329.2 | 100 |
| Original Gradient | 57.0% | 71.0% | 45.3 | 28.3 | 25.5% | 8.0% | 259.8 | 100 |
| Standard BC | 40.0% | 62.0% | NA | 39.5 | 42.7% | 4.0% | 2.7 | 100 |
| BC-Flow | 17.0% | 56.0% | 12.5 | 51.4 | 32.9% | 9.0% | 47.0 | 100 |
| DAgger-Flow 12k | 26.0% | 59.0% | 18.8 | 43.8 | 35.2% | 6.0% | 47.1 | 100 |
| DAgger-Flow 17k | 39.0% | 63.0% | 29.7 | 44.1 | 37.7% | 8.0% | 47.7 | 100 |

**ood bank**

| Policy | Official | Object only | Initially unsolved | Final block error | Contact fraction | No-contact episodes | Inference ms/query | n |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| DAgger Direct | 12.0% | 16.0% | 12.0 | 34.5 | 15.4% | 40.0% | 47.7 | 100 |
| Original Direct | 9.0% | 12.0% | 9.0 | 42.2 | 14.9% | 40.0% | 40.0 | 100 |
| DAgger Best-of-K | 11.0% | 12.0% | 11.0 | 36.9 | 10.1% | 48.0% | 118.5 | 100 |
| Original Best-of-K | 11.0% | 14.0% | 11.0 | 39.2 | 10.8% | 45.0% | 119.8 | 100 |
| DAgger Gradient | 7.0% | 14.0% | 7.0 | 35.5 | 9.0% | 52.0% | 333.1 | 100 |
| Original Gradient | 5.0% | 9.0% | 5.0 | 40.2 | 10.0% | 45.0% | 326.0 | 100 |
| Standard BC | 4.0% | 10.0% | NA | 40.1 | 14.6% | 53.0% | 1.9 | 100 |

Source: `lewam-curriculum-dagger-12k/statistics.json`. Collection: 300 learner episodes and 3000 expert queries. See the saved report for paired bootstrap intervals and compute accounting.

### lewam-curriculum-dagger-integration2k-15k: full reported evaluation summary

**expert bank**

| Policy | Official | Object only | Initially unsolved | Final block error | Contact fraction | No-contact episodes | Inference ms/query | n |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| DAgger Direct | 72.0% | 80.0% | 67.2 | 21.2 | 34.9% | 8.0% | 39.7 | 100 |
| Original Direct | 38.0% | 59.0% | 23.4 | 40.6 | 33.5% | 6.0% | 47.8 | 100 |
| DAgger Best-of-K | 75.0% | 84.0% | 71.9 | 20.1 | 34.8% | 9.0% | 101.4 | 100 |
| Original Best-of-K | 52.0% | 66.0% | 42.2 | 31.2 | 30.6% | 9.0% | 115.7 | 100 |
| DAgger Gradient | 64.0% | 74.0% | 54.7 | 22.5 | 31.3% | 11.0% | 269.4 | 100 |
| Original Gradient | 57.0% | 71.0% | 45.3 | 28.3 | 25.5% | 8.0% | 259.8 | 100 |
| Standard BC | 40.0% | 62.0% | NA | 39.5 | 42.7% | 4.0% | 2.7 | 100 |
| BC-Flow | 17.0% | 56.0% | 12.5 | 51.4 | 32.9% | 9.0% | 47.0 | 100 |
| DAgger-Flow 12k | 26.0% | 59.0% | 18.8 | 43.8 | 35.2% | 6.0% | 47.1 | 100 |
| DAgger-Flow 17k | 39.0% | 63.0% | 29.7 | 44.1 | 37.7% | 8.0% | 47.7 | 100 |

**ood bank**

| Policy | Official | Object only | Initially unsolved | Final block error | Contact fraction | No-contact episodes | Inference ms/query | n |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| DAgger Direct | 16.0% | 18.0% | 16.0 | 31.6 | 11.7% | 46.0% | 39.7 | 100 |
| Original Direct | 9.0% | 12.0% | 9.0 | 42.2 | 14.9% | 40.0% | 40.0 | 100 |
| DAgger Best-of-K | 9.0% | 10.0% | 9.0 | 34.0 | 9.4% | 52.0% | 99.5 | 100 |
| Original Best-of-K | 11.0% | 14.0% | 11.0 | 39.2 | 10.8% | 45.0% | 119.8 | 100 |
| DAgger Gradient | 11.0% | 14.0% | 11.0 | 34.9 | 9.3% | 51.0% | 267.2 | 100 |
| Original Gradient | 5.0% | 9.0% | 5.0 | 40.2 | 10.0% | 45.0% | 326.0 | 100 |
| Standard BC | 4.0% | 10.0% | NA | 40.1 | 14.6% | 53.0% | 1.9 | 100 |

Source: `lewam-curriculum-dagger-integration2k-15k/statistics.json`. Collection: 300 learner episodes and 3000 expert queries. See the saved report for paired bootstrap intervals and compute accounting.

### DAgger 17k and 27k: both evaluation banks

| Bank | Inference | Student updates | Official | Object-only | Initially unsolved official | Final block error | n |
|---|---|---:|---:|---:|---:|---:|---:|
| expert | direct | 17k | 67% | 75% | 57.8% | 23.47 | 100 |
| expert | direct | 27k | 68% | 77% | 60.9% | 23.25 | 100 |
| expert | best_of_k | 17k | 62% | 73% | 54.7% | 27.76 | 100 |
| expert | best_of_k | 27k | 72% | 78% | 64.1% | 21.85 | 100 |
| expert | grad | 17k | 63% | 74% | 53.1% | 25.70 | 100 |
| expert | grad | 27k | 70% | 75% | 57.8% | 23.79 | 100 |
| ood | direct | 17k | 14% | 18% | 14.0% | 30.26 | 100 |
| ood | direct | 27k | 17% | 21% | 17.0% | 31.11 | 100 |
| ood | best_of_k | 17k | 13% | 15% | 13.0% | 32.59 | 100 |
| ood | best_of_k | 27k | 17% | 18% | 17.0% | 33.00 | 100 |
| ood | grad | 17k | 17% | 20% | 17.0% | 32.13 | 100 |
| ood | grad | 27k | 10% | 20% | 10.0% | 37.71 | 100 |

Source: `lewam-curriculum-dagger-27k/statistics.json`. Paired 17k-to-27k intervals are in that file and the associated report.

## Earlier consolidated results

The following earlier snapshot is retained for its additional experiments. Its historical provenance notes describe what was available when that snapshot was assembled; the updated tables above were checked against local saved artifacts.

# Push-T thesis experiment data

**Purpose:** consolidated numerical results for thesis figures and analysis. Snapshot of results shared through December 7, 2026. Includes positive and negative results. Percentages are success rates, pp = percentage points; NA = unavailable (not zero).

## 0. Protocol and provenance

- Offline training: 500 expert-route demonstrations replayed with synchronized tactile sensing; 100 validation and 150 test trajectories. Original archive contains 18,685 noisy expert/human-replay trajectories. Blind input: tactile ring (32 taxels), pusher proprioception, causal history and past actions, fixed goal embedding; no online current block pose or RGB. Goal embedding can contain privileged reference visual information. Original evaluations begin with padded history and invalid/cleared tactile readings.
- Official success: combined pusher + block position error below 20 simulator units and block angle error below 20 degrees at any eligible step. Object-only success: block position below 20 and orientation below 20 degrees, ignoring pusher. Final errors are separate from any-step success.
- Unless specified otherwise, evaluations have 50 executed actions. LeWAM uses E=5 and native ten-action flow chunks; standard BC uses E=10 and 25-action chunks. Fast-LeWM original planner uses E=25. Training seed 42; paired bootstrap intervals describe episode uncertainty, not training-seed variability. Treat intervals as pointwise unless a correction is explicitly documented.
- LeWAM curriculum uses 5,000 multimodal adaptation updates + 12,000 student updates = 17,000 downstream updates. Upstream pretraining is not counted. BC and DAgger flow variants are trained from scratch in their trainable policy components (shared fixed goal encoder). DAgger adds online expert labels. The methods are not matched for upstream supervision or inference compute.
- **Keep evaluation banks separate:** A = original locked expert-derived bank, upstream overlap; B = generated perturbed expert-route bank, exact-match audit clear but not independent demonstration families; C = independently sampled hard random OOD bank, all initially object-unsolved; D = separate fresh fair-BC/analytical-refinement bank; E = earlier Fast-LeWM zero-shot stress suite. These are not interchangeable.
- Sources: user-shared BC-Flow, DAgger-Flow and BC continuation reports in this conversation; earlier LeWAM and frozen-encoder results retained in conversation context; four supplied pasted Fast-LeWM reports dated Dec 6–7 (the full stress-suite tables are reproduced in Appendix A). Newer LeWAM episode-level files and statistics.json were not supplied directly, so numbers from those reports are transcribed, not independently recomputed. Missing values are marked NA. Verify against original run artifacts before publication.

## 1. Main comparison — B: generated expert-route bank (100 episodes; 64 initially object-unsolved)

All success values are percent. Error units: simulator px and radians. Latency is milliseconds per planning/policy invocation, not per episode.

| Controller | Student/policy updates | Total downstream updates | Official | Object-only | Initially unsolved official | Initially unsolved object-only | Final block error | Final angle error | Final pusher error | Contact fraction (%) | No-contact episodes (%) | Latency (ms) | Extra expert queries |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Standard BC 12k | 12000 | 12000 | 40 | 62 | 29.7 | 40.6 | 39.52 | 0.331 | 32.72 | 42.7 | 4 | 2.7 | 0 |
| Standard BC 17k | 17000 | 17000 | 48 | 64 | 39.1 | 43.8 | 39.44 | 0.332 | 35.78 | 44.0 | 3 | 2.3 | 0 |
| BC-Flow 12k | 12000 | 12000 | 9 | 54 | NA | NA | 66.60 | 0.545 | 75.53 | 31.7 | NA | 47.5 | 0 |
| BC-Flow 17k | 17000 | 17000 | 17 | 56 | 12.5 | 31.3 | 51.43 | 0.418 | 77.93 | 32.9 | 9 | 47.0 | 0 |
| DAgger-Flow 12k | 12000 | 12000 | 26 | 59 | 18.8 | 35.9 | 43.77 | 0.337 | 38.16 | 35.2 | NA | 47.1 | 3000 |
| DAgger-Flow 17k | 17000 | 17000 | 39 | 63 | 29.7 | 42.2 | 44.09 | 0.392 | 35.96 | 37.7 | 8 | 47.7 | 4000 |
| Curriculum LeWAM direct | 12000 | 17000 | 38 | 59 | 23.4 | 35.9 | 40.61 | 0.351 | 19.74 | 33.5 | 6 | 47.8 | 0 |
| Curriculum LeWAM best-of-K | 12000 | 17000 | 52 | 66 | 42.2 | 46.9 | 31.18 | 0.324 | 20.87 | 30.6 | 9 | 115.7 | 0 |
| Curriculum LeWAM gradient | 12000 | 17000 | 57 | 71 | 45.3 | 54.7 | 28.35 | 0.301 | 25.86 | 25.5 | 8 | 259.8 | 0 |
| Multimodal visual LeWAM teacher best-of-K | NA | 5000 | 95 | 97 | 93.8 | 95.3 | 6.633 | 0.052 | 5.862 | 31.2 | 12 | 116 | 0 |

### Paired differences: B (95% CI; pp)

| A | B | Official A−B | Lower | Upper | Object-only A−B | Lower | Upper |
|---|---|---:|---:|---:|---:|---:|---:|
| LeWAM gradient | Standard BC 12k | 17 | 5 | 29 | 9 | -1 | 19 |
| LeWAM gradient | Standard BC 17k | 9 | -3 | 21 | 7 | -3 | 17 |
| LeWAM best-of-K | Standard BC 12k | 12 | 1 | 23 | 4 | -6 | 14 |
| LeWAM best-of-K | Standard BC 17k | 4 | -8 | 15 | 2 | -7 | 11 |
| LeWAM direct | Standard BC 12k | -2 | -13 | 8 | -3 | NA | NA |
| LeWAM direct | Standard BC 17k | -10 | -21 | 1 | -5 | -14 | 4 |
| LeWAM gradient | BC-Flow 17k | 40 | NA | NA | 15 | NA | NA |
| LeWAM gradient | DAgger-Flow 17k | 18 | 6 | 30 | 8 | NA | NA |
| LeWAM best-of-K | DAgger-Flow 17k | 13 | 1 | 25 | 3 | NA | NA |
| LeWAM direct | DAgger-Flow 17k | -1 | -13 | 11 | -4 | NA | NA |
| LeWAM gradient | DAgger-Flow 12k | 31 | 18 | 44 | 12 | NA | NA |
| LeWAM best-of-K | DAgger-Flow 12k | 26 | 14 | 39 | 7 | NA | NA |
| LeWAM direct | DAgger-Flow 12k | 12 | 1 | 24 | 0 | NA | NA |
| LeWAM gradient | LeWAM direct | 19 | 8 | 30 | 12 | 3 | 21 |
| LeWAM best-of-K | LeWAM direct | 14 | 3 | 26 | 7 | -3 | 17 |
| LeWAM gradient | LeWAM best-of-K | 5 | -5 | 15 | 5 | NA | NA |
| DAgger-Flow 12k | BC-Flow 12k | 17 | 9 | 26 | 5 | NA | NA |
| DAgger-Flow 17k | BC-Flow 17k | 22 | 10 | 34 | 7 | NA | NA |
| Standard BC 17k | Standard BC 12k | 8 | 0 | 16 | 2 | -3 | 8 |
| Standard BC 17k | BC-Flow 17k | 31 | 20 | 42 | 8 | -1 | 18 |
| Standard BC 17k | DAgger-Flow 17k | 9 | -3 | 21 | 1 | -9 | 11 |

Interpretation: gradient planning has the highest observed success and reduces final block error by 28.1% relative to BC 17k (continuous-error CI unavailable). The official advantage over BC 17k is inconclusive; gradient and best-of-K beat DAgger-Flow 17k on the reported pointwise paired intervals. The same-checkpoint planning vs direct comparison is a stronger control for the contribution of predictive inference. The new model does not yet establish the specific effect of progressive masking on LeWAM.

## 2. Hard OOD generalization — C: independently sampled random start-goal tasks

100 episodes, all initially object-unsolved. Goal block at (256,256), angle pi/4; goal pusher sampled independently within ±70 units subject to nonoverlap. Initial block offsets ±45, angle ±0.6 rad; pusher offsets ±65, nonoverlap; reject already object-solved starts. Seeds 90000+i. No exact initial/goal matches in upstream archive. Random goals not guaranteed feasible in 50 actions. Results use original 12k policy/student checkpoints, not BC 17k.

| Controller | Official (%) | Object-only (%) | Final block error | Final angle error | Final pusher error | Contact fraction (%) | No-contact episodes (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Standard BC 12k | 4 | 10 | 40.13 | 0.271 | 36.53 | 14.6 | 53 |
| Fast-LeWM curriculum 12k CEM | 4 | 6 | 41.20 | 0.325 | 81.56 | 7.4 | NA |
| Fast-LeWM curriculum 12k frozen encoder + BC | 5 | 12 | 41.60 | 0.299 | 37.89 | 17.8 | NA |
| Fast-LeWM curriculum 21k frozen encoder + BC | 5 | 9 | 43.77 | 0.304 | 40.15 | 15.9 | NA |
| LeWAM direct | 9 | 12 | 42.23 | 0.370 | 26.47 | 14.9 | 40 |
| LeWAM best-of-K | 11 | 14 | 39.21 | 0.323 | 27.39 | 10.8 | 45 |
| LeWAM gradient | 5 | 9 | 40.23 | 0.309 | 35.46 | 10.0 | 45 |
| Fast-LeWM multimodal visual teacher | 20 | 31 | NA | NA | NA | NA | NA |
| LeWAM multimodal visual teacher best-of-K | 28 | 34 | NA | NA | NA | NA | NA |

Paired official differences (pp, 95% CI): LeWAM best-of-K minus standard BC +7 [1,14]; best-of-K minus direct +2 [-4,7]; Fast-LeWM visual teacher minus blind curriculum CEM +16 [8,24]; LeWAM visual teacher best-of-K minus blind best-of-K +17 [9,25]. Absolute OOD success is low even with vision; not evidence of strong generalization.

### Hard OOD ablation: contact initialization

Goal-independent repositioning and seven real approach actions provided eight authentic observations before the normal 50-action budget. This intervention changes pusher position, contact and history together; it is not a pure tactile ablation.

| Controller | Official baseline | Official contact init | Object-only baseline | Object-only contact init | Official difference (pp) | Official 95% CI | Object-only difference (pp) | Object-only 95% CI |
|---|---:|---:|---:|---:|---:|---|---:|---|
| Standard BC | 4 | 6 | 10 | 17 | 2 | NA | 7 | NA |
| Fast-LeWM curriculum 12k CEM | 4 | 5 | 6 | 16 | 1 | NA | 10 | [3,18] |
| Fast-LeWM curriculum 12k + BC | 5 | 5 | 12 | 13 | 0 | NA | 1 | NA |
| Fast-LeWM curriculum 21k + BC | 5 | 5 | 9 | 17 | 0 | NA | 8 | NA |
| LeWAM direct | 9 | 19 | 12 | 24 | 10 | [2,18] | 12 | [4,21] |
| LeWAM best-of-K | 11 | 17 | 14 | 20 | 6 | [-3,15] | 6 | NA |
| LeWAM gradient | 5 | 17 | 9 | 19 | 12 | [5,20] | 10 | [3,17] |

No-contact rates across blind methods dropped from approximately 40–54% to 4–12%; contact fractions rose into approximately 19–33%. Exact per-controller figures not available here. Do not infer a statistically significant interaction between method and intervention from separate within-method CIs.

### Hard OOD ablation: double execution budget

| Controller | Official 50 actions | Official 100 actions | Object-only 50 actions | Object-only 100 actions |
|---|---:|---:|---:|---:|
| Standard BC | 4 | 6 | 10 | 14 |
| Fast-LeWM curriculum 12k CEM | 4 | 6 | 6 | 11 |
| Fast-LeWM curriculum 12k + BC | 5 | 7 | 12 | 14 |
| Fast-LeWM curriculum 21k + BC | 5 | 5 | 9 | 10 |
| LeWAM direct | 9 | 9 | 12 | 14 |
| LeWAM best-of-K | 11 | 12 | 14 | 16 |
| LeWAM gradient | 5 | 7 | 9 | 10 |

No reported official improvement had a CI strictly above zero. This is an execution-budget ablation, distinct from the earlier Fast-LeWM long-horizon goal-distance sweep in Appendix A.

## 3. Generalization across banks A, B, C

| Controller | A original official | A object-only | B generated official | B object-only | C hard OOD official | C object-only |
|---|---:|---:|---:|---:|---:|---:|
| Standard BC 12k | 28 | 59 | 40 | 62 | 4 | 10 |
| LeWAM direct | 46 | 65 | 38 | 59 | 9 | 12 |
| LeWAM best-of-K | 36 | 57 | 52 | 66 | 11 | 14 |
| LeWAM gradient | 34 | 53 | 57 | 71 | 5 | 9 |

| Distribution | Best-of-K minus direct (pp) | Gradient minus direct (pp) |
|---|---:|---:|
| A original | -10 | -12 |
| B generated | 14 | 19 |
| C random OOD | 2 | -4 |

A original: 100/100 exact trajectory overlap with upstream LeWAM archive; Fast-LeWM identical source data, estimated ~90% train-split overlap, not audited exact checkpoint membership. Original bank paired gradient-direct -12 [-23,-1]; best-of-K-direct -10 [-21,1]; direct-BC +18 [5,30]. B generated: perturb archived route start and action noise, then use feasible 24-action windows. All 100 reference windows reach their recorded goal. Exact-state/trajectory audit clear; source route families not independent. C random: entirely different start-goal construction. Do not interpret cross-bank differences as causal effect of overlap alone.

| Bank feature (median unless indicated) | A original | B generated | C random OOD |
|---|---:|---:|---:|
| Initial block position error (px) | 21.674 | 29.848 | 35.66 |
| Initial angle error (rad) | 0.200 | 0.207 | 0.311 |
| Initial pusher-block distance (px) | 93.781 | 96.718 | 59.98 |
| Initial pusher-goal distance (px) | 119.842 | 122.505 | 72.46 |
| Initially object-unsolved (%) | 64 | 64 | 100 |

Visual teacher best-of-K qualification: 96% on a separate qualification bank; B 95% official / 97% object-only; C 28% / 34%. Do not use 96% as if evaluated on A.

## 4. Fast-LeWM transfer ablations — A original locked 100-episode bank

### Frozen encoder + deterministic BC head

All heads trained 12k updates on the same 500 demonstrations. Standard end-to-end BC is not a frozen encoder. These are Fast-LeWM results, not LeWAM results.

| Representation | Official (%) | Object-only (%) | Initially unsolved official (%) | Difference vs standard BC (pp) | 95% CI |
|---|---:|---:|---:|---:|---|
| Random frozen encoder | 12 | NA | NA | -16 | NA |
| Scratch blind JEPA frozen encoder | 9 | NA | NA | -19 | NA |
| Abrupt 12k + BC | 28 | 62 | 20 | 0 | NA |
| Abrupt 21k + BC | 37 | 69 | 34 | 9 | NA |
| Curriculum 12k + BC | 41 | 69 | 38 | 13 | [2,24] |
| Curriculum 21k + BC | 43 | 71 | 41 | 15 | [4,27] |
| Standard BC | 28 | 59 | 19 | 0 | NA |

Curriculum minus abrupt: +13 pp at 12k, +6 pp at 21k (direct CIs not supplied). Curriculum 21k minus 12k +2 pp, no reliable improvement reported. This supports useful transferred representations but does not prove that curriculum itself improves LeWAM or independent generalization. Extra encoder-training updates and upstream overlap are confounds.

### Frozen encoder policy versus original CEM planner

| Encoder checkpoint | CEM official | Frozen + BC official | CEM object-only | Frozen + BC object-only | CEM initially unsolved official | Frozen + BC initially unsolved official |
|---|---:|---:|---:|---:|---:|---:|
| Curriculum 12k | 20 | 41 | 53 | 69 | 12 | 38 |
| Curriculum 21k | 24 | 43 | 59 | 71 | 20 | 41 |

Changing the controller adds action supervision, not just a planner substitution. Do not attribute all improvement to latent-predictor failure.

### Original Fast-LeWM blind planning controls (locked A)

| Controller | Official (%) |
|---|---:|
| Visual Fast-LeWM | 91 |
| Multimodal teacher | 89 |
| Standard BC E10 | 28 |
| Standard BC E25 | 27 |
| Curriculum 12k | 20 |
| Abrupt 12k | 20 |
| Fixed masking 12k | 16 |
| Curriculum 21k | 24 |
| Abrupt 21k | 19 |
| Scratch blind JEPA self-goal | 2 |
| Scratch blind JEPA visual-goal adapter | 1 |

Paired curriculum12−abrupt12 = 0 pp [-10,10]; curriculum21−curriculum12 = +4 [-5,13]; abrupt21−abrupt12 = -1 [-11,9]; curriculum21−abrupt21 = +5 [-6,16]. Scratch effective rank collapsed to 1. Self-goal scratch uses a different goal interface; do not treat as an exact control.

### Earlier validation / pilot distinctions (not A)

| Variant | Pilot validation (n=50) | Pilot test (n=100) | MSE-selected checkpoint |
|---|---:|---:|---:|
| Curriculum | 40 | 21 | 10500 |
| Abrupt | 14 | 30 | 9250 |
| Fixed | 32 | 25 | 10250 |
| Scratch | 6 | 4 | 250 |

Pilot curriculum−abrupt test = -9 pp [-19,1]. Later paired shared validation, final 12k: visual 94%, teacher 92%, curriculum 40%, abrupt 30%; curriculum−abrupt +10 [-6,26]. Do not mix pilot seeds/checkpoint selection with later locked A.

### Fast-LeWM continuation: offline prediction versus control

| Variant | Validation prediction MSE 12k | MSE 21k | Rank 12k | Rank 21k | Val success 12k | 15k | 18k | 21k | Locked A success 12k | 21k |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Curriculum | 0.4155 | 0.3731 | 13.00 | 23.89 | 40 | 30 | 30 | 26 | 20 | 24 |
| Abrupt | 0.4013 | 0.3667 | 11.07 | 20.31 | 30 | 20 | 10 | 24 | 20 | 19 |

Improved prediction and representation rank did not reliably improve closed-loop control.

### Fast-LeWM replanning and contact/history ablations (50 validation episodes; MSE-selected checkpoints)

| Execution interval E | Curriculum official (%) | Abrupt official (%) |
|---:|---:|---:|
| 25 | 38 | 22 |
| 10 | 10 | 8 |
| 5 | 12 | 10 |
| 1 | 14 | 8 |

| Initialization | Curriculum official (%) | Abrupt official (%) |
|---|---:|---:|
| Standard padded history | 38 | 22 |
| Contact only, prior history stripped | 36 | 30 |
| Contact with authentic eight-step history | 52 | 44 |

Contact+history minus contact-only: curriculum +16 [2,30]; abrupt +14 [-2,30].

### Fast-LeWM teacher modality dependence (10 closed-loop validation episodes; 128 offline windows)

| Input condition | Official (%) | Top-8 candidate changed, contact (%) | Top-8 candidate changed, no contact (%) |
|---|---:|---:|---:|
| Full modalities | 90 | 0 | 0 |
| Tactile disabled | 90 | 0 | 0 |
| Proprio disabled | 90 | 0 | 0 |
| Both disabled | 90 | 0 | 0 |
| Tactile shuffled | 90 | 0 | 0 |
| Proprio shuffled | 100 | 0 | 0 |
| Past actions shuffled | 100 | 0 | 0 |
| Vision removed | 0 | 87.5 | 82.5 |

Median residual / visual latent norm = 0.0190 (mean 0.0195). Norm ratio is not an information-content percentage. Fast-LeWM teacher evidence only.

## 5. Analytical pusher-cost control — D (separate 100 episodes, 69 initially object-unsolved)

| Controller | Official (%) | Object-only (%) | Initially unsolved official (%) | Initially unsolved object-only (%) | Final block error | Final pusher error | Inference seconds/episode |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original BC hybrid E25 | 56 | 64 | 45 | 48 | 33.58 | 0.82 | 0.030 |
| Explicit goal BC hybrid E25 | 55 | 61 | 41 | 43 | 32.25 | 2.34 | 0.030 |
| Curriculum Fast-LeWM 12k hybrid | 50 | 64 | 42 | 49 | 40.13 | 7.82 | 0.312 |
| Curriculum Fast-LeWM 21k hybrid | 45 | 60 | 35 | 42 | 51.06 | 55.45 | 0.469 |
| Pusher-only planner | 43 | 58 | 35 | 39 | 42.79 | 0.55 | 0.027 |
| Direct goal pusher | 43 | 56 | 35 | 39 | 36.65 | 0.00 | 0.009 |
| Abrupt Fast-LeWM 12k hybrid | 42 | 58 | 32 | 39 | 42.18 | 4.39 | 0.311 |
| Explicit BC E10 | 42 | 61 | 32 | 43 | 38.92 | 36.00 | 0.011 |
| Explicit BC E25 | 41 | 59 | 32 | 41 | 43.34 | 47.00 | 0.004 |
| Straight-line pusher | 39 | 57 | 30 | 38 | 40.67 | 0.00 | 0.009 |
| Original BC E10 | 37 | 64 | 30 | 48 | 41.99 | 41.66 | 0.011 |
| Original BC E25 | 36 | 62 | 32 | 45 | 44.38 | 53.20 | 0.004 |
| Curriculum Fast-LeWM 12k original CEM | 26 | 55 | 25 | 36 | 43.89 | 79.81 | 0.302 |
| Stationary/no action | 0 | 31 | 0 | 0 | 39.85 | 138.26 | 0.009 |

Paired official differences: curriculum12 hybrid minus original BC hybrid = -6 [-16,4]; curriculum12 hybrid minus explicit BC hybrid = -5 [-15,5]; curriculum12 hybrid minus pusher-only = +7 [-3,17]; original BC hybrid minus original BC E10 = +19 [10,28] (Holm p=0.000859). This is important negative-control evidence: pusher targeting alone produces substantial gains. It does not establish superior learned object manipulation.

## 6. LeWAM curriculum learning and compute

| Student step interval | Spatial masking (%) | Full vision dropout (%) |
|---|---:|---:|
| 0–1799 | 0 | 0 |
| 1800–3599 | 25 | 10 |
| 3600–5399 | 50 | 25 |
| 5400–7199 | 75 | 50 |
| 7200–8999 | 90 | 75 |
| 9000–12000 | 100 (bypassed) | 100 |

| Blind validation metric | Step 1 | Step 11900 |
|---|---:|---:|
| Dynamics prediction loss | 0.9908 | 0.3185 |
| Flow matching loss | 1.8083 | 0.5030 |
| Teacher alignment loss | 0.9923 | 0.5861 |
| Effective rank | 8.11 | 24.96 |
| Latent variance | 0.001 | 0.7769 |

Only endpoints retained here; retrieve actual training logs for full curves. Dynamics/flow losses plateaued around 10k. Do not fabricate intermediate values.

| Training stage | Reported GPU-hours |
|---|---:|
| Fast-LeWM multimodal teacher adaptation | 4.80 |
| Fast-LeWM curriculum 12k | 6.927 |
| Fast-LeWM abrupt 12k | 3.931 |
| Fast-LeWM fixed 12k | 6.81 |
| Fast-LeWM curriculum 21k | 11.852 |
| Fast-LeWM abrupt 21k | 8.89 |
| Standard BC 12k | 0.115 |
| Standard BC additional 12k→17k | 0.050 |
| LeWAM sensory integration 2k | 0.020 |
| LeWAM teacher joint adaptation 3k | 0.040 |
| LeWAM curriculum student 12k | 0.502 |

Compute is reported, not normalized across hardware or active/allocated definitions; DAgger collection costs and cache construction must be accounted for separately. Upstream visual pretraining excluded. Standard BC 17k continuation preserved optimizer/scheduler, but exact original two-rank sampler progress was unavailable.

## 7. Figure priorities and limitations

1. Main B comparison: official/object-only and initially unsolved success, paired intervals. Strongest currently evaluated deterministic baseline is BC 17k.
2. Same-checkpoint LeWAM planning ablation: 38→52→57 official; 59→66→71 object-only. Include error and inference cost panels.
3. Hard OOD C generalization: all controllers, visual teacher references, contact and longer-budget ablations; report low absolute success.
4. Curriculum representation ablations (Fast-LeWM A): frozen encoder BC vs standard BC, curriculum vs abrupt, scratch/random; original planner negative controls.
5. Earlier stress-suite E (Appendix A): novel goals, harder horizons, disturbances, altered physics, goal switching. BC generally outperforms original blind Fast-LeWM CEM here.
6. Pusher-only and hybrid BC diagnostic D to demonstrate why official and object-only must be reported separately.

**Not yet established:** statistically reliable advantage over BC 17k, superiority to deterministic DAgger, causal effect of progressive masking in LeWAM, multi-seed reproducibility or total data efficiency. No completed results were shared for the requested 26k downstream continuations, deterministic DAgger, or LeWAM curriculum+DAgger 12k. Do not plot them as completed. No new experiment results were generated for this file.

## Appendix A. Earlier Fast-LeWM zero-shot generalization stress tests (E)

The following is the supplied detailed generalization report, retained to preserve all per-condition metrics and original controller labels. This is **not** the later hard random OOD bank C. It contains no later LeWAM results. The longer-horizon experiment varies goal horizon, not just execution budget.

# Push-T zero-shot generalization

All checkpoints are frozen. The primary comparison uses 12,000 updates for the blind students and BC. Extended 21,000-update results are supplementary. The reported bootstrap intervals quantify variation across source episodes from one training seed.

## Provenance

See the locked protocol and per-controller resolved configurations for checkpoint hashes, simulator versions and bank membership. Goal inputs use archived RGB and matching goal pusher proprioception. Blind controllers receive live tactile-proprioceptive history and past commands. The frozen teacher goal cache is shared across JEPA and BC. Goal rarity is defined relative to the 500 additional multimodal trajectories.

The original Pymunk shapes have zero effective contact friction. The friction sweep uses an explicit effective coefficient of 0.5 as its paired reference and tests 0.4 and 0.6. Original zero-friction physics remains a separate benchmark. Mass and inertia are varied independently. The kinematic pusher interventions relocate the pusher. Block interventions apply linear or angular impulse followed by one physics substep. The control buffer is cleared at action 25 in both disturbed and nominal trials.

## Standard reference performance

- fast-lewm achieved 91% on the previous locked benchmark.
- teacher achieved 89% on the previous locked benchmark.
- bc-selected achieved 28% on the previous locked benchmark.
- bc-12k-matched achieved 27% on the previous locked benchmark.
- curriculum achieved 20% on the previous locked benchmark.
- abrupt achieved 20% on the previous locked benchmark.
- fixed achieved 16% on the previous locked benchmark.

## Novel goal configurations

| Condition | Controller | Episodes | Success | Object-only success | Block error | Pusher error | Angle (rad) | Inference s/episode |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| nominal | bc-12k-10 | 100 | 41% | 62% | 38.38 | 32.35 | 0.280 | 0.012 |
| nominal | curriculum-21k | 100 | 26% | 59% | 37.63 | 84.45 | 0.340 | 0.361 |
| nominal | fast-lewm | 100 | 91% | 94% | 8.59 | 26.23 | 0.084 | 0.356 |
| nominal | bc-12k-25 | 100 | 32% | 60% | 43.55 | 48.11 | 0.314 | 0.005 |
| nominal | curriculum-12k | 100 | 23% | 60% | 36.61 | 81.35 | 0.374 | 0.362 |
| nominal | abrupt-12k | 100 | 18% | 57% | 39.82 | 89.14 | 0.324 | 0.362 |
| nominal | abrupt-21k | 100 | 13% | 51% | 39.02 | 83.92 | 0.332 | 0.364 |
| nominal | teacher | 100 | 92% | 95% | 8.47 | 25.89 | 0.109 | 0.357 |
| position | bc-12k-10 | 100 | 39% | 61% | 43.34 | 39.73 | 0.372 | 0.012 |
| position | curriculum-21k | 100 | 17% | 52% | 39.60 | 66.87 | 0.407 | 0.359 |
| position | fast-lewm | 100 | 83% | 89% | 10.50 | 17.69 | 0.115 | 0.356 |
| position | bc-12k-25 | 100 | 34% | 60% | 47.75 | 59.35 | 0.394 | 0.005 |
| position | curriculum-12k | 100 | 22% | 54% | 38.06 | 59.41 | 0.357 | 0.366 |
| position | abrupt-12k | 100 | 15% | 51% | 37.77 | 58.62 | 0.375 | 0.363 |
| position | abrupt-21k | 100 | 19% | 48% | 41.85 | 60.29 | 0.384 | 0.364 |
| position | teacher | 100 | 87% | 94% | 9.88 | 16.58 | 0.090 | 0.356 |
| orientation | bc-12k-10 | 100 | 39% | 61% | 37.43 | 32.14 | 0.338 | 0.012 |
| orientation | curriculum-21k | 100 | 20% | 59% | 42.79 | 48.23 | 0.396 | 0.360 |
| orientation | fast-lewm | 100 | 90% | 96% | 6.67 | 18.00 | 0.061 | 0.355 |
| orientation | bc-12k-25 | 100 | 31% | 57% | 41.78 | 48.41 | 0.335 | 0.005 |
| orientation | curriculum-12k | 100 | 29% | 60% | 39.79 | 47.09 | 0.309 | 0.361 |
| orientation | abrupt-12k | 100 | 26% | 58% | 40.31 | 49.24 | 0.339 | 0.361 |
| orientation | abrupt-21k | 100 | 23% | 58% | 38.09 | 67.36 | 0.339 | 0.363 |
| orientation | teacher | 100 | 85% | 95% | 8.04 | 17.33 | 0.066 | 0.356 |
| compositional | bc-12k-10 | 100 | 31% | 56% | 42.74 | 34.27 | 0.347 | 0.012 |
| compositional | curriculum-21k | 100 | 24% | 55% | 38.38 | 58.23 | 0.447 | 0.359 |
| compositional | fast-lewm | 100 | 89% | 98% | 10.10 | 19.42 | 0.069 | 0.357 |
| compositional | bc-12k-25 | 100 | 19% | 54% | 45.60 | 48.16 | 0.367 | 0.005 |
| compositional | curriculum-12k | 100 | 17% | 50% | 47.99 | 45.14 | 0.440 | 0.361 |
| compositional | abrupt-12k | 100 | 19% | 52% | 41.59 | 60.78 | 0.350 | 0.361 |
| compositional | abrupt-21k | 100 | 18% | 53% | 38.13 | 62.28 | 0.356 | 0.364 |
| compositional | teacher | 100 | 87% | 96% | 10.81 | 30.39 | 0.088 | 0.356 |

## Longer-horizon manipulation

| Condition | Controller | Episodes | Success | Object-only success | Block error | Pusher error | Angle (rad) | Inference s/episode |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 25 | bc-12k-10 | 100 | 35% | 56% | 50.61 | 41.25 | 0.471 | 0.012 |
| 25 | curriculum-21k | 100 | 22% | 51% | 38.75 | 61.54 | 0.469 | 0.361 |
| 25 | fast-lewm | 100 | 86% | 94% | 9.48 | 25.67 | 0.084 | 0.355 |
| 25 | bc-12k-25 | 100 | 23% | 55% | 54.61 | 53.52 | 0.472 | 0.005 |
| 25 | curriculum-12k | 100 | 16% | 46% | 39.58 | 82.32 | 0.503 | 0.360 |
| 25 | abrupt-12k | 100 | 17% | 52% | 46.14 | 95.35 | 0.545 | 0.361 |
| 25 | abrupt-21k | 100 | 21% | 51% | 44.46 | 74.91 | 0.487 | 0.364 |
| 25 | teacher | 100 | 89% | 95% | 7.74 | 30.37 | 0.073 | 0.354 |
| 50 | bc-12k-10 | 100 | 1% | 9% | 97.55 | 33.13 | 1.174 | 0.024 |
| 50 | curriculum-21k | 100 | 3% | 12% | 94.28 | 92.89 | 1.142 | 0.717 |
| 50 | fast-lewm | 100 | 29% | 37% | 69.82 | 183.06 | 0.923 | 0.710 |
| 50 | bc-12k-25 | 100 | 2% | 8% | 101.43 | 46.35 | 1.160 | 0.010 |
| 50 | curriculum-12k | 100 | 5% | 11% | 92.68 | 97.27 | 1.165 | 0.720 |
| 50 | abrupt-12k | 100 | 6% | 9% | 86.89 | 107.53 | 1.110 | 0.723 |
| 50 | abrupt-21k | 100 | 4% | 11% | 93.27 | 125.20 | 1.163 | 0.729 |
| 50 | teacher | 100 | 23% | 34% | 66.51 | 271.22 | 0.968 | 0.718 |
| 75 | bc-12k-10 | 100 | 1% | 6% | 109.27 | 37.60 | 1.275 | 0.035 |
| 75 | curriculum-21k | 100 | 2% | 7% | 112.09 | 125.14 | 1.319 | 1.082 |
| 75 | fast-lewm | 100 | 18% | 22% | 87.52 | 459.32 | 1.077 | 1.061 |
| 75 | bc-12k-25 | 100 | 3% | 6% | 111.00 | 45.58 | 1.221 | 0.014 |
| 75 | curriculum-12k | 100 | 1% | 6% | 115.62 | 101.22 | 1.314 | 1.078 |
| 75 | abrupt-12k | 100 | 1% | 4% | 107.53 | 101.05 | 1.279 | 1.079 |
| 75 | abrupt-21k | 100 | 3% | 7% | 112.75 | 93.86 | 1.180 | 1.091 |
| 75 | teacher | 100 | 19% | 23% | 92.25 | 679.30 | 1.079 | 1.066 |
| 100 | bc-12k-10 | 100 | 0% | 5% | 119.04 | 40.03 | 1.352 | 0.047 |
| 100 | curriculum-21k | 100 | 2% | 5% | 120.41 | 142.09 | 1.385 | 1.437 |
| 100 | fast-lewm | 100 | 12% | 17% | 124.08 | 679.11 | 1.227 | 1.423 |
| 100 | bc-12k-25 | 100 | 2% | 4% | 119.05 | 47.00 | 1.342 | 0.019 |
| 100 | curriculum-12k | 100 | 4% | 6% | 124.63 | 133.71 | 1.318 | 1.442 |
| 100 | abrupt-12k | 100 | 1% | 5% | 119.73 | 139.96 | 1.326 | 1.433 |
| 100 | abrupt-21k | 100 | 3% | 4% | 125.45 | 224.17 | 1.326 | 1.456 |
| 100 | teacher | 100 | 7% | 12% | 119.47 | 1371.60 | 1.147 | 1.418 |

## Unexpected disturbances

| Condition | Controller | Episodes | Success | Object-only success | Block error | Pusher error | Angle (rad) | Inference s/episode |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| nominal | bc-12k-10 | 100 | 31% | 51% | 39.07 | 33.98 | 0.280 | 0.014 |
| nominal | curriculum-21k | 100 | 24% | 49% | 37.63 | 84.45 | 0.340 | 0.361 |
| nominal | fast-lewm | 100 | 91% | 94% | 8.59 | 26.23 | 0.084 | 0.356 |
| nominal | bc-12k-25 | 100 | 24% | 44% | 43.55 | 48.11 | 0.314 | 0.005 |
| nominal | curriculum-12k | 100 | 23% | 44% | 36.61 | 81.35 | 0.374 | 0.361 |
| nominal | abrupt-12k | 100 | 14% | 42% | 39.82 | 89.14 | 0.324 | 0.360 |
| nominal | abrupt-21k | 100 | 10% | 38% | 39.02 | 83.92 | 0.332 | 0.366 |
| nominal | teacher | 100 | 92% | 95% | 8.47 | 25.89 | 0.109 | 0.356 |
| translation-20 | bc-12k-10 | 100 | 20% | 33% | 40.73 | 32.37 | 0.272 | 0.014 |
| translation-20 | curriculum-21k | 100 | 13% | 25% | 43.55 | 83.88 | 0.347 | 0.361 |
| translation-20 | fast-lewm | 100 | 65% | 74% | 16.62 | 40.63 | 0.107 | 0.354 |
| translation-20 | bc-12k-25 | 100 | 13% | 30% | 45.34 | 48.06 | 0.285 | 0.005 |
| translation-20 | curriculum-12k | 100 | 14% | 30% | 42.62 | 80.41 | 0.376 | 0.363 |
| translation-20 | abrupt-12k | 100 | 6% | 20% | 45.88 | 90.08 | 0.321 | 0.363 |
| translation-20 | abrupt-21k | 100 | 7% | 20% | 44.32 | 89.39 | 0.343 | 0.366 |
| translation-20 | teacher | 100 | 57% | 69% | 17.45 | 39.10 | 0.128 | 0.353 |
| translation-10 | bc-12k-10 | 100 | 26% | 46% | 38.76 | 32.34 | 0.277 | 0.014 |
| translation-10 | curriculum-21k | 100 | 14% | 39% | 39.74 | 83.44 | 0.343 | 0.361 |
| translation-10 | fast-lewm | 100 | 91% | 95% | 12.09 | 30.32 | 0.083 | 0.355 |
| translation-10 | bc-12k-25 | 100 | 19% | 36% | 43.40 | 48.05 | 0.287 | 0.005 |
| translation-10 | curriculum-12k | 100 | 19% | 41% | 38.21 | 80.30 | 0.370 | 0.360 |
| translation-10 | abrupt-12k | 100 | 11% | 37% | 41.51 | 88.51 | 0.321 | 0.360 |
| translation-10 | abrupt-21k | 100 | 11% | 33% | 40.64 | 88.59 | 0.340 | 0.372 |
| translation-10 | teacher | 100 | 90% | 95% | 12.29 | 30.24 | 0.115 | 0.354 |
| translation-40 | bc-12k-10 | 100 | 13% | 18% | 48.63 | 31.90 | 0.278 | 0.014 |
| translation-40 | curriculum-21k | 100 | 6% | 11% | 53.99 | 83.85 | 0.350 | 0.360 |
| translation-40 | fast-lewm | 100 | 36% | 43% | 34.07 | 66.50 | 0.182 | 0.356 |
| translation-40 | bc-12k-25 | 100 | 7% | 13% | 52.30 | 48.08 | 0.291 | 0.005 |
| translation-40 | curriculum-12k | 100 | 7% | 13% | 50.61 | 80.61 | 0.360 | 0.360 |
| translation-40 | abrupt-12k | 100 | 6% | 10% | 54.44 | 88.56 | 0.340 | 0.360 |
| translation-40 | abrupt-21k | 100 | 5% | 10% | 54.56 | 89.71 | 0.325 | 0.366 |
| translation-40 | teacher | 100 | 36% | 44% | 38.05 | 77.90 | 0.204 | 0.354 |
| rotation-20 | bc-12k-10 | 100 | 23% | 34% | 38.99 | 32.67 | 0.399 | 0.014 |
| rotation-20 | curriculum-21k | 100 | 11% | 25% | 41.58 | 83.74 | 0.472 | 0.360 |
| rotation-20 | fast-lewm | 100 | 60% | 69% | 17.26 | 30.15 | 0.237 | 0.355 |
| rotation-20 | bc-12k-25 | 100 | 16% | 33% | 43.16 | 48.33 | 0.400 | 0.005 |
| rotation-20 | curriculum-12k | 100 | 15% | 32% | 38.42 | 80.13 | 0.458 | 0.357 |
| rotation-20 | abrupt-12k | 100 | 11% | 22% | 40.88 | 88.04 | 0.458 | 0.361 |
| rotation-20 | abrupt-21k | 100 | 9% | 24% | 40.19 | 89.43 | 0.477 | 0.368 |
| rotation-20 | teacher | 100 | 57% | 65% | 17.89 | 29.57 | 0.271 | 0.357 |
| rotation-10 | bc-12k-10 | 100 | 33% | 49% | 38.39 | 32.93 | 0.332 | 0.014 |
| rotation-10 | curriculum-21k | 100 | 12% | 39% | 38.13 | 83.36 | 0.388 | 0.361 |
| rotation-10 | fast-lewm | 100 | 88% | 92% | 11.90 | 27.18 | 0.147 | 0.354 |
| rotation-10 | bc-12k-25 | 100 | 23% | 40% | 42.78 | 48.36 | 0.334 | 0.005 |
| rotation-10 | curriculum-12k | 100 | 19% | 42% | 37.18 | 80.21 | 0.394 | 0.360 |
| rotation-10 | abrupt-12k | 100 | 15% | 37% | 39.63 | 87.90 | 0.361 | 0.360 |
| rotation-10 | abrupt-21k | 100 | 13% | 40% | 38.88 | 89.21 | 0.390 | 0.365 |
| rotation-10 | teacher | 100 | 89% | 93% | 11.55 | 28.01 | 0.178 | 0.354 |
| rotation-40 | bc-12k-10 | 100 | 14% | 24% | 44.34 | 32.76 | 0.563 | 0.014 |
| rotation-40 | curriculum-21k | 100 | 7% | 13% | 48.40 | 83.33 | 0.663 | 0.362 |
| rotation-40 | fast-lewm | 100 | 35% | 40% | 32.44 | 47.66 | 0.382 | 0.353 |
| rotation-40 | bc-12k-25 | 100 | 10% | 17% | 47.95 | 48.06 | 0.569 | 0.005 |
| rotation-40 | curriculum-12k | 100 | 12% | 15% | 43.03 | 80.23 | 0.644 | 0.359 |
| rotation-40 | abrupt-12k | 100 | 6% | 10% | 46.64 | 88.55 | 0.682 | 0.360 |
| rotation-40 | abrupt-21k | 100 | 8% | 14% | 45.84 | 89.52 | 0.667 | 0.370 |
| rotation-40 | teacher | 100 | 35% | 37% | 30.78 | 47.16 | 0.449 | 0.354 |
| pusher-20 | bc-12k-10 | 100 | 26% | 50% | 37.29 | 31.55 | 0.276 | 0.017 |
| pusher-20 | curriculum-21k | 100 | 18% | 46% | 35.96 | 79.36 | 0.338 | 0.362 |
| pusher-20 | fast-lewm | 100 | 91% | 94% | 8.58 | 28.04 | 0.069 | 0.357 |
| pusher-20 | bc-12k-25 | 100 | 23% | 41% | 41.34 | 46.02 | 0.278 | 0.005 |
| pusher-20 | curriculum-12k | 100 | 18% | 42% | 37.62 | 78.53 | 0.361 | 0.362 |
| pusher-20 | abrupt-12k | 100 | 16% | 45% | 38.90 | 92.13 | 0.316 | 0.361 |
| pusher-20 | abrupt-21k | 100 | 10% | 39% | 37.70 | 96.82 | 0.343 | 0.366 |
| pusher-20 | teacher | 100 | 92% | 96% | 8.37 | 25.87 | 0.104 | 0.355 |
| pusher-10 | bc-12k-10 | 100 | 30% | 51% | 36.90 | 32.35 | 0.280 | 0.014 |
| pusher-10 | curriculum-21k | 100 | 23% | 46% | 36.17 | 79.13 | 0.324 | 0.361 |
| pusher-10 | fast-lewm | 100 | 90% | 94% | 8.72 | 26.38 | 0.083 | 0.355 |
| pusher-10 | bc-12k-25 | 100 | 26% | 41% | 41.41 | 45.92 | 0.282 | 0.005 |
| pusher-10 | curriculum-12k | 100 | 21% | 44% | 37.19 | 80.11 | 0.364 | 0.360 |
| pusher-10 | abrupt-12k | 100 | 15% | 43% | 39.12 | 87.72 | 0.324 | 0.361 |
| pusher-10 | abrupt-21k | 100 | 9% | 39% | 37.81 | 97.13 | 0.312 | 0.368 |
| pusher-10 | teacher | 100 | 90% | 96% | 8.20 | 26.11 | 0.102 | 0.355 |
| pusher-40 | bc-12k-10 | 100 | 26% | 49% | 37.81 | 31.64 | 0.268 | 0.014 |
| pusher-40 | curriculum-21k | 100 | 17% | 48% | 38.03 | 84.55 | 0.325 | 0.363 |
| pusher-40 | fast-lewm | 100 | 89% | 95% | 8.66 | 28.49 | 0.063 | 0.357 |
| pusher-40 | bc-12k-25 | 100 | 18% | 40% | 41.07 | 47.55 | 0.275 | 0.005 |
| pusher-40 | curriculum-12k | 100 | 17% | 42% | 36.42 | 79.63 | 0.377 | 0.361 |
| pusher-40 | abrupt-12k | 100 | 16% | 44% | 39.47 | 94.76 | 0.336 | 0.361 |
| pusher-40 | abrupt-21k | 100 | 6% | 37% | 38.26 | 96.76 | 0.341 | 0.367 |
| pusher-40 | teacher | 100 | 91% | 96% | 8.53 | 32.85 | 0.077 | 0.356 |
| contact-20 | bc-12k-10 | 100 | 29% | 51% | 35.66 | 31.26 | 0.272 | 0.014 |
| contact-20 | curriculum-21k | 100 | 18% | 48% | 34.63 | 86.98 | 0.309 | 0.361 |
| contact-20 | fast-lewm | 100 | 90% | 94% | 8.89 | 26.24 | 0.079 | 0.356 |
| contact-20 | bc-12k-25 | 100 | 24% | 42% | 38.77 | 47.19 | 0.277 | 0.005 |
| contact-20 | curriculum-12k | 100 | 20% | 43% | 34.36 | 84.29 | 0.344 | 0.360 |
| contact-20 | abrupt-12k | 100 | 16% | 44% | 37.10 | 90.70 | 0.321 | 0.361 |
| contact-20 | abrupt-21k | 100 | 8% | 36% | 35.70 | 97.70 | 0.310 | 0.368 |
| contact-20 | teacher | 100 | 90% | 96% | 8.66 | 26.13 | 0.103 | 0.355 |
| contact-10 | bc-12k-10 | 100 | 31% | 51% | 35.98 | 31.88 | 0.275 | 0.014 |
| contact-10 | curriculum-21k | 100 | 22% | 49% | 35.02 | 85.44 | 0.321 | 0.363 |
| contact-10 | fast-lewm | 100 | 90% | 95% | 8.54 | 26.87 | 0.072 | 0.354 |
| contact-10 | bc-12k-25 | 100 | 29% | 42% | 40.26 | 46.64 | 0.289 | 0.005 |
| contact-10 | curriculum-12k | 100 | 19% | 43% | 34.28 | 80.25 | 0.350 | 0.360 |
| contact-10 | abrupt-12k | 100 | 17% | 43% | 37.92 | 91.33 | 0.325 | 0.361 |
| contact-10 | abrupt-21k | 100 | 8% | 36% | 36.75 | 92.69 | 0.289 | 0.369 |
| contact-10 | teacher | 100 | 90% | 96% | 9.25 | 25.81 | 0.093 | 0.355 |
| contact-40 | bc-12k-10 | 100 | 26% | 51% | 35.37 | 30.73 | 0.262 | 0.015 |
| contact-40 | curriculum-21k | 100 | 9% | 48% | 34.10 | 94.84 | 0.302 | 0.363 |
| contact-40 | fast-lewm | 100 | 90% | 94% | 8.09 | 24.74 | 0.084 | 0.356 |
| contact-40 | bc-12k-25 | 100 | 19% | 40% | 36.26 | 49.47 | 0.270 | 0.005 |
| contact-40 | curriculum-12k | 100 | 8% | 42% | 32.77 | 94.53 | 0.341 | 0.360 |
| contact-40 | abrupt-12k | 100 | 9% | 42% | 37.02 | 97.63 | 0.306 | 0.360 |
| contact-40 | abrupt-21k | 100 | 3% | 34% | 35.64 | 101.75 | 0.316 | 0.366 |
| contact-40 | teacher | 100 | 88% | 96% | 8.82 | 26.25 | 0.109 | 0.355 |

## Changed physical dynamics

| Condition | Controller | Episodes | Success | Object-only success | Block error | Pusher error | Angle (rad) | Inference s/episode |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| nominal | bc-12k-10 | 100 | 41% | 62% | 38.38 | 32.35 | 0.280 | 0.012 |
| nominal | curriculum-21k | 100 | 26% | 59% | 37.63 | 84.45 | 0.340 | 0.364 |
| nominal | fast-lewm | 100 | 91% | 94% | 8.59 | 26.23 | 0.084 | 0.355 |
| nominal | bc-12k-25 | 100 | 32% | 60% | 43.55 | 48.11 | 0.314 | 0.005 |
| nominal | curriculum-12k | 100 | 23% | 60% | 36.61 | 81.35 | 0.374 | 0.359 |
| nominal | abrupt-12k | 100 | 18% | 57% | 39.82 | 89.14 | 0.324 | 0.360 |
| nominal | abrupt-21k | 100 | 13% | 51% | 39.02 | 83.92 | 0.332 | 0.364 |
| nominal | teacher | 100 | 92% | 95% | 8.47 | 25.89 | 0.109 | 0.353 |
| friction-reference | bc-12k-10 | 100 | 34% | 55% | 37.16 | 35.36 | 0.329 | 0.012 |
| friction-reference | curriculum-21k | 100 | 19% | 60% | 40.86 | 90.59 | 0.361 | 0.364 |
| friction-reference | fast-lewm | 100 | 89% | 96% | 10.29 | 25.78 | 0.076 | 0.355 |
| friction-reference | bc-12k-25 | 100 | 26% | 55% | 43.84 | 46.22 | 0.334 | 0.005 |
| friction-reference | curriculum-12k | 100 | 19% | 60% | 39.12 | 80.47 | 0.352 | 0.360 |
| friction-reference | abrupt-12k | 100 | 16% | 60% | 41.83 | 88.82 | 0.321 | 0.361 |
| friction-reference | abrupt-21k | 100 | 13% | 52% | 37.30 | 88.99 | 0.300 | 0.364 |
| friction-reference | teacher | 100 | 89% | 97% | 10.25 | 27.32 | 0.092 | 0.355 |
| mass-0.8 | bc-12k-10 | 100 | 39% | 58% | 39.44 | 31.31 | 0.263 | 0.012 |
| mass-0.8 | curriculum-21k | 100 | 23% | 60% | 38.82 | 85.28 | 0.321 | 0.365 |
| mass-0.8 | fast-lewm | 100 | 91% | 95% | 10.09 | 25.95 | 0.085 | 0.356 |
| mass-0.8 | bc-12k-25 | 100 | 32% | 58% | 44.86 | 47.73 | 0.295 | 0.005 |
| mass-0.8 | curriculum-12k | 100 | 23% | 62% | 38.54 | 80.63 | 0.333 | 0.361 |
| mass-0.8 | abrupt-12k | 100 | 17% | 58% | 40.89 | 83.99 | 0.324 | 0.360 |
| mass-0.8 | abrupt-21k | 100 | 13% | 53% | 39.53 | 81.40 | 0.326 | 0.365 |
| mass-0.8 | teacher | 100 | 91% | 96% | 9.36 | 26.26 | 0.110 | 0.354 |
| mass-1.2 | bc-12k-10 | 100 | 39% | 58% | 38.53 | 30.12 | 0.308 | 0.012 |
| mass-1.2 | curriculum-21k | 100 | 23% | 59% | 35.69 | 86.01 | 0.370 | 0.363 |
| mass-1.2 | fast-lewm | 100 | 92% | 95% | 9.77 | 25.45 | 0.081 | 0.355 |
| mass-1.2 | bc-12k-25 | 100 | 32% | 57% | 43.29 | 47.95 | 0.335 | 0.005 |
| mass-1.2 | curriculum-12k | 100 | 23% | 60% | 37.01 | 79.11 | 0.399 | 0.359 |
| mass-1.2 | abrupt-12k | 100 | 15% | 58% | 42.60 | 86.83 | 0.358 | 0.360 |
| mass-1.2 | abrupt-21k | 100 | 12% | 53% | 40.52 | 88.66 | 0.371 | 0.365 |
| mass-1.2 | teacher | 100 | 91% | 95% | 9.53 | 25.48 | 0.105 | 0.354 |
| inertia-0.8 | bc-12k-10 | 100 | 38% | 58% | 37.80 | 30.98 | 0.294 | 0.012 |
| inertia-0.8 | curriculum-21k | 100 | 23% | 58% | 37.33 | 85.76 | 0.377 | 0.365 |
| inertia-0.8 | fast-lewm | 100 | 91% | 95% | 10.76 | 25.05 | 0.089 | 0.359 |
| inertia-0.8 | bc-12k-25 | 100 | 33% | 56% | 43.54 | 47.99 | 0.342 | 0.005 |
| inertia-0.8 | curriculum-12k | 100 | 22% | 60% | 36.75 | 78.46 | 0.390 | 0.359 |
| inertia-0.8 | abrupt-12k | 100 | 16% | 57% | 40.46 | 86.10 | 0.365 | 0.357 |
| inertia-0.8 | abrupt-21k | 100 | 11% | 53% | 39.62 | 86.48 | 0.370 | 0.365 |
| inertia-0.8 | teacher | 100 | 91% | 95% | 9.47 | 25.41 | 0.099 | 0.353 |
| inertia-1.2 | bc-12k-10 | 100 | 41% | 59% | 39.28 | 32.48 | 0.265 | 0.012 |
| inertia-1.2 | curriculum-21k | 100 | 25% | 60% | 37.68 | 85.77 | 0.346 | 0.363 |
| inertia-1.2 | fast-lewm | 100 | 91% | 94% | 9.05 | 26.43 | 0.082 | 0.355 |
| inertia-1.2 | bc-12k-25 | 100 | 32% | 58% | 43.76 | 48.10 | 0.300 | 0.005 |
| inertia-1.2 | curriculum-12k | 100 | 22% | 62% | 40.75 | 81.29 | 0.345 | 0.359 |
| inertia-1.2 | abrupt-12k | 100 | 19% | 58% | 40.58 | 88.95 | 0.306 | 0.358 |
| inertia-1.2 | abrupt-21k | 100 | 14% | 53% | 39.52 | 85.42 | 0.321 | 0.365 |
| inertia-1.2 | teacher | 100 | 92% | 95% | 9.31 | 26.29 | 0.106 | 0.353 |
| friction-0.8 | bc-12k-10 | 100 | 33% | 55% | 38.37 | 34.91 | 0.345 | 0.012 |
| friction-0.8 | curriculum-21k | 100 | 17% | 61% | 41.26 | 91.99 | 0.339 | 0.364 |
| friction-0.8 | fast-lewm | 100 | 89% | 95% | 10.43 | 26.02 | 0.075 | 0.354 |
| friction-0.8 | bc-12k-25 | 100 | 29% | 56% | 43.76 | 46.30 | 0.332 | 0.005 |
| friction-0.8 | curriculum-12k | 100 | 20% | 60% | 36.49 | 78.97 | 0.331 | 0.358 |
| friction-0.8 | abrupt-12k | 100 | 15% | 59% | 41.31 | 88.64 | 0.326 | 0.359 |
| friction-0.8 | abrupt-21k | 100 | 10% | 50% | 39.75 | 87.45 | 0.316 | 0.365 |
| friction-0.8 | teacher | 100 | 89% | 95% | 9.76 | 27.31 | 0.103 | 0.353 |
| friction-1.2 | bc-12k-10 | 100 | 33% | 57% | 37.97 | 33.49 | 0.317 | 0.012 |
| friction-1.2 | curriculum-21k | 100 | 18% | 60% | 43.43 | 91.51 | 0.363 | 0.364 |
| friction-1.2 | fast-lewm | 100 | 89% | 96% | 10.97 | 33.38 | 0.094 | 0.354 |
| friction-1.2 | bc-12k-25 | 100 | 26% | 51% | 44.49 | 46.43 | 0.345 | 0.005 |
| friction-1.2 | curriculum-12k | 100 | 17% | 60% | 39.89 | 81.30 | 0.327 | 0.359 |
| friction-1.2 | abrupt-12k | 100 | 15% | 58% | 40.89 | 87.71 | 0.308 | 0.360 |
| friction-1.2 | abrupt-21k | 100 | 12% | 49% | 38.20 | 89.86 | 0.296 | 0.365 |
| friction-1.2 | teacher | 100 | 88% | 97% | 10.75 | 27.74 | 0.101 | 0.355 |

## Sequential goal switching

| Condition | Controller | Episodes | Success | Object-only success | Block error | Pusher error | Angle (rad) | Inference s/episode |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| switch | bc-12k-10 | 100 | 16% | 25% | 66.08 | 34.49 | 0.560 | 0.019 |
| switch | curriculum-21k | 100 | 4% | 7% | 85.92 | 82.43 | 0.743 | 0.550 |
| switch | fast-lewm | 100 | 72% | 77% | 23.18 | 68.65 | 0.190 | 0.536 |
| switch | bc-12k-25 | 100 | 11% | 16% | 79.88 | 46.99 | 0.664 | 0.008 |
| switch | curriculum-12k | 100 | 8% | 11% | 94.01 | 96.61 | 0.820 | 0.539 |
| switch | abrupt-12k | 100 | 2% | 5% | 82.22 | 101.14 | 0.763 | 0.541 |
| switch | abrupt-21k | 100 | 5% | 8% | 87.18 | 100.09 | 0.869 | 0.549 |
| switch | teacher | 100 | 75% | 82% | 23.86 | 70.34 | 0.247 | 0.534 |
| b-from-start | bc-12k-10 | 100 | 4% | 8% | 85.62 | 34.09 | 0.913 | 0.019 |
| b-from-start | curriculum-21k | 100 | 3% | 4% | 92.56 | 95.85 | 0.926 | 0.551 |
| b-from-start | fast-lewm | 100 | 38% | 46% | 75.18 | 169.14 | 0.741 | 0.533 |
| b-from-start | bc-12k-25 | 100 | 2% | 4% | 93.55 | 47.21 | 0.896 | 0.008 |
| b-from-start | curriculum-12k | 100 | 1% | 5% | 92.68 | 88.50 | 0.891 | 0.546 |
| b-from-start | abrupt-12k | 100 | 1% | 4% | 82.65 | 107.78 | 0.911 | 0.543 |
| b-from-start | abrupt-21k | 100 | 2% | 4% | 88.58 | 122.47 | 0.859 | 0.551 |
| b-from-start | teacher | 100 | 31% | 41% | 76.65 | 244.11 | 0.677 | 0.537 |
| a-throughout | bc-12k-10 | 100 | 36% | 64% | 47.43 | 37.80 | 0.437 | 0.019 |
| a-throughout | curriculum-21k | 100 | 29% | 57% | 51.11 | 62.92 | 0.427 | 0.548 |
| a-throughout | fast-lewm | 100 | 89% | 95% | 9.92 | 53.87 | 0.084 | 0.532 |
| a-throughout | bc-12k-25 | 100 | 27% | 60% | 58.10 | 52.14 | 0.524 | 0.007 |
| a-throughout | curriculum-12k | 100 | 25% | 58% | 54.41 | 92.53 | 0.484 | 0.543 |
| a-throughout | abrupt-12k | 100 | 16% | 52% | 49.22 | 89.00 | 0.466 | 0.545 |
| a-throughout | abrupt-21k | 100 | 20% | 52% | 49.41 | 78.38 | 0.507 | 0.550 |
| a-throughout | teacher | 100 | 90% | 96% | 9.03 | 46.07 | 0.072 | 0.532 |
| sequence | bc-12k-10 | 100 | 5% | 56% | 46.62 | 37.12 | 0.490 | 0.015 |
| sequence | curriculum-21k | 100 | 2% | 44% | 44.16 | 69.87 | 0.574 | 0.425 |
| sequence | fast-lewm | 100 | 71% | 95% | 13.41 | 31.09 | 0.156 | 0.527 |
| sequence | bc-12k-25 | 100 | 6% | 50% | 46.93 | 54.32 | 0.542 | 0.006 |
| sequence | curriculum-12k | 100 | 1% | 49% | 50.40 | 89.26 | 0.634 | 0.412 |
| sequence | abrupt-12k | 100 | 4% | 52% | 47.32 | 89.94 | 0.467 | 0.432 |
| sequence | abrupt-21k | 100 | 7% | 47% | 46.19 | 85.98 | 0.556 | 0.437 |
| sequence | teacher | 100 | 65% | 96% | 23.00 | 36.98 | 0.197 | 0.529 |

## Aggregate generalization

Each column is an equal-weight mean of its listed conditions. Goal switching combines mid-rollout replacement and strict three-goal completion. Disturbance aggregation uses the four moderate conditions. The columns remain separate outcomes.

| Controller | nominal | novel goals | long horizon | disturbances | changed physics | goal switching |
|---|---:|---:|---:|---:|---:|---:|
| abrupt-12k | 18.0% | 20.0% | 2.7% | 12.2% | 16.2% | 3.0% |
| abrupt-21k | 13.0% | 20.0% | 3.3% | 8.5% | 12.0% | 6.0% |
| bc-12k-10 | 41.0% | 36.3% | 0.7% | 24.5% | 37.2% | 10.5% |
| bc-12k-25 | 32.0% | 28.0% | 2.3% | 19.0% | 30.7% | 8.5% |
| curriculum-12k | 23.0% | 22.7% | 3.3% | 16.8% | 21.2% | 4.5% |
| curriculum-21k | 26.0% | 20.3% | 2.3% | 15.0% | 21.5% | 3.0% |
| fast-lewm | 91.0% | 87.3% | 19.7% | 76.5% | 90.5% | 71.5% |
| teacher | 92.0% | 86.3% | 16.3% | 74.0% | 90.3% | 70.0% |

## Compute and interpretation

The compute ledger separates goal-cache construction, controller loading, online preprocessing and encoding, planning or policy inference, simulation, and extended training. Historical Fast-LeWM pretraining compute is unavailable. The paired results include absolute differences, retention, a paired difference of degradations, and Holm-adjusted exact tests over the primary comparison family. Confidence intervals remain exploratory.

- Novel goal configurations showed curriculum-minus-BC differences from -18.0 to -10.0 percentage points. Check paired confidence intervals, nominal degradation, and object-only error before interpreting a practical advantage.
- Longer-horizon manipulation showed curriculum-minus-BC differences from -19.0 to +4.0 percentage points. Check paired confidence intervals, nominal degradation, and object-only error before interpreting a practical advantage.
- Unexpected disturbances showed curriculum-minus-BC differences from -18.0 to -2.0 percentage points. Check paired confidence intervals, nominal degradation, and object-only error before interpreting a practical advantage.
- Changed physical dynamics showed curriculum-minus-BC differences from -19.0 to -13.0 percentage points. Check paired confidence intervals, nominal degradation, and object-only error before interpreting a practical advantage.
- Sequential goal switching showed curriculum-minus-BC differences from -11.0 to -3.0 percentage points. Check paired confidence intervals, nominal degradation, and object-only error before interpreting a practical advantage.
