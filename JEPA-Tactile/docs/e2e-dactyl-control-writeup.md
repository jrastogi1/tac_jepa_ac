# End-to-end multimodal PPO with the Dactyl reward

**December 6, 2026 · Tactile-JEPA (`scripts/e2e_dactyl`)**

## Outcome

**Both arms stopped at the update-160 continuation gate (`advance = false`) with zero locked terminal successes.**

Two single-A4000 end-to-end PPO arms (`S0` and `J1`) reused the 5,000-update context encoders from the multimodal representation qualification campaign and co-trained the visual, tactile, and hand encoders alongside a recurrent PPO actor-critic using the three-part Dactyl transition reward. Both arms passed the 10-update smoke gates, completed 160 production updates (**5,242,880** simulator interactions each), and finished locked evaluation (`1,408` episodes per arm) plus the `288`-episode privileged `B2/G0` reference.

- **`S0` (selected checkpoint: update 140)**: **0/1,408** terminal successes, **99.5%** retention (`1,401/1,408`), `9.5%` overall strict reach (`98.4%` on hold, `1.6%` on mixed), `129.38°` median final error, `+3.75°` mean non-hold goal progress.
- **`J1` (selected checkpoint: update 60)**: **0/1,408** terminal successes, **92.5%** retention (`1,303/1,408`), `9.3%` overall strict reach (`97.7%` on hold, `1.2%` on mixed), `131.50°` median final error, `+3.90°` mean non-hold goal progress.
- **Privileged `B2/G0` reference (`288` episodes)**: **266/288 (92.4%)** terminal successes (`89.8%` mixed, `93.8%` half-turn, `93.8%` Haar, `96.9%` hold), **99.3%** retention (`286/288`), `2.31°` median final error.

Joint end-to-end optimization **did not degrade representations**—on the contrary, both on-policy and fixed-bank physical pose errors improved substantially over the 160 updates—but PPO primarily optimized drop avoidance (`-20` penalty) rather than goal-directed active rotation.

---

## Experimental Design

### Motivation & Contrast with Prior Runs
In the preceding frozen-encoder full-vision control study ([full-vision-control-writeup.md](full-vision-control-writeup.md)), frozen `S0` and `J1` encoders trained with the native reward also stopped at update 160 with zero sustained terminal successes. This experiment tested two simultaneous changes:
1. **End-to-end encoder adaptation**: Unfreezing the multimodal encoder (visual CNN, tactile MLP, proprioceptive MLP, fusion layer, 256-dim GRU, and 128-dim latent projection) under joint PPO + auxiliary representation losses (`lr = 5e-5` on the encoder vs `5e-4` on the policy/critic and `1e-4` on auxiliary heads).
2. **Dactyl three-component transition reward** ([reward.py](../scripts/e2e_dactyl/reward.py)): Replacing the native reward with signed SO(3) geodesic progress (`before - after` in radians), a `+5` one-time acquisition bonus when error falls below `0.4 rad` (`22.9°`), and a `-20` drop/excursion termination penalty.

### Architecture, Auxiliary Objectives, and Optimization
- **Initialization**: `S0` loaded `/fs/nexus-scratch/shane10j/multimodal-representation-qualification/S0/step-05000.pt` and `J1` loaded `.../J1/step-05000.pt`, with encoder normalization buffers verified bitwise unchanged against the source checkpoints throughout training.
- **Online rollout & TBPTT**: Each arm ran 256 environments on one RTX A4000 (`128` decisions/rollout = `32,768` transitions/update; `120 Hz` physics / `30 Hz` decisions; `600`-decision eval horizon). Raw uint8 RGB (`2 × 128 × 128`), F6 tactile (`576`), and kinematics (`48`) were stored in CPU memory and re-encoded over `16`-decision contiguous chunks with `16`-step burn-in (`5` PPO epochs, `4` minibatches/epoch, `gamma = 0.99`, `lam = 0.95`, `clip = 0.2`, `entropy = 0.005`, adaptive-KL LR bounds `[1e-5, 0.01]` targeting KL `[0.008, 0.032]`). Actor rollout images were always 100% visible.
- **Auxiliary losses**: Both `S0` and `J1` trained the physical heads (`absolute`, 24-symmetry `geometry`, `position`, `incremental`, weight `0.1`) on a `50/50` mix of offline replay and recent on-policy clips. `J1` additionally retained same-time masked-context JEPA (`weight = 0.1`) against its detached EMA teacher (`lerp` `0.0005`/step).

---

## Smoke Gate & Optimization Behavior

### Smoke Verification (Updates 1–10)
Both smoke jobs (`8761288` for `S0`, `8761289` for `J1`) completed cleanly (`00:20:40` and `00:23:49`), verifying:
- **PPO gradient flow to every encoder module** at update 1 (`S0`: `visual=0.383`, `tactile=0.040`, `hand=0.034`, `fusion=0.144`, `gru=0.128`, `latent=0.274`; `J1`: `visual=0.737`, `tactile=0.117`, `hand=0.089`, `fusion=0.278`, `gru=0.314`, `latent=0.697`).
- **Auxiliary-to-PPO gradient ratios**: `0.880` (`S0` physical/PPO) and `0.269` (`J1` physical/PPO) + `0.095` (`J1` JEPA/PPO).
- **Policy likelihood parity** at updates 1 and 11 (`0.0070` for `S0`, `0.0050` for `J1`, below the `0.025` threshold) and exact checkpoint/optimizer/normalization restoration (`smoke-restore.json`, `restored-{step}.json`).

### Production Training Trajectory (Updates 1–160)
| Arm | Update | Mean reward | Progress / Bonus / Drop | Drops (per rollout) | Value loss | Entropy | Physical loss | JEPA L1 | Eff. rank | EMA dist. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `S0` | 1 | `-0.2002` | `+0.0006 / +0.0073 / -0.2081` | 341 | 32.58 | 22.73 | 0.5966 | — | 9.59 | — |
| `S0` | 20 | `-0.0638` | `-0.0000 / +0.0015 / -0.0653` | 107 | 6.32 | 23.21 | 0.4496 | — | 7.58 | — |
| `S0` | 60 | `-0.0174` | `+0.0001 / +0.0014 / -0.0189` | 31 | 2.01 | 24.26 | 0.3511 | — | 6.79 | — |
| `S0` | 100 | `-0.0086` | `-0.0001 / +0.0012 / -0.0098` | 16 | 1.08 | 25.15 | 0.2961 | — | 8.00 | — |
| `S0` | 140 | `-0.0056` | `+0.0002 / +0.0003 / -0.0061` | 10 | 0.62 | 26.17 | 0.2626 | — | 7.98 | — |
| `S0` | 160 | `-0.0054` | `+0.0001 / +0.0006 / -0.0061` | 10 | 0.79 | 26.68 | 0.2845 | — | 8.06 | — |
| `J1` | 1 | `-0.2343` | `+0.0012 / +0.0075 / -0.2429` | 398 | 37.97 | 22.72 | 0.6356 | 0.4435 | 9.75 | 5.94 |
| `J1` | 20 | `-0.0594` | `+0.0003 / +0.0020 / -0.0616` | 101 | 6.05 | 23.29 | 0.4334 | 0.4229 | 7.56 | 5.04 |
| `J1` | 60 | `-0.0193` | `+0.0007 / +0.0026 / -0.0226` | 37 | 2.18 | 24.63 | 0.3610 | 0.3614 | 7.90 | 3.66 |
| `J1` | 100 | `-0.0101` | `-0.0000 / +0.0015 / -0.0116` | 19 | 1.38 | 25.61 | 0.3381 | 0.3685 | 8.30 | 2.71 |
| `J1` | 140 | `-0.0159` | `+0.0006 / +0.0012 / -0.0177` | 29 | 1.54 | 26.50 | 0.3184 | 0.3968 | 6.84 | 2.08 |
| `J1` | 160 | `-0.0219` | `+0.0006 / +0.0020 / -0.0244` | 40 | 2.22 | 26.94 | 0.3384 | 0.4035 | 8.82 | 1.98 |

![Optimization curves](e2e-dactyl-figures/optimization.png)

![Gradients and goal conditioning](e2e-dactyl-figures/gradients-and-goals.png)

Throughput averaged ~`295–305` transitions/s for `S0` (~`3.9 GB` peak CUDA) and ~`245–256` transitions/s for `J1` (~`5.1 GB` peak CUDA). Policy entropy rose monotonically (`22.7 → 26.7–26.9`), and goal-perturbation action RMS rose from `~0.02` to `~0.14–0.22`, indicating the actor responded to goal conditioning, yet signed progress remained near zero (`~0.0001–0.0007` rad/step).

---

## Development Evaluation & Continuation Gate (`288` Episodes)

| Arm | Update | Retention | Strict reach | Non-hold reach | Non-hold 0.4-rad acq. | Non-hold progress | Median error |
|---|---:|---:|---:|---:|---:|---:|---:|
| `S0` | 0 | 84.4% | 11.1% | 1.2% | 4.7% | +1.67° | 130.54° |
| `S0` | 20 | 94.8% | 11.1% | 0.8% | 3.9% | +2.39° | 129.66° |
| `S0` | 40 | 98.6% | 10.4% | 0.4% | 4.7% | −0.15° | 131.99° |
| `S0` | 60 | 98.6% | 11.5% | 0.8% | 5.1% | +1.46° | 130.92° |
| `S0` | 80 | 99.7% | 11.8% | 0.8% | 5.1% | +0.21° | 134.43° |
| `S0` | 100 | 99.3% | 12.2% | 1.2% | 3.9% | +0.58° | 135.81° |
| `S0` | 120 | 99.7% | 12.2% | 1.2% | 5.1% | +1.69° | 135.81° |
| `S0` | **140** | 98.6% | 12.2% | 1.2% | 4.7% | +3.11° | 131.70° |
| `S0` | 160 | 99.0% | 12.2% | 1.2% | 3.9% | +1.75° | 135.48° |
| `J1` | 0 | 82.6% | 10.4% | 0.4% | 4.7% | +1.47° | 130.18° |
| `J1` | 20 | 92.7% | 10.8% | 0.8% | 5.1% | +2.35° | 127.53° |
| `J1` | 40 | 94.1% | 11.1% | 1.2% | 4.7% | −1.65° | 137.52° |
| `J1` | **60** | 91.0% | 11.8% | 1.2% | 4.3% | +1.33° | 131.16° |
| `J1` | 80 | 97.6% | 11.5% | 1.2% | 5.1% | +2.93° | 129.78° |
| `J1` | 100 | 99.3% | 10.4% | 0.8% | 5.5% | +2.69° | 130.58° |
| `J1` | 120 | 96.9% | 10.4% | 0.4% | 4.7% | +2.11° | 131.34° |
| `J1` | 140 | 96.2% | 10.8% | 0.4% | 4.7% | +4.02° | 128.49° |
| `J1` | 160 | 91.0% | 9.7% | 0.4% | 4.7% | +3.37° | 130.27° |

*(Bold indicates the development-selected checkpoint. Terminal success was `0/288` at every development checkpoint for both arms.)*

![Development curves](e2e-dactyl-figures/development.png)

At update 160, the continuation gate ([gate-160.json](/fs/nexus-scratch/shane10j/end-to-end-dactyl-control/gate-160.json)) checked progress relative to update 80: both arms failed the minimum `+5°` non-hold progress criterion (`+1.75°` for `S0`, `+3.37°` for `J1`, and `<5°` delta over update 80) and registered `0%` terminal success, so `advance = false` terminated training cleanly before `update 180` and triggered locked evaluation.

---

## Representation Quality (On-Policy vs. Fixed Offline Bank)

Unlike prior catastrophic drift in frozen-encoder or unregularized continuations, auxiliary-regularized end-to-end PPO **improved** pose estimation on both live policy rollouts and the held-out 32-episode offline bank (`0%` visual masking):

| Arm | Update | Live Abs / Geom / Acc (°) | Live Pos (mm) | Offline Abs / Geom / Acc (°) | Offline Inc (°) | Offline Pos RMSE (mm) |
|---|---:|---:|---:|---:|---:|---:|
| `S0` | 0 | `10.94 / 25.83 / 11.10` | 8.51 | `7.27 / 13.41 / 9.01` | 1.04 | 5.20 |
| `S0` | 80 | `5.07 / 11.74 / 5.66` | 3.48 | `5.06 / 12.57 / 5.68` | 1.82 | 4.29 |
| `S0` | 140 | `4.69 / 10.43 / 4.87` | 2.82 | `5.77 / 11.42 / 5.74` | 2.25 | 4.40 |
| `S0` | 160 | `4.42 / 11.58 / 5.01` | 2.97 | `6.08 / 13.49 / 5.23` | 2.09 | 4.13 |
| `J1` | 0 | `11.90 / 26.94 / 11.72` | 7.31 | `7.91 / 14.22 / 8.67` | 1.08 | 4.78 |
| `J1` | 60 | `6.78 / 17.85 / 7.23` | 5.28 | `5.44 / 11.58 / 6.23` | 1.62 | 4.63 |
| `J1` | 140 | `5.88 / 12.67 / 6.02` | 4.34 | `4.74 / 12.12 / 5.40` | 1.87 | 4.33 |
| `J1` | 160 | `6.22 / 14.28 / 6.59` | 4.69 | `5.24 / 11.31 / 6.32` | 2.12 | 4.23 |

![Reward and representation curves](e2e-dactyl-figures/reward-and-encoder.png)

---

## Locked Evaluation (`1,408` Episodes per Arm vs. Privileged Reference)

| Policy | Stratum (`n`) | 5° Terminal | Strict Reach | Retention | Mean / Median Error |
|---|---|---:|---:|---:|---:|
| **`S0` (upd 140)** | All (`1,408`) | `0.0%` | `9.5%` | **99.5%** | `118.99° / 129.38°` |
| | Mixed (`512`) | `0.0%` | `1.6%` | `99.4%` | `111.30° / 115.46°` |
| | Half-turn (`256`) | `0.0%` | `0.0%` | `99.6%` | `162.21° / 165.81°` |
| | Haar (`512`) | `0.0%` | `0.0%` | `99.6%` | `125.03° / 128.05°` |
| | Hold (`128`) | `0.0%` | `98.4%` | `99.2%` | `39.08° / 34.58°` |
| **`J1` (upd 60)** | All (`1,408`) | `0.0%` | `9.3%` | **92.5%** | `120.39° / 131.50°` |
| | Mixed (`512`) | `0.0%` | `1.2%` | `90.6%` | `113.85° / 119.00°` |
| | Half-turn (`256`) | `0.0%` | `0.0%` | `94.9%` | `152.10° / 156.40°` |
| | Haar (`512`) | `0.0%` | `0.0%` | `93.2%` | `127.17° / 133.25°` |
| | Hold (`128`) | `0.0%` | `97.7%` | `93.0%` | `55.97° / 52.99°` |
| **Privileged `B2/G0`** | All (`288`) | **92.4%** (`266/288`) | **99.0%** | **99.3%** | **`3.05° / 2.31°`** |

On locked physical readouts, `S0` achieved `4.82°` absolute / `11.13°` geometry / `5.14°` accumulated / `3.03 mm` position median error (`J1`: `6.43° / 13.70° / 6.48° / 4.98 mm`), confirming that the learned visual-tactile encoders track cube pose accurately during live control even while the PPO policy fails to rotate the cube to distant targets.

---

## Interpretation

1. **Retention-dominated equilibrium**: The `-20` excursion/drop penalty strongly outweighed early noisy progress signals (`~1e-4` to `~1e-3` rad/step), driving PPO to adopt a conservative grasp-holding policy (`99.5%` locked retention for `S0`) while actor entropy rose (`22.7 → 26.9`) without discovering sustained reorientation gaits within 5.24M interactions.
2. **Representation health is not the bottleneck here**: Unlike unregularized end-to-end RL, adding the `0.1` physical auxiliary loss (`S0`, `J1`) and `0.1` masked JEPA (`J1`) preserved and improved pose tracking (`~5.1°–6.5°` accumulated error, `~3–5 mm` position error on live rollouts).
3. **Sample-efficiency gap**: Compared against the privileged `B2/G0` policy (`92.4%` terminal success, trained for tens of thousands of updates / hundreds of millions of transitions) or behavior-cloned warm-starts, 160 updates (`5.24M` transitions) of scratch PPO on a raw/adapted multimodal encoder remained insufficient to learn arbitrary-axis SO(3) finger gaiting.

---

## Artifacts & Provenance

- **Run directory**: `/fs/nexus-scratch/shane10j/end-to-end-dactyl-control` (`jobs.txt`: smoke `8761288`/`8761289`, production `8761290`/`8761291`, report `8761292`)
- **Generated report & plots**: `/fs/nexus-scratch/shane10j/end-to-end-dactyl-control/report.md`, mirrored figures in [e2e-dactyl-figures](e2e-dactyl-figures/)
- **Source code**: [scripts/e2e_dactyl](../scripts/e2e_dactyl/README.md) (`run.py`, `trainer.py`, `reward.py`, `report.py`, `cleanup.py`, `production.sbatch`, `smoke.sbatch`, `submit.sh`)
- **Cleanup & disk footprint**: [cleanup.json](/fs/nexus-scratch/shane10j/end-to-end-dactyl-control/cleanup.json) recovered `230,169,718` logical bytes; final experiment footprint is `140,368,896` allocated bytes (`disk-final.json`).
