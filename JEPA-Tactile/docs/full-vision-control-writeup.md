# Full-vision multimodal representation control qualification

## Result

Both frozen-encoder PPO arms completed 160 updates and 5,242,880 interactions each. Both reached 99.3% retention on the final development evaluation, with zero terminal successes across the 288 episodes per arm. The development results do not qualify either representation for the full manipulation masking curriculum.

The scheduled continuation job failed while trying to interpret a physical-readout diagnostic filename as a checkpoint. The parser now selects only checkpoint evaluation files. I recomputed the gate from the completed data in an isolated directory for this writeup. Its result and the locked evaluation’s status are reported separately below.

## Experimental design

The experiment compares the original frozen 5,000-update supervised S0 context encoder against the original frozen 5,000-update physically supervised JEPA J1 context encoder. Both actors use full vision at every decision. The 183 actor inputs are the 128-dimensional causal latent, 48 measured hand and command values, the requested reset-relative rotation in 6D, and elapsed time. The separate 146-input critic uses the privileged native observation during training. Neither encoder nor its normalization statistics is optimized by PPO. Actor and critic use ELU networks.

The existing Allegro environment uses a 72 mm cube, four 120 Hz physics steps per decision, and a 600-decision finite horizon. Success uses strict SO(3) error within 5° and retention at the horizon. The experiment inherits the native reward and termination logic. Each lane keeps its encoder GRU history between PPO rollouts and clears it on episode reset. Inputs use two fresh pre-action RGB images, F6 tactile readings and the actual previous applied command.

Both arms use 256 global environments, 128 decisions per rollout, four global PPO minibatches, five optimizer epochs, gamma 0.99, GAE lambda 0.95, clipping 0.2, and adaptive learning rate initialized at 0.0005. J1 splits its environments across two RTX A4000 ranks and averages gradients. S0 uses one RTX A4000. The first 10 updates were a shared smoke gate. The initial audit-path and NCCL transport problems were corrected before PPO updates. The successful runs were J1 job 8750314 and S0 job 8750287.

## Live sensor and execution checks

| Arm | Live absolute median | Live geometry median | Live accumulated median | Live position median | Median production transitions/s |
|---|---:|---:|---:|---:|---:|
| S0 | 7.06 | 12.31 | 8.76 | 3.78 | 1,344 |
| J1 | 7.30 | 13.83 | 10.07 | 4.64 | 2,284 |

Angular values are in degrees and position is in millimetres. These native-head audits use short expert trajectories before PPO. The live software uses the original rasterizer and frozen normalization. Both arms passed the smoke gate, and J1’s two-rank synthetic PPO check agreed with the single-device loss and kept both replicas synchronized. Frozen encoder hashes were checked throughout training.

![PPO optimization and throughput](full-vision-control-figures/training.png)

## Development results

Each checkpoint uses 128 mixed goals, 64 exact half-turns, 64 Haar-random rotations and 32 holds under matched deterministic resets. Overall reach includes holds. The non-hold reach count below covers mixed, exact half-turn and Haar goals only. Median final error pools all 288 episodes.

| Arm | Update | Terminal successes | Non-hold reaches | Retention | Median final error |
|---|---:|---:|---:|---:|---:|
| S0 | 0 | 0/288 | 3/256 | 84.4% | 130.54° |
| S0 | 20 | 0/288 | 3/256 | 60.1% | 130.23° |
| S0 | 40 | 0/288 | 3/256 | 64.2% | 117.40° |
| S0 | 60 | 1/288 | 4/256 | 85.4% | 120.70° |
| S0 | 80 | 0/288 | 3/256 | 90.3% | 123.73° |
| S0 | 100 | 0/288 | 4/256 | 97.9% | 124.98° |
| S0 | 120 | 0/288 | 3/256 | 99.3% | 126.95° |
| S0 | 140 | 0/288 | 4/256 | 99.0% | 126.06° |
| S0 | 160 | 0/288 | 2/256 | 99.3% | 125.48° |
| J1 | 0 | 0/288 | 1/256 | 82.6% | 130.18° |
| J1 | 20 | 0/288 | 2/256 | 74.7% | 124.97° |
| J1 | 40 | 2/288 | 4/256 | 58.0% | 117.60° |
| J1 | 60 | 0/288 | 3/256 | 81.2% | 123.40° |
| J1 | 80 | 0/288 | 3/256 | 95.8% | 132.75° |
| J1 | 100 | 0/288 | 5/256 | 95.5% | 129.93° |
| J1 | 120 | 0/288 | 3/256 | 97.2% | 130.61° |
| J1 | 140 | 0/288 | 2/256 | 98.6% | 129.24° |
| J1 | 160 | 0/288 | 3/256 | 99.3% | 129.19° |

![Development learning curves](full-vision-control-figures/development.png)

### Final development checkpoint by goal

| Arm | Goal | Episodes | Terminal successes | Any-time reaches | Median final error |
|---|---|---:|---:|---:|---:|
| S0 | haar | 64 | 0 | 0 | 121.05° |
| S0 | half-turn | 64 | 0 | 0 | 160.00° |
| S0 | hold | 32 | 0 | 32 | 31.88° |
| S0 | mixed | 128 | 0 | 2 | 115.65° |
| J1 | haar | 64 | 0 | 0 | 124.95° |
| J1 | half-turn | 64 | 0 | 0 | 166.78° |
| J1 | hold | 32 | 0 | 28 | 30.23° |
| J1 | mixed | 128 | 0 | 3 | 121.96° |

## On-policy representation diagnostics

These are sampled native-head readouts from the first development batch. They describe that policy-generated subset.

| Arm | Update | Scored frames | Absolute median ° | Geometry median ° | Accumulated median ° | Position RMSE mm |
|---|---:|---:|---:|---:|---:|---:|
| S0 | 0 | 1033 | 10.94 | 25.83 | 11.10 | 11.81 |
| S0 | 40 | 989 | 8.51 | 18.09 | 9.01 | 5.49 |
| S0 | 80 | 1088 | 7.42 | 12.27 | 8.20 | 4.67 |
| S0 | 120 | 1120 | 6.87 | 10.73 | 7.58 | 4.64 |
| S0 | 160 | 1120 | 7.12 | 11.77 | 8.16 | 4.51 |
| J1 | 0 | 1030 | 11.90 | 26.94 | 11.72 | 9.87 |
| J1 | 40 | 970 | 9.08 | 19.17 | 9.84 | 7.27 |
| J1 | 80 | 1120 | 7.55 | 15.85 | 8.11 | 4.82 |
| J1 | 120 | 1096 | 6.78 | 13.41 | 8.04 | 4.65 |
| J1 | 160 | 1120 | 6.44 | 13.29 | 7.77 | 4.83 |

## Interpretation and stopping decision

Both policies improved retention substantially. Their best pooled median errors occurred at update 40, around 117°, and neither sustained that improvement. At update 160, neither arm registered a half-turn or Haar reach. The hold stratum explains most of the overall reach rate. The data show retention learning and weak goal-directed rotation at the matched budget. They leave open encoder information, adaptation to on-policy observations, exploration and PPO sample efficiency as possible limitations. The comparison uses one policy seed per arm. J1 and S0 also differ in their representation-training mask exposure.

The isolated gate recomputation returned **advance = false**. Its development-only ranking would select S0 update 60 and J1 update 100. Those are development selections. No locked result or matched B2/G0 reference run is available in the saved artifacts, and there is no evidence of a 320- or 640-update training stage. Prior privileged-controller success serves as historical task context.

## Artifacts

- [Run directory, checkpoints and logs](/fs/nexus-scratch/shane10j/full-vision-representation-control)
- [Slurm execution ledger](/fs/nexus-scratch/shane10j/full-vision-representation-control/jobs.txt)
- [Continuation failure log](/fs/nexus-scratch/shane10j/full-vision-representation-control/logs/fv-gate-160-8750317.err)
- [Implementation and experiment protocol](../scripts/full_vision_control/README.md)
