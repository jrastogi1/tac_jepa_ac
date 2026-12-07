# Multimodal representation training progress

Snapshot through 2026-12-05 05:02:01 PM ET.

| Arm | Latest optimizer update | Latest clean development probe | Latest validation | Status |
|---|---:|---:|---:|---|
| S0 | 5,000 | 5,000 | 5,000 | Complete |
| J0 | 5,000 | 5,000 | 5,000 | Complete |
| J1 | 4,350 | 4,000 | 4,000 | Running |

![Validation progress](validation-progress.png)

![Training progress](training-progress.png)

## Clean frozen MLP probes on the 32-episode development bank

These readouts use full vision on the same trajectories in every arm. The legacy masking error affected the nonzero mask levels. Those results are excluded. Corrected masking and rotation diagnostics run after the original training array completes.

| Arm | Update | Absolute median ° | Geometry median ° | Accumulated median ° | Incremental median ° | Position RMSE mm |
|---|---:|---:|---:|---:|---:|---:|
| S0 | 0 | 19.92 | 38.17 | 82.09 | 1.49 | 21.70 |
| S0 | 500 | 12.87 | 39.99 | 18.50 | 2.34 | 10.17 |
| S0 | 1,000 | 10.74 | 37.81 | 13.18 | 2.60 | 7.01 |
| S0 | 2,000 | 13.30 | 34.83 | 13.61 | 3.23 | 5.59 |
| S0 | 3,000 | 12.62 | 30.26 | 14.53 | 3.91 | 5.10 |
| S0 | 4,000 | 12.70 | 31.43 | 14.00 | 4.33 | 5.50 |
| S0 | 5,000 | 10.06 | 34.49 | 13.70 | 4.36 | 5.61 |
| J0 | 0 | 19.92 | 38.17 | 82.09 | 1.49 | 21.70 |
| J0 | 500 | 20.65 | 34.13 | 37.19 | 1.80 | 40.97 |
| J0 | 1,000 | 19.17 | 37.85 | 29.07 | 1.99 | 40.83 |
| J0 | 2,000 | 17.71 | 42.11 | 27.25 | 2.31 | 39.31 |
| J0 | 3,000 | 24.09 | 38.30 | 33.85 | 2.63 | 40.19 |
| J0 | 4,000 | 21.86 | 41.55 | 27.87 | 3.36 | 40.90 |
| J0 | 5,000 | 25.92 | 38.95 | 28.58 | 2.99 | 42.51 |
| J1 | 0 | 19.92 | 38.17 | 82.09 | 1.49 | 21.70 |
| J1 | 500 | 12.83 | 42.31 | 17.55 | 2.51 | 9.97 |
| J1 | 1,000 | 11.13 | 39.29 | 13.39 | 3.30 | 7.42 |
| J1 | 2,000 | 11.69 | 35.37 | 11.55 | 3.28 | 7.10 |
| J1 | 3,000 | 11.82 | 33.92 | 14.23 | 2.82 | 5.93 |
| J1 | 4,000 | 10.85 | 28.04 | 15.12 | 3.44 | 6.13 |

## Native physical-head validation

These values use the smaller training-time validation bank. J0 trains without physical heads.

| Arm | Update | Absolute median ° | Geometry median ° | Accumulated median ° | Incremental median ° | Position RMSE mm |
|---|---:|---:|---:|---:|---:|---:|
| S0 | 500 | 12.55 | 20.25 | 20.46 | 1.30 | 9.92 |
| S0 | 1,000 | 11.28 | 14.81 | 14.16 | 0.90 | 5.82 |
| S0 | 1,500 | 9.41 | 13.75 | 14.28 | 0.92 | 6.76 |
| S0 | 2,000 | 8.89 | 8.32 | 10.06 | 0.69 | 5.27 |
| S0 | 2,500 | 9.15 | 7.99 | 10.08 | 0.89 | 5.05 |
| S0 | 3,000 | 6.90 | 7.30 | 10.52 | 0.76 | 4.87 |
| S0 | 3,500 | 7.45 | 6.49 | 8.26 | 0.93 | 5.37 |
| S0 | 4,000 | 5.59 | 9.01 | 10.74 | 0.96 | 4.42 |
| S0 | 4,500 | 6.42 | 7.42 | 9.30 | 0.83 | 4.15 |
| S0 | 5,000 | 7.07 | 8.24 | 5.93 | 1.09 | 3.33 |
| J1 | 500 | 14.72 | 17.04 | 13.76 | 1.20 | 11.97 |
| J1 | 1,000 | 12.00 | 13.86 | 10.88 | 1.06 | 6.19 |
| J1 | 1,500 | 7.84 | 12.32 | 9.19 | 1.07 | 6.34 |
| J1 | 2,000 | 7.50 | 8.23 | 10.25 | 1.05 | 6.74 |
| J1 | 2,500 | 8.73 | 9.35 | 8.60 | 1.02 | 4.87 |
| J1 | 3,000 | 7.96 | 7.57 | 7.79 | 0.75 | 5.17 |
| J1 | 3,500 | 6.20 | 6.06 | 7.46 | 0.76 | 3.70 |
| J1 | 4,000 | 6.17 | 5.59 | 9.19 | 0.79 | 4.34 |

## JEPA validation and gradient monitoring

| Arm | Update | Matched L1 | Shuffled L1 | Effective context rank |
|---|---:|---:|---:|---:|
| J0 | 500 | 0.2826 | 1.0928 | 4.65 |
| J0 | 1,000 | 0.2231 | 1.1077 | 4.31 |
| J0 | 1,500 | 0.2576 | 1.1185 | 4.56 |
| J0 | 2,000 | 0.2834 | 1.1143 | 4.45 |
| J0 | 2,500 | 0.2469 | 1.1041 | 4.31 |
| J0 | 3,000 | 0.2165 | 1.1067 | 4.58 |
| J0 | 3,500 | 0.2248 | 1.1236 | 4.68 |
| J0 | 4,000 | 0.2325 | 1.0998 | 4.78 |
| J0 | 4,500 | 0.2502 | 1.0944 | 4.98 |
| J0 | 5,000 | 0.2408 | 1.0985 | 4.72 |
| J1 | 500 | 0.4197 | 1.0566 | 5.97 |
| J1 | 1,000 | 0.3145 | 1.0911 | 6.64 |
| J1 | 1,500 | 0.2674 | 1.1112 | 6.59 |
| J1 | 2,000 | 0.2598 | 1.1172 | 6.67 |
| J1 | 2,500 | 0.2590 | 1.0917 | 6.70 |
| J1 | 3,000 | 0.2288 | 1.0909 | 6.71 |
| J1 | 3,500 | 0.2321 | 1.0844 | 6.75 |
| J1 | 4,000 | 0.2491 | 1.1068 | 6.67 |

The complete sampled training histories are linked below. The training graph shows the per-update losses available to each objective.

- [S0 training log](/fs/nexus-scratch/shane10j/multimodal-representation-qualification/S0/train.jsonl)
- [J0 training log](/fs/nexus-scratch/shane10j/multimodal-representation-qualification/J0/train.jsonl)
- [J1 training log](/fs/nexus-scratch/shane10j/multimodal-representation-qualification/J1/train.jsonl)
- [Corrected diagnostic job ledger](/fs/nexus-scratch/shane10j/multimodal-representation-qualification/corrected/submission-ledger.txt)
