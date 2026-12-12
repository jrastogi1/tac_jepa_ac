# Contact-JEPA physical friction generalization

Training friction is 1.0. Both test directions were declared before evaluation; no further training or checkpoint selection. These are reused validation grasp clusters, not new objects or tasks.

Complete seeds: 3/3. Main policy/friction evaluations: 24/24.

| Arm | Nominal friction 1.0 | Friction 0.6 | Friction 1.4 | Shift mean |
|---|---:|---:|---:|---:|
| terminal | 35.3% | 13.6% | 44.7% | 29.2% |
| contact | 32.5% | 13.6% | 42.5% | 28.1% |
| mae | 34.2% | 16.4% | 39.7% | 28.1% |
| random | 31.7% | 13.6% | 31.4% | 22.5% |

## Paired differences under friction shifts

Crossed bootstrap over seeds and grasp clusters, 10,000 draws. Three training seeds limit precision.

| Contrast | Difference pp | Bootstrap 95% interval pp | Per-seed difference pp |
|---|---:|---:|---|
| terminal − mae | +1.11 | [-5.97, +7.36] | -0.42, +2.08, +1.67 |
| terminal − random | +6.67 | [+0.28, +12.36] | +8.33, +5.42, +6.25 |
| contact − terminal | -1.11 | [-7.64, +5.83] | -3.75, -2.92, +3.33 |
| contact − mae | +0.00 | [-6.11, +5.83] | -4.17, -0.83, +5.00 |
| contact − random | +5.56 | [-0.42, +11.11] | +4.58, +2.50, +9.58 |

## Reset and repeat diagnostics

Seed 1, friction 0.6: initially >=2 contacting fingers in 85.8% of episodes. Reference success 13.3%, repeat 14.2%.
Seed 1, friction 1.4: initially >=2 contacting fingers in 100.0% of episodes. Reference success 46.7%, repeat 51.7%.
Seed 2, friction 0.6: initially >=2 contacting fingers in 85.8% of episodes. Reference success 15.8%, repeat 15.0%.
Seed 2, friction 1.4: initially >=2 contacting fingers in 100.0% of episodes. Reference success 47.5%, repeat 47.5%.
Seed 3, friction 0.6: initially >=2 contacting fingers in 85.8% of episodes. Reference success 11.7%, repeat 10.8%.
Seed 3, friction 1.4: initially >=2 contacting fingers in 100.0% of episodes. Reference success 40.0%, repeat 40.8%.

No episodes were filtered by initial contact. All policies use matched measured resets within a friction condition; hidden solver caches cannot be restored exactly. JEPA deployment candidates are tactile-only; reconstruction/random actors are research controls. Positive differences here would establish evidence only for these friction shifts, not general superiority.
