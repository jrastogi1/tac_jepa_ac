# Figure captions

Official success uses the full benchmark criterion, including pusher placement. Object-only success uses the block pose criterion. Paired bootstrap intervals resample episodes for fixed trained checkpoints.

1. **Main imitation comparison.** Success rates on the generated expert-window evaluation bank (100 episodes; 64 initially object-unsolved). Controllers received the update budgets specified in the source table. Official success requires the benchmark's full success criterion; object-only success evaluates block placement only. Bars show observed fractions. LeWAM used 5k teacher adaptation plus 12k student updates.
2. **Paired performance differences.** Paired episode-bootstrap differences in official success (percentage points); intervals are 95% paired bootstrap intervals. Generated expert-window bank, 100 paired episodes. The plotted intervals are pointwise and unadjusted.
3. **LeWAM Best-of-K performance.** Best-of-K results for the generated expert-window bank, 100 episodes and 64 initially unsolved.
4. **Manipulation accuracy.** Final block translation, orientation, and pusher errors on the same expert-window episodes. Lower is better. Boxes summarize 100 episodes per controller and mark means. The historical companion CSV contains additional inference-mode comparisons and is not shown in this figure.
5. **Generalization across banks.** Student and BC comparisons use 100 episodes per bank. The teacher qualification bank is separate from the original final bank. The generated bank shares route families with demonstrations, and cross-bank changes are not causal estimates.
6. **Progressive masking ablation.** Fast-LeWM frozen-encoder results, not LeWAM ablations. Evaluation uses the original overlapping bank of 100 episodes and final 12k policy endpoints. The initially unsolved subset has 64 episodes.
7. **Encoder versus planner.** Paired evaluation of predictive planning and frozen-encoder behavioral cloning. The planner and frozen policy share each 12k or 21k encoder checkpoint and were evaluated on the 100 original overlapping episodes.
8. **Action architecture and expert supervision.** Success versus downstream optimizer updates and online expert queries. LeWAM uses upstream visual/action pretraining; scratch imitation comparisons do not constitute a total data-efficiency comparison.
9. **Initial tactile contact.** Paired original and contact-initialized random OOD evaluations. The intervention also changes pusher start position and observation history.
10. **Additional action budget.** Cumulative official and object-only success by executed action count on the random OOD bank. Curves share the same episodes; mark the original 50-action budget.
11. **Curriculum schedule and validation learning.** Actual student training log measurements. Open-loop prediction losses are not closed-loop manipulation success.
12. **Teacher modality ablation.** Teacher closed-loop success by input condition. Closed-loop rates use 10 episodes per condition. Candidate changes use saved offline windows stratified by initial contact.
13. **Performance versus inference cost.** Per-invocation latency and official success on the same bank. The generated bank has 100 episodes. Standard BC executes 10 actions per invocation, and flow controllers execute five. Total inference is shown separately using the saved per-episode accounting.
14. **Training compute.** GPU-hours by method and accounting definition. LeWAM reports allocated GPU-hours and separate cache wall times. The subtotal covers 5k teacher adaptation and 12k student updates and excludes upstream pretraining. Fast-LeWM reported costs appear separately.
15. **Evaluation bank distributions.** Episode-level initial-state distributions and bank-construction schematic. Do not claim demonstration-family independence for generated windows.
16. **Analytical pusher-cost diagnostic.** Results on the separate fair-BC-variants bank. The fair-BC-variants held-out comparison contains 100 episodes.
17. **Updated matched budget.** The generated expert-window episodes are matched against the 17k evaluation records by episode and goal row. LeWAM combines 5k adaptation updates with 21k student updates. Standard BC, BC-Flow and DAgger-Flow received 26k training updates. Each bar summarizes 100 episodes. Deterministic DAgger is omitted pending a complete comparable evaluation.

Presentation figures show Best-of-K for each LeWAM model; hard OOD results are sorted by success. Missing DAgger contact-initialized evaluations are marked N/A.
