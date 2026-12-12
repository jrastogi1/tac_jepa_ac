**fig01_main_performance.** Seven methods on the regular expert-route and random OOD banks (100 episodes per bank). LeWAM uses Best-of-K; BC and DAgger are deterministic. Bars show three-seed means, error bars sample SD, and symbols individual seeds. The reused upstream model may overlap route families.

**fig01b_ood_detail.** Random OOD detail from Figure 1; vertical axis is restricted to 0–25%. Three training seeds; error bars show sample SD.

**fig02_modality_adaptation_ablation.** Fixed-budget DAgger training strategies on regular and OOD banks. Three training seeds; connected small markers indicate matched seeds, lines and error bars show means and sample SD. All use 17k downstream updates, 15k learner actions and 3k queries per seed; blind training durations differ, adaptation updates are reallocated, and all retain the adapted teacher. Abrupt + Adapt. used two-rank rather than four-rank DDP. Three seeds give limited precision.

**fig02a_four_metrics.** Fixed-budget DAgger training strategies on regular and OOD banks. Three training seeds; connected small markers indicate matched seeds, lines and error bars show means and sample SD. All use 17k downstream updates, 15k learner actions and 3k queries per seed; blind training durations differ, adaptation updates are reallocated, and all retain the adapted teacher. Abrupt + Adapt. used two-rank rather than four-rank DDP. Three seeds give limited precision.

**fig02b_paired_training_differences.** Fixed-budget DAgger training strategies on regular and OOD banks. Three training seeds; connected small markers indicate matched seeds, lines and error bars show means and sample SD. All use 17k downstream updates, 15k learner actions and 3k queries per seed; blind training durations differ, adaptation updates are reallocated, and all retain the adapted teacher. Abrupt + Adapt. used two-rank rather than four-rank DDP. Three seeds give limited precision. Differences are computed within matched seed IDs.

**fig03_dagger_ablation.** Within-architecture offline versus DAgger training on regular and OOD banks. Three seeds, linked by seed; large markers are means. LeWAM training strategies also differ in blind training duration and use a privileged teacher.

**fig03b_dagger_four_metrics.** Offline and interactive comparisons; lines connect the same three training seeds. All metrics use the recorded 100-episode regular or OOD banks.

**fig04_inference_ablation.** Direct, Best-of-K and gradient inference across five LeWAM configurations, compared on regular and OOD banks; three training seeds, error bars sample SD. The latency panel shows seed means and seed measurements, with a logarithmic time axis; decision horizons and timing scopes differ, so latency is not a controlled hardware comparison.

**fig04b_inference_tradeoff.** Regular-bank latency versus success for deterministic DAgger and Abrupt − Adapt. at three inference modes. Points are three-seed means; timing scope and action horizons differ.

**fig05_failure_analysis.** Per-seed no-contact frequency, signed block progress, and success conditional on contact. Regular and random OOD banks are shown separately. Three training seeds; error bars are sample SD. Conditional success is calculated from episodes within each seed before aggregation.

**fig05d_contact_conditional.** Probability of contact and conditional official and object-only success, calculated per seed from the individual regular or random OOD episodes. Bars are three-seed means and errors sample SD; conditioning denominators are included in the source table.

**fig07_fastlewm_preliminary.** Earlier Fast-LeWM studies on the original overlapping bank; one training seed. Scratch CEM uses a different goal interface. Frozen-encoder policy results are separate controllers; no training-seed uncertainty is available.

**app01_initially_unsolved.** Success restricted to initially object-unsolved episodes in the regular bank (64 episodes per seed). Three training seeds; bars are means, errors sample SD.

**app07_individual_seeds.** Individual training-seed results for all seven methods and four success measures. Each point summarizes 100 episodes for one seed.

**fig05c_contact_initialization.** Earlier seed-42 OOD diagnostic: standard versus contact initialization, 100 paired episodes. Contact initialization changes pusher placement and sensory history, so it is not a tactile-only intervention.

**app02_interaction_efficiency.** Regular success versus logged online interactions, queries, and valid action labels. Three-seed means. G counts come from its collection manifests; other counts come from the campaign training ledger.

**fig06_representation_learning.** Fixed blind-validation measurements and latent rank from logged training checkpoints, using three training seeds. Solid lines are seed means and shading sample SD at actually logged common updates; no interpolation. Gray dotted lines mark alternate student starts. Colored dotted lines mark progressive mask transitions and dashed colored lines mark fully blind stages. Abrupt stages remain blind. Losses are not task success and rank is not a direct quality score.

**fig06b_training_diagnostics.** Logged training and representation diagnostics across three seeds, averaged only at matching recorded updates; shading is sample SD. Training-stage input masking differs across methods, so these curves are not blind-evaluation comparisons.

**fig06c_flow_diagnostics.** Additional logged diagnostics. Offline and learner validation are distinct datasets, evaluated with blind current-state inputs; the student training masks vary by stage. Three-seed means and sample SD at common measured updates.

**app04_extended_training.** Single-seed extended checkpoints on regular and random OOD banks. Lines connect only checkpoints in the same saved model lineage; isolated points have no matched extensions. LeWAM positions include 5k teacher updates. These are not three-seed estimates.

**app03_compute_efficiency.** Reported task-level allocated GPU-hours versus regular success. Timing scopes are not fully harmonized; the historical DAgger seed-42 time is missing, and the separate two-GPU abrupt-adaptation student-optimization time is not combined with end-to-end task time. Do not treat as a controlled efficiency ranking.

**app06_flow_baselines.** Earlier single-seed deterministic and flow-matching policy baselines on the generated expert-route bank. Different training data and interaction budgets apply. LeWAM uses Best-of-K; its 26k total includes 5k teacher adaptation and 21k student updates. Seed uncertainty is unavailable.

**app08_fastlewm_action_budget.** Earlier single-seed random OOD diagnostic: cumulative success during 100 actions, with the original 50-action budget marked. Controller starts are paired; this is separate from current three-seed results.

**app08_fastlewm_teacher_modality.** Earlier Fast-LeWM teacher sensory perturbations and offline candidate-change diagnostic. Closed-loop measurements use 10 episodes per condition; candidate-change rates use saved windows. One training seed; these are distinct protocols.

**fig05b_qualitative_trajectories.** Recorded Best-of-K trajectories from Prog. − Adapt., seed 123. The lowest episode ID satisfying each stated outcome predicate was selected independently on the regular or OOD bank. Block outlines use actual saved positions and angles at start, midpoint and end; orange outlines are goals, dark lines are pusher paths, crosses are goal pusher positions, and red points denote contact. Shapes use the simulator T geometry. Single seed; not representative estimates.

**app05_teacher_qualification.** Privileged multimodal teacher versus blind offline student on the same 100-episode generated expert-route bank, seed 42, Best-of-K. Original-native and instrumented qualification used a different RNG/batching protocol and are not directly pooled with this comparison.
