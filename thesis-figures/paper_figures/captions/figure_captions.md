**fig01_main_performance.** Seven methods on the regular expert-route and randomized OOD banks (100 episodes per bank). Bars are three-seed means and error bars are sample SD. LeWAM uses Best-of-K; BC and DAgger use deterministic inference. The upstream model may overlap route families.

**fig01b_ood_detail.** Random OOD detail from Figure 1, shown with a 0–28% scale. Bars are three-seed means; error bars are sample SD.

**fig02_modality_adaptation_ablation.** Fixed-budget DAgger strategies on regular and OOD banks. Bars show three-seed means and error bars sample SD. All use 17k downstream updates, 15k learner actions, and 3k expert queries per seed. Blind training durations differ, adaptation removal reallocates updates, and every method retains the adapted privileged teacher. Abrupt + Adapt. used two-rank rather than four-rank DDP. Three seeds provide limited precision.

**fig02a_four_metrics.** Fixed-budget DAgger strategies on regular and OOD banks. Bars show three-seed means and error bars sample SD. All use 17k downstream updates, 15k learner actions, and 3k expert queries per seed. Blind training durations differ, adaptation removal reallocates updates, and every method retains the adapted privileged teacher. Abrupt + Adapt. used two-rank rather than four-rank DDP. Three seeds provide limited precision. Official and object-only success are shown separately.

**fig02b_paired_training_differences.** Fixed-budget DAgger strategies on regular and OOD banks. Bars show three-seed means and error bars sample SD. All use 17k downstream updates, 15k learner actions, and 3k expert queries per seed. Blind training durations differ, adaptation removal reallocates updates, and every method retains the adapted privileged teacher. Abrupt + Adapt. used two-rank rather than four-rank DDP. Three seeds provide limited precision. Differences are calculated per matched seed before averaging; the zero line indicates no difference.

**fig03_dagger_ablation.** Offline versus DAgger training within deterministic imitation and curriculum LeWAM on the regular and OOD banks. Bars show three-seed means; error bars show sample SD. LeWAM strategies differ in blind training duration and use a privileged teacher.

**fig03b_dagger_four_metrics.** Offline versus DAgger training within deterministic imitation and curriculum LeWAM on the regular and OOD banks. Bars show three-seed means; error bars show sample SD. LeWAM strategies differ in blind training duration and use a privileged teacher. Official and object-only success are shown separately.

**fig04_inference_ablation.** Direct, Best-of-K and gradient inference for five LeWAM configurations on regular and OOD banks, with deterministic baselines in the latency panel. Bars are three-seed means and error bars sample SD. Hardware, timing scope, synchronization, and execution horizons are not fully matched; latency should not be interpreted as a controlled hardware comparison.

**fig04b_inference_tradeoff.** Regular-bank success and measured latency for deterministic DAgger and Abrupt − Adapt. at three LeWAM inference modes. Bars show three-seed means and errors sample SD. Timing scopes and execution horizons differ.

**fig05_failure_analysis.** Per-seed no-contact frequency, signed block progress, and official success conditional on contact. Regular and randomized OOD banks are separate. Bars are three-seed means; error bars are sample SD. Conditional success is computed within each seed before averaging.

**fig05d_contact_conditional.** Contact probability and official and object-only success conditional on contact, calculated from individual episodes within each of three seeds. Bars are means and errors sample SD; denominators are in the source table.

**fig05c_contact_initialization.** Earlier seed-42 randomized OOD diagnostic with 100 paired episodes. Contact initialization changes pusher placement and supplies real sensory history; it is not a touch-only intervention. These are single-seed results.

**fig07_fastlewm_preliminary.** Earlier Fast-LeWM experiments on the original overlapping evaluation bank, each from one training seed. The scratch CEM model has a different goal interface. CEM and learned action heads are different control protocols; no seed SD is available.

**app01_initially_unsolved.** Success restricted to the 64 initially object-unsolved regular-bank episodes per seed. Bars show three-seed means; errors show sample SD.

**app07_individual_seeds.** Individual training-seed results for the seven primary methods and four success metrics. Each bar is one seed evaluated on 100 episodes; seed data are not treated as independent episodes.

**app02_interaction_efficiency.** Regular success and recorded online data budgets. Three-seed means and sample SD where budgets vary. Deterministic DAgger and LeWAM use different action-label sequence lengths; LeWAM DAgger uses 25% fewer learner actions and expert queries than deterministic DAgger.

**app03_compute_efficiency.** Regular success and reported task GPU-hours are shown separately. Timing scopes are not harmonized; the historical DAgger seed-42 time is missing, and the two-GPU abrupt-adaptation student-optimization time is not combined with end-to-end task time. Do not interpret this as a controlled efficiency ranking.

**app04_extended_training.** Single-seed checkpoint measurements on regular and randomized OOD banks. Labels include downstream updates; LeWAM positions include 5k teacher updates. No results from different model lineages are connected.

**app05_teacher_qualification.** Privileged multimodal teacher and blind offline student on the same generated expert-route bank, seed 42, Best-of-K, 100 episodes. Original-native and instrumented qualification used a different RNG/batching protocol and are not pooled here.

**fig06_representation_learning.** Fixed blind-validation measurements and latent rank from saved checkpoints for three seeds. Solid curves are seed means and shading is sample SD at common logged updates, without interpolation. Gray boundaries mark the two possible student starting offsets. Training-stage vision masks differ across methods.

**fig06b_training_diagnostics.** Training and representation diagnostics: means and sample SD across three seeds at common logged updates. Training-stage masking differs; these are not blind-validation comparisons.

**fig06c_flow_diagnostics.** Additional logged diagnostics. Offline and learner validation are distinct datasets with blind current-state inputs. Curves and shading show three-seed means and sample SD at common recorded updates.

**app06_flow_baselines.** Earlier single-seed deterministic and flow-matching baselines on the generated expert-route bank. Curves connect saved checkpoints within model lineages. Training and interaction budgets differ; LeWAM uses Best-of-K and its total includes teacher adaptation.

**app08_fastlewm_action_budget.** Earlier single-seed randomized OOD diagnostic: cumulative success during 100 actions, with the original 50-action budget marked. This is separate from current three-seed results.

**app08_fastlewm_teacher_modality.** Earlier Fast-LeWM teacher sensory perturbations and offline candidate-change diagnostics. Closed-loop measurements use 10 episodes per condition; candidate-change rates use saved windows. These are distinct protocols and one training seed.

**fig05b_qualitative_trajectories.** Recorded Best-of-K trajectories from Prog. − Adapt., seed 123. The lowest episode ID satisfying each outcome predicate was selected on the indicated regular or OOD bank. Block poses are shown at the start, midpoint and end; outlines show goals, lines pusher paths, and red points contact events. One seed; these are not representative estimates.
