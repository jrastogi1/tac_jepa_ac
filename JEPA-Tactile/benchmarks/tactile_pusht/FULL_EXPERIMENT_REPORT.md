# Tactile Push-T Benchmark: Full Experimental Results Report

> **Scope:** Consolidated end-to-end report covering all six experimental campaigns of the Tactile Push-T benchmark (one primary training seed `42` with episode-level paired bootstrap confidence intervals and Holm-adjusted exact tests):
> 1. **Stage 1 — Multimodal Teacher & Pilot Cross-Modal Distillation** ([RESULTS.md](RESULTS.md))
> 2. **Stage 2 — Targeted Follow-Ups: Replanning, Contact Init, Checkpoints, Teacher Ablations & 21k Continuation** ([FOLLOWUP_RESULTS.md](FOLLOWUP_RESULTS.md) · [`followup/REPORT.md`](../../runs/tactile-pusht/followup/REPORT.md))
> 3. **Stage 3 — Fair Baselines: Scratch JEPA + Visual Adapter & Behavioral Cloning** ([`baseline-comparison/REPORT.md`](../../runs/tactile-pusht/baseline-comparison/REPORT.md))
> 4. **Stage 4 — Zero-Shot Generalization Stress Tests** ([`generalization/REPORT.md`](../../runs/tactile-pusht/generalization/REPORT.md))
> 5. **Stage 5 — Proprioceptive Pusher-Cost Optimization & Analytical Shortcut Diagnostics** ([`planning-pilot/REPORT.md`](../../runs/tactile-pusht/planning-pilot/REPORT.md) · [`planning-expanded/REPORT.md`](../../runs/tactile-pusht/planning-expanded/REPORT.md))
> 6. **Stage 6 — BC-Explicit & Hybrid BC-Analytical Refinement on a Fresh 100-Episode Held-Out Bank** ([`fair-bc-variants/REPORT.md`](../../runs/tactile-pusht/fair-bc-variants/REPORT.md))

---

## Executive Summary & Headline Findings

1. **Online vision removal causes a large control gap:** On shared held-out evaluation banks, vision-enabled **Fast-LeWM** (`91%–94%`) and the jointly adapted **multimodal teacher** (`89%–98%`) solve Push-T reliably, whereas blind JEPA students distilled from that teacher (`curriculum`, `abrupt`, `fixed`) achieve **`16%–26%`** on 100-episode held-out banks (`30%–40%` on validation) under the original latent objective.
2. **Progressive masking does not reliably outperform abrupt removal:** Across paired 100-episode held-out banks, `curriculum-12k` (`20%–21%`) and `abrupt-12k` (`20%–30%`) are statistically indistinguishable (`+0.0 pp` on [`followup/REPORT.md`](../../runs/tactile-pusht/followup/REPORT.md), 95% CI `-10.0` to `+10.0`; `-9 pp` on pilot test, CI `-19` to `+1`). Extending blind training to `21,000` updates raises offline effective rank (`13.00 → 23.89` for `curriculum`, `11.07 → 20.31` for `abrupt`) and lowers prediction/alignment MSE, yet does not improve blind control (`24%` / `19%` on locked final; validation dropped `40% → 26%` and `30% → 24%`).
3. **Why blind distillation hits a ceiling:**
   - **Teacher modality collapse onto vision:** In Experiment 5, the teacher's multimodal residual is only **`1.90%`** (median norm ratio) of the visual embedding. Zeroing or shuffling tactile, proprioceptive, and action inputs leaves teacher success at **`90%–100%`** (`0.0%` candidate ranking flips), while removing vision collapses teacher success to **`0%`** (`82.5%–87.5%` ranking flips).
   - **Scratch JEPA fails completely:** Training blind from scratch (`drop=1.0`, `SIGReg`) collapses representation rank (`effective_rank = 1` at `12k`) and yields **`1%–2%`** final success even with a visual goal adapter.
   - **Free-space localization & contact history:** Starting in contact with 8-step sensory history boosts blind success to **`52%`** (`curriculum`) and **`44%`** (`abrupt`), whereas discarding the 7 prior steps (`contact-only`) drops performance by **`14–16 pp`**.
4. **Original blind JEPA underperforms plain Behavioral Cloning (BC):** A lightweight BC policy (`0.115 GPUh`, `~2.4–11 ms/ep`) reaches **`27%–37%`** on 100-episode held-out banks (`42%` validation at `execute=10`), outperforming unrefined blind JEPA (`16%–26%`) across standard evaluation and zero-shot OOD sweeps (`novel goals`, `disturbances`, `changed physics`, `goal switching`) at **`~60×` lower training cost**.
5. **Pusher-target refinement closes much of the conversion gap—and exposes the analytical baseline:** Adding explicit target pusher coordinates to CEM lifts `curriculum-12k` from `40% → 54%` (val) and `26% → 50%` (fresh held-out `n=100`), mainly by eliminating terminal pusher error (`79.81 → 7.82`). However:
   - An analytical **`pusher-only` CEM** baseline (zero JEPA model, exact kinematic PD model) achieves **`46%` (val) / `43%` (fresh held-out)**—because `31%–32%` of objects already satisfy the object-only threshold at start and target pusher position handles conversion (`jepa-curriculum-12k − pusher-only = +7.0 pp`, 95% CI `-3.0` to `+17.0`).
   - Applying that same analytical pusher refinement to BC proposals (**`original-hybrid-e25-w10`** and **`explicit-hybrid-e25-w3`**) achieves the **highest blind held-out performance overall (`56%` and `55%` on `n=100`, `0.030 s/ep`, `0.090–0.115 GPUh`)**—and exact quadratic refinement matches CEM at **`0.004 s/ep`**.

---

## Master Comparison on Fresh Held-Out Evaluation (`n = 100`, Stage 6)

The cleanest side-by-side comparison across all controller families on the same locked, source-disjoint `100`-episode bank ([`fair-bc-variants/REPORT.md`](../../runs/tactile-pusht/fair-bc-variants/REPORT.md)):

| Controller | Family | Training GPUh | Inference s / ep | Official Success (`n=100`) | Object-Only Success (`n=100`) | Initially Unsolved (`n=69`) Official / Obj | Mean Block Err | Mean Pusher Err |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`original-hybrid-e25-w10`** | BC + Analytical CEM | `0.115` | `0.030` | **`56%`** | **`64%`** | **`45%` / `48%`** | `33.58` | `0.82` |
| **`explicit-hybrid-e25-w3`** | BC-Explicit + Analytical CEM | `0.090` | `0.030` | **`55%`** | `61%` | `41%` / `43%` | **`32.25`** | `2.34` |
| **`jepa-curriculum-12k`** (`w=1`) | Distilled JEPA + Pusher CEM | `6.927` | `0.312` | **`50%`** | **`64%`** | `42%` / **`49%`** | `40.13` | `7.82` |
| **`jepa-curriculum-21k`** (`20/20, w=1`) | Distilled JEPA 21k + Pusher CEM | `11.852` | `0.469` | `45%` | `60%` | `35%` / `42%` | `51.06` | `55.45` |
| **`pusher-only`** | Analytical PD CEM (No JEPA) | `0` | `0.027` | `43%` | `58%` | `35%` / `39%` | `42.79` | `0.55` |
| **`direct-goal`** | Analytical PD Direct | `0` | `0.009` | `43%` | `56%` | `35%` / `39%` | `36.65` | `0.00` |
| **`jepa-abrupt-12k`** (`w=3`) | Distilled JEPA + Pusher CEM | `3.931` | `0.311` | `42%` | `58%` | `32%` / `39%` | `42.18` | `4.39` |
| **`explicit-e10`** | BC-Explicit (`E=10`) | `0.090` | `0.011` | `42%` | `61%` | `32%` / `43%` | `38.92` | `36.00` |
| **`explicit-e25`** | BC-Explicit (`E=25`) | `0.090` | `0.004` | `41%` | `59%` | `32%` / `41%` | `43.34` | `47.00` |
| **`straight-line`** | Analytical PD Linear | `0` | `0.009` | `39%` | `57%` | `30%` / `38%` | `40.67` | `0.00` |
| **`original-e10`** | Original BC (`E=10`) | `0.115` | `0.011` | `37%` | `64%` | `30%` / `48%` | `41.99` | `41.66` |
| **`original-e25`** | Original BC (`E=25`) | `0.115` | `0.004` | `36%` | `62%` | `32%` / `45%` | `44.38` | `53.20` |
| **`jepa-original`** (`curriculum-12k, w=0`) | Original Blind JEPA (`25/25`) | `6.927` | `0.302` | **`26%`** | `55%` | `25%` / `36%` | `43.89` | `79.81` |
| **`no-action`** | Stationary PD Baseline | `0` | `0.009` | `0%` | `31%` | `0%` / `0%` | `39.85` | `138.26` |

*(For reference, on separate 100-episode standard/nominal banks, visual **`fast-lewm`** achieves **`91%`** and multimodal **`teacher`** achieves **`89%–92%`**; **`scratch-self`** and **`scratch-adapter`** achieve **`2%`** and **`1%`**.)*

---

## Stage 1 — Environment, Teacher Qualification & Pilot Distillation

Details in [RESULTS.md](RESULTS.md) and [config.json](config.json):
- **Dataset & sensing:** `swm/PushT-v1` (stable-worldmodel `0.0.6`, Fast-LeWM `192`-d latent) instrumented with a passive 32-taxel circular ring on the kinematic pusher (normal impulse, tangential impulse, contact occupancy). Disjoint expert splits: `500` train (`62,510` obs), `100` validation (`12,554` obs), `150` test (`19,167` obs), excluding the `50` official evaluation episodes. Replay fidelity verified across `2,299,366` transitions (`p99` pusher error `~0.000030` units).
- **Teacher (`4.80 GPUh` total = `1.50` adapt + `3.30` joint):** Preserved **`98%` (`49/50`)** official closed-loop success (matching uninstrumented Fast-LeWM's `49/50`), with best dense validation MSE `0.01793` and effective rank `68.9`.
- **One-seed blind student pilot (`12,000` updates, `execute=25`, MSE-selected `best.pt`):**
  - **`curriculum-42`** (`best.pt` @ `10,500`, `6.93 GPUh`): **`40%` (`20/50`)** validation, **`21%` (`21/100`)** test (`eff. rank = 11.7`).
  - **`abrupt-42`** (`best.pt` @ `9,250`, `3.93 GPUh`): **`14%` (`7/50`)** validation, **`30%` (`30/100`)** test (`eff. rank = 9.3`). Paired test diff `curriculum − abrupt = −9 pp` (95% CI `-19` to `+1 pp`).
  - **`fixed-42`** (`drop=0.67`, `best.pt` @ `10,250`, `6.81 GPUh`): **`32%` (`16/50`)** validation, **`25%` (`25/100`)** test (`eff. rank = 10.14`).
  - **`scratch-42`** (`drop=1.0`, `--goal self` + `SIGReg`, `6.71 GPUh`): `best.pt` collapsed at step `250` (`latent_var = 1.93e-6`), scoring **`6%` (`3/50`)** validation and **`4%` (`4/100`)** test.

---

## Stage 2 — Targeted Follow-Ups (Experiments 1–6)

Full details for Experiments 1–5 are in [FOLLOWUP_RESULTS.md](FOLLOWUP_RESULTS.md) and full Experiment 6 / paired final tables are in [`followup/REPORT.md`](../../runs/tactile-pusht/followup/REPORT.md). All used paired per-episode CEM seeds (`42 + episode_id`):

1. **Experiment 1 — Replanning frequency (`execute ∈ {25, 10, 5, 1}`, 50 val eps):**
   - `curriculum`: **`38%` (`25`)** → `10%` (`10`) → `12%` (`5`) → `14%` (`1`). Combined error more than doubled (`64.29 → 132.72`) as `no_contact` (`6 → 12`) and `block_goal_without_pusher` (`13 → 20`) surged.
   - `abrupt`: **`22%` (`25`)** → `8%` (`10`) → `10%` (`5`) → `8%` (`1`) (`combined error 81.38 → 143.47`).
2. **Experiment 2 — Contact initialization & sensory history (50 val eps/bank):**
   - Starting at contact + 8-step history raised blind success from `38% → 52%` (`curriculum`) and `22% → 44%` (`abrupt`) (`teacher = 90%–96%` across all banks).
   - Stripping the 7 preceding frames at identical contact starts (`contact-only`) dropped `curriculum` to `36%` (`-16.0 pp`, CI `+2.0` to `+30.0`) and `abrupt` to `30%` (`-14.0 pp`, CI `-2.0` to `+30.0`).
3. **Experiment 3 — Checkpoint selection mismatch (`best.pt` vs. `latest.pt`):**
   - `latest.pt` (`12,000`) beat MSE-selected `best.pt` for both students: `curriculum` `38% → 40%` (`+2.0 pp`), `abrupt` `22% → 30%` (`+8.0 pp`), despite slightly higher validation prediction MSE (`0.4155 vs 0.4015`; `0.4013 vs 0.3770`).
4. **Experiment 4 — Shared 50-episode validation bank:**
   - `vision`: **`94%` (`47/50`)** | `teacher`: **`92%` (`46/50`)** | `curriculum-12k`: `40%` (`20/50`) | `abrupt-12k`: `30%` (`15/50`).
5. **Experiment 5 — Teacher modality utilization (10 closed-loop eps + 128 offline windows):**
   - **Closed-loop:** Removing or donor-shuffling `tactile`, `proprio`, `both`, or `past_action` left teacher success at **`90%–100%`** (`9/10–10/10`); removing `vision` collapsed success to **`0%` (`0/10`)**.
   - **Offline:** Median residual / visual norm = **`0.0190`**. Non-visual ablations changed **`0.0%`** of top-8 candidate actions (`cos >= 0.9999`), whereas removing vision flipped **`87.5%`** (contact) / **`82.5%`** (no contact).
6. **Experiment 6 — Extended blind training (`12k → 21k`, cached teacher targets after `16,250`) & 100-ep fresh final bank:**
   - Offline effective rank (256 validation windows) climbed monotonically (`curriculum`: `13.00 → 23.89`; `abrupt`: `11.07 → 20.31`), validation MSE improved (`0.4155 → 0.3731` and `0.4013 → 0.3667`), and alignment dropped (`~0.90 → ~0.81–0.83`).
   - Closed-loop 50-episode validation *fell* (`curriculum`: `40% → 30% @15k → 30% @18k → 26% @21k`; `abrupt`: `30% → 20% → 10% → 24%`).
   - **Locked 100-episode fresh final bank:** `curriculum-12k = 20%`, `curriculum-21k = 24%`, `abrupt-12k = 20%`, `abrupt-21k = 19%`. Paired differences all spanned zero: `curriculum-21k − curriculum-12k = +4.0 pp` (`-5` to `+13`), `abrupt-21k − abrupt-12k = -1.0 pp` (`-11` to `+9`), `curriculum-21k − abrupt-21k = +5.0 pp` (`-6` to `+16`).
   - Target caching accelerated `12k → 21k` optimization from `1.49–1.50` to `3.57–3.65` updates/s (`~0.296–0.301 s/step`).

---

## Stage 3 — Fair Baselines: Scratch JEPA & Behavioral Cloning

From [`baseline-comparison/REPORT.md`](../../runs/tactile-pusht/baseline-comparison/REPORT.md) (`12k` global batch `64` on 2× RTX A4000s):
- **Scratch JEPA fails at `12k` too:** Although `SIGReg` expanded latent variance from `1.93e-6` (step `250`) to `1.82` (step `12k`), effective rank collapsed to **`1`**, scoring `2%` val / `4%` historical / `2%` final (`scratch-self`). Adding a `5.7 s` visual goal adapter (`scratch-adapter`) yielded `8%` val / `7%` historical / **`1%` final** (`-1 pp` vs. `scratch-self`, CI `-5` to `+2`). Distilled students beat `scratch-adapter` by **`+15` to `+19 pp`** (`p`-CIs all positive).
- **Behavioral Cloning (`0.115 GPUh`, `~2.3–2.4 ms/call`):**
  - Execution-interval sweep (val): `8%` (`E=1`), `28%` (`E=5`), **`42%` (`E=10`, `bc-selected`)**, `34%` (`E=25`). Reached `32%` (val) by step `4,000` (`0.0386 GPUh`, `~160×` less compute than `curriculum-42`).
  - Locked 100-episode final bank: `bc-selected` (`28%`), `bc-12k-matched` (`27%`), outperforming `curriculum` (`20%`, `-8 pp`), `abrupt` (`20%`, `-8 pp`), and `fixed` (`16%`, `-12 pp`, CI `-23` to `-1`) at `~75×` lower inference latency.

---

## Stage 4 — Zero-Shot Generalization Stress Tests

Across 100-episode evaluations in [`generalization/REPORT.md`](../../runs/tactile-pusht/generalization/REPORT.md) (`Aggregates` = equal-weight condition means; disturbances = moderate severity):

| Controller | Nominal | Novel Goals | Long Horizon (`50/75/100`) | Disturbances | Changed Physics | Goal Switching |
|---|---:|---:|---:|---:|---:|---:|
| **`fast-lewm`** (visual) | `91.0%` | `87.3%` | `19.7%` | `76.5%` | `90.5%` | `71.5%` |
| **`teacher`** (multimodal) | `92.0%` | `86.3%` | `16.3%` | `74.0%` | `90.3%` | `70.0%` |
| **`bc-12k-10`** | **`41.0%`** | **`36.3%`** | `0.7%` | **`24.5%`** | **`37.2%`** | **`10.5%`** |
| **`bc-12k-25`** | `32.0%` | `28.0%` | `2.3%` | `19.0%` | `30.7%` | `8.5%` |
| **`curriculum-12k`** | `23.0%` | `22.7%` | **`3.3%`** | `16.8%` | `21.2%` | `4.5%` |
| **`curriculum-21k`** | `26.0%` | `20.3%` | `2.3%` | `15.0%` | `21.5%` | `3.0%` |
| **`abrupt-12k`** | `18.0%` | `20.0%` | `2.7%` | `12.2%` | `16.2%` | `3.0%` |
| **`abrupt-21k`** | `13.0%` | `20.0%` | **`3.3%`** | `8.5%` | `12.0%` | `6.0%` |

- Across every OOD regime except extreme 50–100 step horizons (where all blind policies collapse to `0%–6%`), `bc-12k-10` led `curriculum-12k` (differences `-18` to `-2 pp` on novel goals, disturbances, physics shifts, and goal switching). Notice that under `mass` / `inertia` variations (`0.8× / 1.2×`), all controllers stayed essentially invariant relative to `nominal`, whereas `contact-40` disturbances collapsed `curriculum-12k` (`8%`) and `abrupt-12k` (`9%`) while `bc-12k-10` retained `26%` (`fast-lewm` / `teacher`: `90% / 88%`).

---

## Stage 5 — Proprioceptive Pusher-Cost Optimization & Shortcut Audit

From [`planning-pilot/REPORT.md`](../../runs/tactile-pusht/planning-pilot/REPORT.md) and [`planning-expanded/REPORT.md`](../../runs/tactile-pusht/planning-expanded/REPORT.md) (`50` validation episodes, exact kinematic PD model verified to `8.01e-06` mean / `5.83e-05` max terminal error at horizon 25):
- **Validation sweep gains from adding explicit target pusher distance (`w > 0`):**
  - `curriculum-12k` (`25/25, w=1`): `40% →` **`54%`** (`+14.0 pp`, CI `+2.0` to `+26.0`, `p=0.0654`), pusher error `53.22 → 6.91`, object-only conversion `65% → 82%`.
  - `curriculum-21k` (`20/20, w=1`): `26% →` **`46%`** (`+20.0 pp`, CI `+4.0` to `+36.0`, `p=0.0309`).
  - `abrupt-12k` (`25/25, w=3`): `30% →` **`46%`** (`+16.0 pp`, CI `+2.0` to `+30.0`, `p=0.0574`).
- **Why analytical controls match most of this gain:**
  - `16/50` (`32%`) validation episodes already satisfy the object-only criterion at reset (`no-action` gets `32%` object-only, `0%` official). Moving the pusher directly to the target handles those cases (`direct-goal = 32%`, `straight-line = 34%`, `pusher-only CEM = 46%`).
  - On the `34` *initially unsolved* episodes, `Optimized curriculum-12k` achieved **`50%` official (`100%` conversion)** vs. `41%` for `pusher-only` and `bc-12k-10`. Across all 50 episodes, `Optimized curriculum-12k − pusher-only = +8.0 pp` (`95%` CI `-10.0` to `+26.0`, `12` wins / `8` losses, `p=0.503`).

---

## Stage 6 — Fair BC Variants & Hybrid BC + Analytical Refinement

To give BC the same explicit target-pusher access and test analytical refinement on BC proposals, [`fair-bc-variants/REPORT.md`](../../runs/tactile-pusht/fair-bc-variants/REPORT.md) trained **`BC-Explicit`** (`12k` updates, `0.090 GPUh`, adding normalized target pusher `x, y`) and evaluated `original-hybrid` / `explicit-hybrid` (initializing CEM around the BC trajectory proposal with pusher terminal penalty) on both the 50-ep validation bank and a fresh 100-ep held-out bank (`31/100` already object-solved at start, `69/100` initially unsolved):

- **Validation (`n=50`):** Adding explicit goal coordinates edged `BC` from `42% → 44%` (`E=10`) and `34% → 38%` (`E=25`). Adding pusher refinement at `E=25` lifted `original-hybrid-e25-w10` to **`54%`** and `explicit-hybrid-e25-w3` to **`58%`**. Exact rank-one quadratic refinement (`explicit-hybrid-exact`) achieved the same **`58%`** at **`0.004 s/ep`** (vs. `0.030 s/ep` CEM).
- **Fresh held-out (`n=100`) paired tests (Holm-adjusted):**
  - `original-hybrid-e25-w10` (**`56%`**) − `original-e10` (`37%`): **`+19.0 pp`** (95% CI `+10.0` to `+28.0`, `21` wins / `2` losses, **`Holm p = 0.000859`**)
  - `original-hybrid-e25-w10` (**`56%`**) − `original-e25` (`36%`): **`+20.0 pp`** (95% CI `+10.0` to `+30.0`, `24` wins / `4` losses, **`Holm p = 0.00216`**)
  - `explicit-hybrid-e25-w3` (**`55%`**) − `explicit-e25` (`41%`): **`+14.0 pp`** (95% CI `+6.0` to `+22.0`, `16` wins / `2` losses, **`Holm p = 0.0144`**)
  - `explicit-hybrid-e25-w3` (`55%`) − `pusher-only` (`43%`): **`+12.0 pp`** (95% CI `+1.0` to `+23.0`, `22` wins / `10` losses, `Holm p = 0.451`)
  - `jepa-curriculum-12k` (`50%`) − `original-hybrid-e25-w10` (`56%`): **`-6.0 pp`** (95% CI `-16.0` to `+4.0`, `10` wins / `16` losses)
  - `jepa-curriculum-12k` (`50%`) − `explicit-hybrid-e25-w3` (`55%`): **`-5.0 pp`** (95% CI `-15.0` to `+5.0`, `11` wins / `16` losses)
  - `jepa-curriculum-12k` (`50%`) − `pusher-only` (`43%`): **`+7.0 pp`** (95% CI `-3.0` to `+17.0`, `17` wins / `10` losses)

---

## Overall Conclusion & Provenance

Across the entire experimental suite (`500` multimodal demonstrations, `seed=42`), **cross-modal JEPA distillation to blind tactile-proprioceptive control does not outperform a simple Behavior Cloning baseline**, even after curriculum scheduling, `21,000`-step continuation, replanning tuning, checkpoint re-selection, or pusher-cost CEM optimization. When both policy families are given identical target-pusher refinement on a fresh 100-episode held-out bank, **hybrid BC (`55%–56%`) matches or slightly leads optimized blind JEPA (`42%–50%`) while training `~60–75×` faster (`0.090–0.115 GPUh` vs. `3.93–6.93 GPUh`) and executing `~10×` faster with CEM (`0.030 s/ep`) or `~75×` faster with exact quadratic control (`0.004 s/ep`)**. Closing the remaining `~35–40 pp` gap to online visual control (`89%–94%`) appears to require preventing teacher modality collapse onto pixels (Experiment 5) and improving blind free-space object localization / contact recovery (Experiment 2).

### Artifact Index
- Pilot writeup: [`benchmarks/tactile_pusht/RESULTS.md`](RESULTS.md)
- Follow-ups 1–5 writeup: [`benchmarks/tactile_pusht/FOLLOWUP_RESULTS.md`](FOLLOWUP_RESULTS.md)
- Follow-up 6 & paired final bank: [`runs/tactile-pusht/followup/REPORT.md`](../../runs/tactile-pusht/followup/REPORT.md)
- Fair baselines (Scratch JEPA & BC): [`runs/tactile-pusht/baseline-comparison/REPORT.md`](../../runs/tactile-pusht/baseline-comparison/REPORT.md)
- Zero-shot generalization: [`runs/tactile-pusht/generalization/REPORT.md`](../../runs/tactile-pusht/generalization/REPORT.md)
- Planning pilot & expanded pusher audit: [`runs/tactile-pusht/planning-pilot/REPORT.md`](../../runs/tactile-pusht/planning-pilot/REPORT.md) · [`runs/tactile-pusht/planning-expanded/REPORT.md`](../../runs/tactile-pusht/planning-expanded/REPORT.md)
- Fair BC variants & hybrid control: [`runs/tactile-pusht/fair-bc-variants/REPORT.md`](../../runs/tactile-pusht/fair-bc-variants/REPORT.md)
