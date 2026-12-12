# Results summary

## Paired episode intervals

On the 100 generated expert windows, LeWAM Gradient increased official success from 38% to 57% versus Direct (+19 pp, 95% CI 8 to 30). It reached 57% compared with 17% for BC-Flow 17k (+40 pp, 29 to 51) and 39% for DAgger-Flow 17k (+18 pp, 6 to 30). The same student checkpoint was used for all LeWAM inference modes. Comparisons use pointwise paired episode bootstrap intervals.

On random OOD starts, Best-of-K reached 11% compared with 4% for Standard BC 12k (+7 pp, 1 to 14). Initial contact raised official success for LeWAM Direct (+10 pp, 2 to 18) and Gradient (+12 pp, 5 to 20). The intervention changed the start position and observation history together.

## Observed effects

Gradient reached 57% compared with 48% for Standard BC 17k (+9 pp, −3 to 21) and 52% for Best-of-K (+5 pp, −5 to 15). Both intervals include zero. Mean final block translation error was 28.1% lower than for Standard BC 17k. Figure 4's supplementary CSV contains paired error intervals.

Fast-LeWM curriculum policies exceeded abrupt masking by 13 pp and 6 pp at encoder budgets of 12k and 21k on the original overlapping bank. These comparisons are specific to Fast-LeWM.

## Negative results

At 100 actions, random OOD official success remained at or below 12%. Extending from 50 to 100 actions added at most 2 pp in official success. Gradient planning was 12 pp below Direct on the original final bank. Direct reached 38% compared with Standard BC 17k at 48% on generated windows.

## Open questions

Training-seed robustness, independence from demonstration route families, and the contribution of progressive masking specifically in LeWAM remain open. The observed effects of contact initialization combine multiple changes. A comparison between controller-specific contact effects would require a direct interaction contrast.

## Extended matched budget

At 26k downstream updates, LeWAM Best-of-K achieved 49% official success. LeWAM Direct and Gradient each achieved 46%, DAgger-Flow achieved 45%, Standard BC achieved 38%, and BC-Flow achieved 14% on the same generated bank. These are observed rates.
