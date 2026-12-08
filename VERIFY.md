# Verification

Decision rung R4: 20,000 XSum training documents, 512 tokens, batch 192, shuffled epochs, 3 seeds. Arm A is the paper's setting, arm B the small initialisation.

## What survived

- **Quote style, Daily Mail side (arms A and B).** Resetting `'...'` as `"..."` lowers Daily Mail AUROC from 0.965 to 0.867 for arm A (9.9 pp, interval 8.6 to 11.1) and FPR95 from about 16% to about 54%. In a post-hoc natural control, Daily Mail articles with no speech marks in the input score 0.88 without any edit, close to swapped ones (0.87). Replicated on R3 (11.0 pp, post-hoc rung).
- **Quote style, BBC side (arm A only).** Of 806 quote-bearing BBC test articles reset with `'...'`, 53 to 63% are rejected, against 5% as released (pre-planned swap). In post-hoc follow-ups added after `PLAN.md`, placebo edits of the same size reach 11% (curly double quotes) and 21% (semicolons), so about 42 to 52 pp belong to the quote convention (28 pp if measured against deleting the marks, which gives 35%), and the summariser's output quality is unchanged on 300 of them.
- **Builder spaces are irrelevant**: -0.17 pp on R4, within -0.3 to +0.2 pp on every rung and arm.

## What died or changed

- **Optimizer coupling.** By the plan's rule it dies: B minus A is 0.0 pp on R4, where arm A reaches 0.966. The plan's "shrinks" sentence also applies literally (the interval contains 0); nothing is filed under either. The fuller picture: arm B wins by 3.6 to 5.2 pp with 1,200 documents, is erratic at batch 64 as data grow, and ties at batch 192.
- **Arm B on the BBC side.** A semicolon placebo does nearly as much as the swap (43% against 55%), so that claim is restricted to arm A.
- **Outlier exposure as a remedy.** It protects the Daily Mail AUROC (0.995 to 0.990) but not the BBC articles (42 to 94% rejected per seed). My earlier small run suggested it protected both, and with 1,200 documents (R0) it still does (5.0% of the BBC articles rejected before and after).

## Concrete examples

Arm A, seed 0 on R4; the threshold is 10.1642 and a lower score is rejected. Each line changes only the marks shown.

| Document | Change | Score before | Score after |
|---|---|---:|---:|
| XSum 40520319 | `"routes with greater demand"` to `'routes with greater demand'` | 10.2497 | 10.1576 |
| XSum 38323037 | `"gradual"` to `'gradual'` | 10.2244 | 10.0649 |
| XSum 34543002 | opening `"We've` to `'We've` | 10.2829 | 10.0223 |
| Daily Mail ...865c457d | `'excruciating'` to `"excruciating"` | 9.9501 | 10.2075 |
| Daily Mail ...244dc889 | one quoted sentence, `'` to `"` | 10.0303 | 10.1758 |

The three BBC articles are rejected after the swap under all three seeds. Full ids are in `results/quotes/summary.json` under `examples`.

## Checks I ran

- Every headline was recomputed from the score files with separate code that shares nothing with the two stats scripts. Point values agree to 4e-8 and intervals within Monte Carlo error.
- The quote edits were compared with the originals character by character: only quote characters change in the swaps and only spaces before full stops in the repair. Unchanged documents keep exactly the same score.
- No id is shared between training, calibration and test manifests. The row draws reproduce from the seed.
- The memory-lean detector subclass gives the same loss and gradient as the upstream class (identical on CPU). Optimizer, schedule, mean fitting, tokenisation and mask follow upstream.
- The placebo edits were built and scored twice with independent code and agree to the decimal, apart from the semicolon edit (21% and 19%, different rules for picking commas).
- Mahalanobis lands within 1.2 pp of the paper's figure, so data, encoder and evaluation line up.

## Limits

- 20,000 documents and batch 192, against 100,000 and 512 in the paper. Arm B's behaviour at batch 512 is unknown.
- Three seeds and one draw of training documents. The seed-only interval for the R4 gap is about 1.4 pp either way.
- R0 to R3 sample batches with replacement, which upstream does not. The R3epoch control shows that this cost arm B about 3 pp on R3.
- The rejection rate depends on a threshold from 500 calibration documents, hence "between a half and two thirds".
- One of the paper's four OOD sets. If only its CNN/DM column moved as it does here, the paper's mean FPR95 would go from about 5 to about 14, still well ahead of the next method (27.84). That is an extrapolation, not a measurement.
- The outlier-exposure contrast uses 3,000 C4 documents taken in stream order and half the batch, and was scored on the test-set variants rather than validation (a deviation from `PLAN.md`), so it is a pointer only and enters no verdict.
- The placebo edits, Daily Mail natural control, attention attribution, Pegasus-XSum summary check, intermediate quote rungs (R1 to R3) and ladder controls (`R3epoch`, `R3cpu`) were all added after `PLAN.md` was written; see `README.md` for the full list.
- The CNN and Daily Mail blocks of the test split are identified by row position and confirmed by a dateline cue, not by publisher metadata.
- The Daily Mail swap converts 11,167 marks (leaving 34 stray marks and 55 `s'` possessives inside quotes) and misreads rare nested single-in-single quotes; on the BBC round-trip check it restores 99.6% of true marks (10,168 of 10,210; 42 missed) and preserves all 5,082 internal apostrophes (and all 7,270 on Daily Mail).
