# Plan: do two AP-OOD effects survive at scale?

Frozen on 7 Dec 2026, 22:09 CET, before any run in this folder.

## Question

Two effects were measured for unsupervised AP-OOD (Hofmann, Huber, Lehner, Klotz, Hochreiter and Zellinger, ICLR 2026, arXiv 2602.06031; `ml-jku/ap-ood` at commit `50dd0ba`) on Pegasus-XSum encoder embeddings, with XSum as in-distribution data and `cnn_dailymail 1.0.0` test as OOD. Both were measured only in a reduced set-up (1,200 training documents, 192 tokens, batch 64), where the paper's configuration reaches 0.871 AUROC against 0.975 reported at 100,000 documents, 512 tokens and batch 512.

1. **Optimizer coupling.** `init_std=1/sqrt(D), beta=2` beat the paper's `init_std=1, beta=0.25` (both `lr=0.01`) by +4.6 pp. The loss depends on `(beta, w)` only through `beta*w`, so the two arms differ only in effective init scale `beta*init_std` (0.0625 against 0.25) and effective step `beta*lr` (0.02 against 0.0025).
2. **Quote style.** Frozen detectors ignored the `" ."` spaces that the HF builder inserts, but reacted to single against double speech quotes: BBC articles reset with single quotes were falsely rejected two to three times as often.

Do these hold as the set-up moves towards upstream?

## Scale plan

Same evaluation documents on every rung: XSum test (n=1,000), plus CNN (n=300) and Daily Mail (n=700) sampled uniformly inside the publisher blocks of `cnn_dailymail 1.0.0` test. Mixture AUROC = 0.0951 x CNN + 0.9049 x Daily Mail. A separate XSum validation sample (n=500) fixes the 5% rejection threshold. Anything exploratory is scored on validation documents only; test is scored only for the arms fixed below.

| Rung | Train docs | Tokens | Batch | Purpose |
|---|---:|---:|---:|---|
| R0 | 1,200 | 192 | 64 | anchor, should land near 0.87 and 0.92 |
| R1 | 1,200 | 512 | 64 | length alone |
| R2 | 5,000 | 512 | 64 | more data |
| R3 | 20,000 | 512 | 64 | most data (10,000 if encoding 20,000 takes over 75 minutes) |
| R4 | as R3 | 512 | largest that fits 5 GB, target 256 | batch, with the upstream fit loop |

Arms, each with the upstream `APOOD` class (256 heads, 4 queries), AdamW without weight decay, cosine schedule, 1,000 steps, 3 seeds:
A. paper: `init_std=1, beta=0.25, lr=0.01`.
B. small init: `init_std=1/sqrt(D), beta=2, lr=0.01`.
C. step only: `init_std=1, beta=0.25, lr=0.08` (matches B's effective step, not its init).
Reference: mean-pooled Mahalanobis.

Order if time runs short: R0, R3, R4 for arms A and B first, then R1 and R2, then arm C. The decision rung is R4, or R3 if R4 cannot finish.

Quote test on the frozen A and B detectors of R0 and the decision rung: XSum `"..."` to `'...'`, Daily Mail `'...'` to `"..."`, and the builder-space repair of CNN/DM. Contractions and possessives stay untouched, and only changed documents are embedded again.

Only after all of the above: a map over `(beta*init_std, beta*lr)` on validation, a beta-free parameterisation with a data-scaled init, and AP-OOD-OE with C4 as the contrast for the quote test.

## Kill and ship criteria

Primary metric: mixture AUROC on raw text. Intervals resample documents and seeds.

Coupling, B minus A on the decision rung:
- **Survives:** at least +1.0 pp with the 95% interval above 0.
- **Shrinks:** between +0.3 and +1.0 pp, or an interval that touches 0. I report the trend and file nothing.
- **Dies:** below +0.3 pp.
- If arm A stays below 0.95 on the decision rung, the paper's regime was not reached and I claim only the trend across rungs.

Quotes, arm A on the decision rung:
- **Survives:** false rejection of the changed XSum documents rises by at least 5 pp at the fixed threshold, or Daily Mail AUROC falls by at least 2 pp, with the interval excluding 0.
- **Dies:** both below 2 pp and 1 pp, or both intervals include 0.
- The builder spaces start to matter if raw minus repaired mixture AUROC is at least +1.0 pp with the interval above 0.

A public issue is worth filing only if the coupling survives with arm A at 0.95 or more, or the quote effect survives. Otherwise I close the project with the negative result written up.

## Limits fixed in advance

A 24 GiB laptop: one heavy job at a time, at most 5 GB per process, 3 CPU threads. Batch 512 and 100,000 documents are out of reach, so the top rung is still a fifth of upstream's data and half its batch. Compute stops at 03:30 CET on 8 Dec.

Changed after the freeze, on 8 Dec 2026: only the author list in the first paragraph, which I had cited wrongly.
