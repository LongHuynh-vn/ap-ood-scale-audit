# AP-OOD at scale: two effects from a small set-up, retested

This is a follow-up on AP-OOD (Hofmann, Huber, Lehner, Klotz, Hochreiter and Zellinger, ICLR 2026, arXiv 2602.06031; code `ml-jku/ap-ood` at commit `50dd0ba`). Unsupervised AP-OOD scores a document by attention pooling over frozen token embeddings. In the paper's summarisation benchmark the encoder is `google/pegasus-xsum`, XSum (BBC news) is the in-distribution data, and `cnn_dailymail 1.0.0` test (9.5% CNN, 90.5% Daily Mail) is one of four OOD sets.

In an earlier small run (1,200 training documents, 192 tokens, batch 64) I had seen two effects. Here I check whether they hold closer to the paper's set-up (100,000 documents, 512 tokens, batch 512). The plan and its criteria (`PLAN.md`) were written locally on 7 Dec 2026 before any run in this folder; its pre-run timestamp is not in public git history (the only post-freeze edit is the author list noted at the end of `PLAN.md`). What I verified and which limits remain is in `VERIFY.md`.

## Short answer

1. **The optimizer effect does not carry to scale.** A small initialisation (`init_std=1/sqrt(D), beta=2`) beats the paper's setting (`init_std=1, beta=0.25`) by 3.6 to 5.2 pp AUROC when only 1,200 training documents are available. With 20,000 documents it is erratic at batch 64 and ties at batch 192 (0.966 against 0.966). There is nothing to report upstream.
2. **The quote-style effect holds and grows.** With 20,000 training documents the paper's setting detects Daily Mail largely through its single speech quotes. Resetting `'...'` as `"..."` in Daily Mail, and nothing else, lowers AUROC from 0.965 to 0.867 and raises FPR95 from about 16% to about 54%. Resetting `"..."` as `'...'` in the 806 quote-bearing BBC test articles makes the detector reject 53% to 63% of them, depending on how the 5% threshold is set (about 5% before). Across all 1,000 BBC test articles it rejects 45% to 54%, against 5% to 7% before, while the summariser writes summaries of unchanged quality.
3. **The spaces that the Hugging Face builder inserts before full stops do not matter**, at 192 or at 512 tokens (0.2 pp).

To keep the size honest in both directions: after the swap AP-OOD is still far ahead of mean-pooled Mahalanobis on Daily Mail (0.867 against 0.624), CNN is detected at 0.995 either way, and the effect concerns one of the paper's four OOD sets.

## Results

Metric: mixture AUROC = 0.0951 x AUROC(XSum against CNN) + 0.9049 x AUROC(XSum against Daily Mail), on 1,000 XSum test, 300 CNN and 700 Daily Mail documents, mean of 3 seeds. All arms use the upstream `APOOD` class with 256 heads and 4 queries, AdamW without weight decay, a cosine schedule and 1,000 steps.

### Optimizer ladder

Arm A is the paper's setting. Arm B is the small initialisation. Arm C keeps the paper's initialisation and raises the learning rate to 0.08, which matches arm B's effective step `beta*lr`.

| Rung | Train docs | Tokens | Batch | Sampler | A | B | C | B minus A |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| R0 | 1,200 | 192 | 64 | with replacement | 0.877 | 0.929 | 0.922 | +5.2 pp |
| R1 | 1,200 | 512 | 64 | with replacement | 0.928 | 0.964 | 0.956 | +3.6 pp |
| R2 | 5,000 | 512 | 64 | with replacement | 0.957 | 0.948 | 0.946 | -0.9 pp |
| R3 | 20,000 | 512 | 64 | with replacement | 0.963 | 0.895 | 0.916 | -6.8 pp |
| R3epoch (control) | 20,000 | 512 | 64 | shuffled epochs | 0.966 | 0.927 | | -3.9 pp |
| R4 (decision rung) | 20,000 | 512 | 192 | shuffled epochs | 0.966 | 0.966 | 0.965 | 0.0 pp |

- On R4 the interval for B minus A is -0.99 to +0.93 pp when documents and seeds are resampled, and -1.40 to +1.39 pp from the three seeds alone. So a difference of about 1 pp either way is not excluded, but an advantage of the size seen at 1,200 documents is.
- Arm C follows arm B on every rung. So the effective step drives most of both the gain on little data and the damage at batch 64; the initialisation adds about 0.7 pp of the gain on R0 and about 2 pp of the damage on R3.
- The map over `(beta*init_std, beta*lr)` and the beta-free parameterisation that the plan lists as extras were not run.
- Between R3 and R4, arm B gains about 3 pp from the sampler and about 4 pp from the batch size. Arm A is flat across both. The paper uses batch 512, which I could not run.
- The paper reports 0.975 AUROC for its setting and 0.690 for Mahalanobis on CNN/DM. I get 0.966 and 0.678 with a fifth of the data.

### Quote test on the decision rung, arm A

The detectors are frozen. Only the text changes, and only documents whose first 512 tokens change are embedded again.

| Edit to the speech marks of 806 BBC test articles | Rejected at the 5% threshold |
|---|---:|
| As released | 4.7% |
| `"` as curly double quotes | 11.2% |
| A comma turned into a semicolon for each mark (placebo of the same size) | 21.2% |
| Marks deleted | 34.7% |
| `"` as `'` (the house-style swap) | 62.8% |
| `"` as curly single quotes | 79.2% |

- The threshold comes from 500 XSum validation documents and rejects 6.7% of unmodified test documents. With a threshold that rejects exactly 5% of them the swap gives 53% on the 806 quote-bearing articles (45% across all 1,000). Resampling documents, seeds and the calibration sample, the rise is +58 pp with a 95% interval of 50 to 67. Placebo rows are evaluated on the articles changed by both the placebo and the swap (n = 805 for curly double, curly single and deleted marks; n = 801 for semicolons).
- Daily Mail AUROC falls from 0.965 to 0.867 when `'...'` becomes `"..."` (9.9 pp, interval 8.6 to 11.1), and FPR95 rises from about 16% to about 54%. With both swaps at once the mixture AUROC is 0.574.
- A control without any edited text: the 84 Daily Mail articles that have no speech marks in the input are detected at 0.88. The 616 that have them are detected at 0.97 as released and at 0.87 after the swap.
- Attention attribution (`results/quotes/attribution_R4.json`, 300 pairs per split): opening quote tokens make up 1.5% of positions in BBC articles and 1.2% in Daily Mail. After the BBC swap the error-weighted attention on them rises from 2.1 times their share of positions to between 12.7 and 17.8 times across the three seeds (from 3.1% of the weighted attention to between 19.0% and 26.7%). After the Daily Mail swap it falls from between 5.8 and 9.9 times to 1.7 times (from between 6.8% and 11.5% to 2.0%).
- The effect grows with training data from R0 to R3 (11% on R0, 18% on R1, 53% on R2, 70% on R3) and stays high on R4 (63%).
- On 300 of the changed articles Pegasus-XSum writes a word-for-word identical summary for 58%, the overlap with the reference summary is 0.394 before and after, and the detector rejects articles whose summary stayed identical nearly as often as the others (58% against 64%, a difference within noise).
- For arm B the BBC side is not specific to quotes: the semicolon placebo reaches 43% against 55% for the swap. Its Daily Mail side behaves like arm A (0.966 to 0.875).
- Mean-pooled Mahalanobis rejects none of the variants more than 4% of the time. Its Daily Mail AUROC drops 3.9 pp under the swap.
- Removing the builder's spaces changes mixture AUROC by -0.17 pp (interval -0.39 to +0.06), although a count of that token alone would reach 0.92.
- AP-OOD with outlier exposure (3,000 C4 documents, far from upstream's settings, a contrast only) keeps its Daily Mail AUROC under the swap (0.995 to 0.990) but rejects 42 to 94% of the reset BBC articles depending on the seed, and 53% after the curly-double placebo alone, so it reacts to the marks in general. With 1,200 training documents (R0) the same detector is unaffected (5.0% rejected before and after).

### Added after the plan (exploratory checks and deviations)

The three pre-planned verdicts from `PLAN.md` rest only on the planned analyses on the decision rung R4: optimizer coupling dies (`B minus A = 0.0 pp`), the quote-style effect survives for arm A (BBC `"` to `'` and Daily Mail `'` to `"`), and builder spaces do not matter (`-0.17 pp`).

The following checks were added on 8 Dec 2026 after seeing the initial ladder and quote runs, to test mechanism, specificity and confounders; none changes a pre-planned verdict:

- **Ladder controls:** `R3epoch` (upstream's epoch sampler at batch 64) and `R3cpu` (CPU vs MPS), to separate sampler, device and batch between R3 and R4.
- **Placebo and folding variants:** curly double quotes, curly single quotes, marks deleted, commas to semicolons (paragraph and document versions), and folding leftover Daily Mail curly apostrophes (`dm_test_rep_s2d_fold`). The decomposition of the BBC rise into quote convention vs generic punctuation fragility is therefore post-hoc.
- **Daily Mail natural control:** splitting released Daily Mail test articles by whether speech marks appear inside the 512-token input (`n = 84` without vs `n = 616` with).
- **Attention attribution:** error-weighted attention on opening quote tokens (`results/quotes/attribution_R0.json` through `attribution_R4.json`).
- **Pegasus-XSum summary check:** generating summaries on 300 swapped BBC articles and measuring exact match and overlap against the reference (`results/quotes/summary_check.json`).
- **Intermediate quote rungs and threshold checks:** scoring the quote test on R1, R2 and R3 in addition to the planned R0 and R4, plus the exact-5%-on-test threshold and calibration-resampled interval.

**Deviations from `PLAN.md`:**

- **Outlier-exposure contrast scored on test:** `PLAN.md` states that exploratory work is scored on validation documents only and lists `AP-OOD-OE` with C4 as a plan extra for the quote test. In execution, `R0oe` and `R3oe` were scored on the test-set variants through the same `score_variants.py` pipeline as arms A and B, rather than on validation documents. The OE contrast enters no pre-planned verdict.
- **Omitted plan extras:** the validation map over `(beta*init_std, beta*lr)` and the beta-free parameterisation were not run.
- **Batch size on R4:** R4 ran at batch 192 on CPU (the largest batch that stayed under the 5 GB memory cap) rather than the target 256.

## Recompute the headline numbers without training

To verify all 16 file hashes, headline numbers and concrete examples from the committed summaries with zero third-party dependencies (standard library only):

```bash
python3 src/spot_check.py
```

Every number above comes from the per-document score files in `results/`. Two scripts read only those files and rewrite the summaries (requires `numpy` and `scipy`):

```bash
.venv/bin/python src/ladder_stats.py   # results/ladder/summary.json
.venv/bin/python src/quote_stats.py    # results/quotes/summary.json
```

Scores are stored so that higher means more in-distribution. Check the files first with `shasum -a 256`:

```text
e41eef9db75d67b0955032d99ac218f154c6fc965d4ba55b18ad519d7c1bd45f  results/ladder/R0_scores.npz
ffc22a6833687b88e5867e0de1a6f7bdfbd869e2e1fc62b772b6b274ef641d47  results/ladder/R1_scores.npz
70160bf2f0dbd20358a1e21c9a754c8bb42fb5e1a47062b75fc4ae4b2546a60b  results/ladder/R2_scores.npz
97e1dc5e3c25a3e9e3f0ccdd2303a16ad8afaeaa2853e38605671165481ec223  results/ladder/R3_scores.npz
5698dcfcd97561d271996cd91c488db10d40513e78a46cd1c5033ab1c1f92f20  results/ladder/R3cpu_scores.npz
248b63a5ef18b55018dc557191c31df4c345c347704857f5a8fec2f80d1251b4  results/ladder/R3epoch_scores.npz
6eae1788b5eecd83e44109177a48f53194c165449dfc3ebe17459fb3780c346b  results/ladder/R4_scores.npz
6189c8f1964b0db21d7d345a23186dbd4d1aba5031414ef89a2bcdd662fd0d7d  results/quotes/R0_scores.npz
792c75d37d2ec755bcaefba785f24703adf923d67b74865ee3de7b88629b57e3  results/quotes/R0oe_scores.npz
0db7fe28d10dd72b42b240df89dba1ca93534ec924e508e2a435d43d0b0cbafc  results/quotes/R1_scores.npz
fe0be4fa97a893cf99e2632cda87c4109315facdfd36ab048b7f7d24a273f698  results/quotes/R2_scores.npz
22ae32f87afeaba9d4a669dcb920f59f27ac08b896d33ef8c4c0a8f0379368c6  results/quotes/R3_scores.npz
8c0d812d55a3af7d0f32f02dce9aa41acefcdead882e37742b1c0e001e53636d  results/quotes/R3oe_scores.npz
40982f2a37b72c9b06ee989da81f8dced9b4c7dac36fedaaac85a2b946985798  results/quotes/R4_scores.npz
f41b8cf6f974861a9a561b93ef4c9615177e9391aa26ba2b96452e6dd96aac34  results/manifest_meta.json
0062b102256dbda3c5e8e4160138ac01f4ae8d9e458fc81c6510f915fb3ea7a8  src/test_period_offsets.json.gz
```

`results/manifest_meta.json` records the sampled dataset rows and the hash of every manifest, so a rebuilt `cache/manifest/` can be compared with mine.

## Reproduce from scratch

I ran this on a 24 GiB Apple M4 Pro with one job at a time, 3 CPU threads and at most 5 GB per process. Encoding 20,000 documents at 512 tokens takes about 11 minutes on MPS, a batch-64 run about 2 to 3 minutes, a batch-192 run on CPU about 9 minutes. The embedding cache is about 27 GB.

```bash
uv venv --python 3.13 .venv
uv pip install --python .venv/bin/python -r requirements.txt
git clone https://github.com/ml-jku/ap-ood && git -C ap-ood checkout 50dd0ba60f78be73021775b49efc83f2f334a82f
uv pip install --python .venv/bin/python ./ap-ood
```

I used Python 3.13 and the exact package versions pinned in `requirements.txt` (torch 2.15.0, transformers 5.27.0, datasets 5.2.0, sentencepiece 0.2.3, protobuf 7.36.2, numpy 2.5.5 and scipy 1.18.1). To run the entire pipeline with one command after installing `.venv`, execute `bash run_all.sh`.

Below are the individual steps (`PY` stands for `nice -n 10 env OMP_NUM_THREADS=3 .venv/bin/python`). The scripts stop cleanly and resume; rerun a command until it reports that nothing is left.

Data, embeddings and the ladder:

```bash
PY() { nice -n 10 env OMP_NUM_THREADS=3 .venv/bin/python "$@"; }

PY src/data.py
for S in cal xsum_test cnn_test dm_test; do
  PY src/embed.py --manifest "cache/manifest/${S}.jsonl" --max-len 192 --batch-docs 32 --out "cache/emb/L192/${S}"
  PY src/embed.py --manifest "cache/manifest/${S}.jsonl" --max-len 512 --batch-docs 16 --out "cache/emb/L512/${S}"
done
PY src/embed.py --manifest cache/manifest/train.jsonl --max-len 192 --batch-docs 32 --limit 1200 --out cache/emb/L192/train
PY src/embed.py --manifest cache/manifest/train.jsonl --max-len 512 --batch-docs 16 --out cache/emb/L512/train
PY src/check_padded.py compare --max-len 192 --batch 64 --batches 3 --out results/ladder/padded_check_L192.json
PY src/check_padded.py compare --max-len 512 --batch 16 --batches 2 --out results/ladder/padded_check_L512.json
PY src/fit.py --rung R0 --arms A B C --seeds 0 1 2 --device mps --maha
for R in R1 R2 R3; do
  PY src/fit.py --rung "$R" --arms A B C --seeds 0 1 2 --device mps --padded --maha
done
PY src/fit.py --rung R4 --arms A B C --seeds 0 1 2 --batch 192 --device cpu --padded --maha
PY src/fit.py --rung R3 --label R3epoch --sampler epoch --arms A B --seeds 0 1 2 --device mps --padded
PY src/fit.py --rung R3 --label R3cpu --arms B --seeds 0 --device cpu --padded
PY src/ladder_stats.py
```

Quote test:

```bash
PY src/variants.py
PY src/cue_stats.py
for L in 192 512; do
  for V in cnn_test_rep dm_test_rep cnn_test_rep_s2d dm_test_rep_s2d dm_test_rep_s2d_fold xsum_test_d2s \
           xsum_test_dcurly xsum_test_scurly xsum_test_nomarks xsum_test_semi xsum_test_semi_doc; do
    PY src/embed.py --manifest "cache/manifest/variants/${V}.L${L}.jsonl" --max-len "$L" --out "cache/emb/L${L}/variants/${V}"
  done
done
OMP_NUM_THREADS=1 .venv/bin/python src/score_variants.py --rung R0
for R in R1 R2 R3 R4; do
  PY src/score_variants.py --rung "$R" --batch-docs 4
done
for R in R0 R1 R2 R3 R4; do
  PY src/attribution.py --rung "$R"
done
PY src/summary_check.py generate --device cpu --batch-docs 1
PY src/summary_check.py report
```

Outlier-exposure contrast and final quote summary:

```bash
PY src/oe_contrast.py manifest --n 3000
PY src/embed.py --manifest cache/manifest/c4_aux.jsonl --max-len 512 --out cache/emb/L512/c4_aux
PY src/oe_contrast.py fit --rung R3
PY src/score_variants.py --rung R3 --detector-dir cache/detectors_oe/R3 --arms OE --out-name R3oe --batch-docs 4
PY src/embed.py --manifest cache/manifest/c4_aux.jsonl --max-len 192 --batch-docs 32 --out cache/emb/L192/c4_aux
PY src/oe_contrast.py fit --rung R0
PY src/score_variants.py --rung R0 --detector-dir cache/detectors_oe/R0 --arms OE --out-name R0oe
PY src/quote_stats.py
```

## Layout

- `PLAN.md`: question, ladder and criteria, written locally before the runs.
- `VERIFY.md`: what I checked, concrete examples, limits.
- `run_all.sh`, `requirements.txt` and `LICENSE`: one-command full rebuild script, pinned Python dependencies and MIT license.
- `src/`: `spot_check.py` (stdlib-only check), `data.py` (manifests), `embed.py` (encoder), `aplib.py` and `fit.py` (training and scoring), `ladder_stats.py`, `variants.py` (repair and quote edits), `cue_stats.py`, `score_variants.py`, `quote_stats.py`, `attribution.py`, `summary_check.py`, `oe_contrast.py`, `check_padded.py`, and `test_period_offsets.json.gz` (positions of the builder's inserted spaces).
- `results/ladder/` and `results/quotes/`: per-document score files and the summaries computed from them.
