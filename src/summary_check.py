"""Does resetting the quotation marks change what the summariser writes?

Usage:
    python src/summary_check.py generate [--n 300] [--device auto] [--max-seconds 600]
    python src/summary_check.py report [--rung R4]

The detectors guard a summariser, Pegasus-XSum. If a BBC article reset with single
quotation marks gets the same summary as the released article, rejecting it protects
nothing, and "falsely rejected" is a fair description. If the summary gets worse, the
rejection has a point. This script measures which of the two it is.

generate
    Takes a fixed random subset of the XSum test documents that the swap " to ' changed
    inside the 512-token input, and writes the Pegasus-XSum summary of the released and
    of the reset article with the model's own generation settings (google/pegasus-xsum,
    input truncated at 512 tokens as in the embeddings). The reference summaries come
    from the dataset. Everything goes to cache/quotes/summaries.jsonl, one line per
    document, and the run continues where it stopped.

report
    Reads that file and results/quotes/<rung>_scores.npz and writes
    results/quotes/summary_check.json, numbers only:
      how often the two summaries are identical;
      unigram F1 and longest-common-subsequence F1 between the two summaries;
      the same two measures of each summary against the reference, and the paired
        difference with a bootstrap interval over documents;
      for each arm, the rejection rate after the swap among documents whose summary
        stayed identical and among the others, and the summary overlap among rejected
        and accepted documents.

The two overlap measures are written out below (lower-cased words split on anything
that is not a letter or digit), so no extra package is needed.
"""
import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import aplib
from variants import MANIFEST, VARIANTS, read_manifest, sha256_file

SEED = 20261207
STORE = aplib.CACHE / "quotes" / "summaries.jsonl"
OUT = aplib.ROOT / "results" / "quotes" / "summary_check.json"
MODEL = "google/pegasus-xsum"
WORD = re.compile(r"[a-z0-9]+")


def words(text):
    return WORD.findall(text.lower())


def unigram_f1(a, b):
    a, b = words(a), words(b)
    if not a or not b:
        return float(a == b)
    counts = {}
    for w in a:
        counts[w] = counts.get(w, 0) + 1
    hit = 0
    for w in b:
        if counts.get(w, 0) > 0:
            counts[w] -= 1
            hit += 1
    if hit == 0:
        return 0.0
    p, r = hit / len(b), hit / len(a)
    return 2 * p * r / (p + r)


def lcs_f1(a, b):
    a, b = words(a), words(b)
    if not a or not b:
        return float(a == b)
    row = [0] * (len(b) + 1)
    for x in a:
        prev = 0
        for j, y in enumerate(b, 1):
            cur = row[j]
            row[j] = prev + 1 if x == y else max(row[j], row[j - 1])
            prev = cur
    hit = row[-1]
    if hit == 0:
        return 0.0
    p, r = hit / len(b), hit / len(a)
    return 2 * p * r / (p + r)


def chosen_ids(n):
    """The fixed subset: n of the documents the swap changed inside the 512-token input."""
    rows = read_manifest(VARIANTS / "xsum_test_d2s.L512.jsonl")
    ids = sorted(d["id"] for d in rows if not d["sentinel"])
    rng = np.random.default_rng([SEED, 7])
    return [ids[i] for i in sorted(rng.choice(len(ids), size=min(n, len(ids)), replace=False))]


def read_store():
    done = {}
    if STORE.exists():
        with open(STORE, encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                done[row["id"]] = row
    return done


def generate(args):
    import torch
    from transformers import PegasusForConditionalGeneration, PegasusTokenizer

    torch.set_num_threads(3)
    t0 = time.time()
    ids = chosen_ids(args.n)
    done = read_store()
    todo = [i for i in ids if i not in done]
    print(f"{len(ids)} documents chosen, {len(todo)} still to summarise", flush=True)
    if not todo:
        return 0
    released = {d["id"]: d["text"] for d in read_manifest(MANIFEST / "xsum_test.jsonl")}
    reset = {d["id"]: d["text"] for d in read_manifest(VARIANTS / "xsum_test_d2s.jsonl")}

    refs_path = aplib.CACHE / "quotes" / "xsum_test_reference_summaries.json"
    if refs_path.exists():
        with open(refs_path, encoding="utf-8") as f:
            refs = json.load(f)
    else:
        from datasets import load_dataset

        want = set(ids)
        refs = {}
        for row in load_dataset("EdinburghNLP/xsum", split="test", streaming=True):
            if str(row["id"]) in want:
                refs[str(row["id"])] = row["summary"]
        refs_path.parent.mkdir(parents=True, exist_ok=True)
        with open(refs_path, "w", encoding="utf-8") as f:
            json.dump(refs, f, ensure_ascii=False)
    assert all(i in refs for i in ids), "a reference summary is missing"

    device = aplib.pick_device(args.device)
    tok = PegasusTokenizer.from_pretrained(MODEL, local_files_only=args.local_files_only)
    model = PegasusForConditionalGeneration.from_pretrained(MODEL, local_files_only=args.local_files_only).eval().to(device)
    print(f"model on {device} after {time.time() - t0:.0f}s; generation settings: num_beams {model.generation_config.num_beams}, "
          f"max_length {model.generation_config.max_length}, length_penalty {model.generation_config.length_penalty}", flush=True)

    @torch.no_grad()
    def summarise(texts):
        batch = tok(texts, truncation=True, max_length=512, padding=True, return_tensors="pt").to(device)
        out = model.generate(**batch)
        return tok.batch_decode(out, skip_special_tokens=True)

    STORE.parent.mkdir(parents=True, exist_ok=True)
    for k, start in enumerate(range(0, len(todo), args.batch_docs)):
        chunk = todo[start:start + args.batch_docs]
        a = summarise([released[i] for i in chunk])
        b = summarise([reset[i] for i in chunk])
        with open(STORE, "a", encoding="utf-8") as f:
            for i, sa, sb in zip(chunk, a, b):
                f.write(json.dumps({"id": i, "released": sa, "reset": sb, "reference": refs[i]}, ensure_ascii=False) + "\n")
        aplib.rest(device, k + 1, every=2)
        if k == 2 or k % 20 == 19:
            now, peak = aplib.footprint_mb()
            if k == 2:
                print(f"after 3 batches: {(time.time() - t0) / (3 * len(chunk)):.2f} s per document, footprint {now:.0f} MB (peak {peak:.0f} MB)", flush=True)
            if peak > 4800:
                print(f"stopping: footprint peak {peak:.0f} MB is at the limit", flush=True)
                return 2
        if time.time() - t0 > args.max_seconds or aplib.past_stop_time():
            print(f"stopped at the time budget after {start + len(chunk)} of {len(todo)}, run again to continue", flush=True)
            return 0
    _, peak = aplib.footprint_mb()
    print(f"finished {len(todo)} documents, peak footprint {peak:.0f} MB, {time.time() - t0:.0f}s", flush=True)
    return 0


def mean_ci(values, rng, draws=2000):
    values = np.asarray(values, dtype=np.float64)
    idx = rng.integers(0, len(values), size=(draws, len(values)))
    means = values[idx].mean(axis=1)
    return {"mean": float(values.mean()), "ci95": [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]}


def report(args):
    ids = chosen_ids(args.n)
    store = read_store()
    rows = [store[i] for i in ids if i in store]
    rng = np.random.default_rng([SEED, 8])
    same = np.array([r["released"] == r["reset"] for r in rows])
    pair_uni = np.array([unigram_f1(r["released"], r["reset"]) for r in rows])
    pair_lcs = np.array([lcs_f1(r["released"], r["reset"]) for r in rows])
    ref = {
        f"{kind}_{side}": np.array([fn(r["reference"], r[side]) for r in rows])
        for kind, fn in (("unigram_f1", unigram_f1), ("lcs_f1", lcs_f1)) for side in ("released", "reset")
    }
    out = {
        "n_chosen": len(ids), "n_summarised": len(rows), "model": MODEL,
        "generation": "model defaults, input truncated at 512 tokens",
        "store_sha256": sha256_file(STORE),
        "identical_summaries": mean_ci(same, rng),
        "between_the_two_summaries": {"unigram_f1": mean_ci(pair_uni, rng), "lcs_f1": mean_ci(pair_lcs, rng)},
        "against_the_reference": {k: mean_ci(v, rng) for k, v in ref.items()},
        "reset_minus_released_against_the_reference": {
            kind: mean_ci(ref[f"{kind}_reset"] - ref[f"{kind}_released"], rng) for kind in ("unigram_f1", "lcs_f1")
        },
        "detectors": {},
    }
    scores = aplib.ROOT / "results" / "quotes" / f"{args.rung}_scores.npz"
    out["scores_file"] = {"name": scores.name, "sha256": sha256_file(scores)}
    with np.load(scores, allow_pickle=False) as z:
        where = {str(i): k for k, i in enumerate(z["ids__xsum_test"])}
        at = np.array([where[r["id"]] for r in rows])
        meta = json.loads(str(z["meta_json"]))
        arms = {}
        for det in meta["detector_names"]:
            arms.setdefault(det.split("_s")[0], []).append(det)
        for arm, dets in arms.items():
            rej_before, rej_after = [], []
            for det in dets:
                thr = np.quantile(z[f"score__{det}__cal"], 0.05)
                rej_before.append(z[f"score__{det}__xsum_test"][at] < thr)
                rej_after.append(z[f"score__{det}__xsum_test_d2s"][at] < thr)
            before, after = np.mean(rej_before, axis=0), np.mean(rej_after, axis=0)   # per document, share of seeds
            majority = after > 0.5
            out["detectors"][arm] = {
                "rung": args.rung, "seeds": len(dets),
                "rejected_before": float(before.mean()), "rejected_after": float(after.mean()),
                "rejected_after_where_summary_identical": mean_ci(after[same], rng),
                "rejected_after_where_summary_changed": mean_ci(after[~same], rng),
                "difference_changed_minus_identical": mean_ci_diff(after, same, rng),
                "identical_summaries_among_rejected_by_most_seeds": float(same[majority].mean()) if majority.any() else None,
                "identical_summaries_among_the_rest": float(same[~majority].mean()) if (~majority).any() else None,
                "pair_unigram_f1_among_rejected_by_most_seeds": float(pair_uni[majority].mean()) if majority.any() else None,
                "pair_unigram_f1_among_the_rest": float(pair_uni[~majority].mean()) if (~majority).any() else None,
                "lcs_f1_against_reference_change_among_rejected_by_most_seeds":
                    float((ref["lcs_f1_reset"] - ref["lcs_f1_released"])[majority].mean()) if majority.any() else None,
                "lcs_f1_against_reference_change_among_the_rest":
                    float((ref["lcs_f1_reset"] - ref["lcs_f1_released"])[~majority].mean()) if (~majority).any() else None,
            }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))
    return 0


def mean_ci_diff(rate, same, rng, draws=2000):
    """Rejection rate where the summary changed minus where it stayed, documents resampled."""
    n = len(rate)
    idx = rng.integers(0, n, size=(draws, n))
    r, s = rate[idx], same[idx]
    with np.errstate(invalid="ignore", divide="ignore"):
        diff = (r * ~s).sum(axis=1) / (~s).sum(axis=1) - (r * s).sum(axis=1) / s.sum(axis=1)
    diff = diff[np.isfinite(diff)]
    return {"mean": float(rate[~same].mean() - rate[same].mean()),
            "ci95": [float(np.quantile(diff, 0.025)), float(np.quantile(diff, 0.975))]}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--n", type=int, default=300)
    g.add_argument("--device", default="auto")
    # one document at a time: with 8 beams a batch of 6 took 7 to 8 GB
    g.add_argument("--batch-docs", type=int, default=1)
    g.add_argument("--max-seconds", type=float, default=600.0)
    g.add_argument("--local-files-only", action="store_true", help="require google/pegasus-xsum in the local HF cache")
    r = sub.add_parser("report")
    r.add_argument("--n", type=int, default=300)
    r.add_argument("--rung", default="R4")
    args = ap.parse_args()
    return generate(args) if args.command == "generate" else report(args)


if __name__ == "__main__":
    sys.exit(main())
