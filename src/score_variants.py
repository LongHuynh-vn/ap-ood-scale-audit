"""Score the evaluation documents and their text variants with the frozen detectors of a rung.

Usage:
    python src/score_variants.py --rung R0 [--arms A B] [--seeds 0 1 2] [--threads 1]

Nothing is trained here. For one rung of the ladder (fit.py) I load every detector in
cache/detectors/<rung>/, score the unmodified splits (cal, xsum_test, cnn_test, dm_test)
and then the variants from variants.py:

    cnn_test_rep, dm_test_rep            builder spaces removed
    cnn_test_rep_s2d, dm_test_rep_s2d    then single speech quotes reset as double
    xsum_test_d2s                        double speech quotes reset as single
    xsum_test_dcurly, _scurly, _nomarks, _semi, _semi_doc  placebo edits of the same marks
    dm_test_rep_s2d_fold                 after the swap, curly apostrophes made straight

Only the documents whose truncated token sequence changed were embedded again
(cue_stats.py wrote that list). Every other document keeps the score of the split it
derives from, copied, so an unchanged document scores exactly the same by construction.
A few unchanged documents, the sentinels, were embedded again anyway. Their second score
is stored next to the first and shows how much a score moves through re-embedding alone.

The same variants are scored with mean-pooled Mahalanobis fitted on the rung's training
documents, with the plain inverse covariance (upstream) and with Ledoit-Wolf shrinkage
(my earlier reduced run). That is the reference that should not move.

Output: results/quotes/<rung>_scores.npz
    ids__<split>                  document ids, base order
    score__<detector>__<name>     one score per document, higher = more in-distribution;
                                  <name> is a base split or a variant
    changed__<variant>            True where the variant changed the truncated input
                                  compared with the split it derives from
    sentinel__<variant>           True for the unchanged documents embedded a second time
    rescore__<detector>__<variant>  the sentinels' second score, NaN elsewhere
    before__<variant>, after__<variant>  at most 15 words around the first change, for
                                  the example documents named in variants.py only
    meta_json                    rung settings, file hashes, agreement with fit.py's scores
quote_stats.py reads only these files.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import aplib
from variants import EXAMPLE_IDS, MANIFEST, PARENT, VARIANTS, read_manifest, sha256_file

BASES = ("cal", "xsum_test", "cnn_test", "dm_test")
OUT = aplib.ROOT / "results" / "quotes"
PARTS = aplib.CACHE / "quotes"


def variant_dir(max_len, name):
    return aplib.CACHE / "emb" / f"L{max_len}" / "variants" / name


def base_of(name):
    while name in PARENT:
        name = PARENT[name]
    return name


def snippet_pair(before, after, n_before=5, n_total=15):
    """At most n_total words around the first place where two texts differ."""
    i = next((k for k, (a, b) in enumerate(zip(before, after)) if a != b), min(len(before), len(after)))
    # index of the word that holds the first difference
    word = len(before[:i].split()) - (0 if i == 0 or before[i - 1].isspace() else 1)
    start = max(0, word - n_before)
    return tuple(" ".join(text.split()[start:start + n_total]) for text in (before, after))


def load_variant(max_len, name, base_ids):
    """The embedded part of a variant: the split, where its documents sit, and the flags."""
    sub = read_manifest(VARIANTS / f"{name}.L{max_len}.jsonl")
    directory = variant_dir(max_len, name)
    split = aplib.open_split(directory)
    assert split.meta["manifest_sha256"] == sha256_file(VARIANTS / f"{name}.L{max_len}.jsonl"), \
        f"{name}: the embeddings were made from another list of documents"
    assert split.ids == [d["id"] for d in sub], f"{name}: embedded ids differ from the list"
    where = {doc_id: k for k, doc_id in enumerate(base_ids)}
    rows = np.array([where[d["id"]] for d in sub])
    sentinel = np.array([d["sentinel"] for d in sub])
    return split, rows, sentinel


def fill(parent_scores, new_scores, rows, sentinel):
    """Scores of a variant: the parent's, with the changed documents replaced."""
    full = parent_scores.copy()
    full[rows[~sentinel]] = new_scores[~sentinel]
    again = np.full(len(parent_scores), np.nan)
    again[rows[sentinel]] = new_scores[sentinel]
    return full, again


def score_detector(det, max_len, bases, variants, batch_docs):
    out = {}
    for name, split in bases.items():
        _, out[name] = aplib.score_split(det, split, batch_docs=batch_docs, device="cpu")
    again = {}
    for name in PARENT:  # parents come before their children in PARENT
        split, rows, sentinel = variants[name]
        _, new = aplib.score_split(det, split, batch_docs=batch_docs, device="cpu")
        out[name], again[name] = fill(out[PARENT[name]], new, rows, sentinel)
    return out, again


def train_pooled(max_len, n_train):
    """Mean-pooled training embeddings. fit.py caches them; I only read that file."""
    path = aplib.CACHE / "pooled" / f"L{max_len}" / "train.npy"
    if path.exists():
        stored = np.load(path)
        if len(stored) >= n_train:
            return stored[:n_train]
    mine = PARTS / f"pooled_L{max_len}_train_{n_train}.npy"
    if mine.exists():
        return np.load(mine)
    values = aplib.open_split(aplib.split_dir(max_len, "train"), limit=n_train).mean_pooled()
    mine.parent.mkdir(parents=True, exist_ok=True)
    np.save(mine, values)
    return values


def ledoit_wolf(centered):
    """Ledoit-Wolf shrinkage towards a scaled identity (the formula scikit-learn uses)."""
    n, p = centered.shape
    emp = centered.T @ centered / n
    mu = np.trace(emp) / p
    x2 = centered ** 2
    beta_ = float(np.sum(x2.T @ x2))
    delta_ = float(np.sum((centered.T @ centered) ** 2)) / n ** 2
    beta = (beta_ / n - delta_) / (p * n)
    delta = (delta_ - 2.0 * mu * np.trace(emp) + p * mu ** 2) / p
    beta = min(beta, delta)
    shrinkage = 0.0 if beta == 0 else beta / delta
    return (1.0 - shrinkage) * emp + shrinkage * mu * np.eye(p), shrinkage


def mahalanobis(max_len, n_train, bases, variants):
    train = train_pooled(max_len, n_train)
    mean = train.mean(axis=0)
    centered = train - mean
    precisions = {
        "maha": np.linalg.inv(centered.T @ centered / (len(train) - 1)),
        "maha_lw": np.linalg.inv(ledoit_wolf(centered)[0]),
    }
    pooled = {name: split.mean_pooled() for name, split in bases.items()}
    pooled_new = {name: variants[name][0].mean_pooled() for name in PARENT}
    out = {}
    for key, precision in precisions.items():
        def score(z):
            z = z - mean
            return -np.einsum("bf,fg,bg->b", z, precision, z)
        scores = {name: score(p) for name, p in pooled.items()}
        again = {}
        for name in PARENT:
            _, rows, sentinel = variants[name]
            scores[name], again[name] = fill(scores[PARENT[name]], score(pooled_new[name]), rows, sentinel)
        out[key] = (scores, again)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--rung", required=True)
    ap.add_argument("--arms", nargs="*", default=["A", "B"])
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--batch-docs", type=int, default=16)
    ap.add_argument("--detector-dir", default=None, help="default cache/detectors/<rung>")
    ap.add_argument("--out-name", default=None, help="default <rung>; the file is results/quotes/<out-name>_scores.npz")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    t0 = time.time()

    det_dir = Path(args.detector_dir).resolve() if args.detector_dir else aplib.CACHE / "detectors" / args.rung
    out_name = args.out_name or args.rung
    with open(det_dir / "rung.json", encoding="utf-8") as f:
        settings = json.load(f)
    max_len = int(settings["max_len"])
    bases = {name: aplib.open_split(aplib.split_dir(max_len, name)) for name in BASES}
    variants = {name: load_variant(max_len, name, bases[base_of(name)].ids) for name in PARENT}
    parts = PARTS / out_name
    parts.mkdir(parents=True, exist_ok=True)
    print(f"{args.rung}: {settings}; base and variant embeddings open after {time.time() - t0:.0f}s", flush=True)

    names = [f"{arm}_s{seed}" for arm in args.arms for seed in args.seeds]
    names = [n for n in names if (det_dir / f"{n}.pt").exists()]
    detectors = {}
    for k, name in enumerate(names):
        part = parts / f"{name}.npz"
        det_sha = sha256_file(det_dir / f"{name}.pt")
        if part.exists():
            with np.load(part, allow_pickle=False) as z:
                if str(z["detector_sha256"]) == det_sha and all(f"score__{n}" in z.files for n in PARENT):
                    detectors[name] = det_sha
                    continue
        det = aplib.load_detector(det_dir / f"{name}.pt")
        scores, again = score_detector(det, max_len, bases, variants, args.batch_docs)
        blob = {"detector_sha256": np.array(det_sha)}
        blob.update({f"score__{n}": v for n, v in scores.items()})
        blob.update({f"rescore__{n}": v for n, v in again.items()})
        tmp = parts / f"{name}.tmp.npz"
        np.savez(tmp, **blob)
        os.replace(tmp, part)
        detectors[name] = det_sha
        line = f"{args.rung} {name}: scored at {time.time() - t0:.0f}s"
        if k == 0:
            now, peak = aplib.footprint_mb()
            line += f", footprint {now:.0f} MB (peak {peak:.0f} MB)"
        print(line, flush=True)
        del det

    out = {}
    for name in BASES:
        out[f"ids__{name}"] = np.array(bases[name].ids)
    texts = {name: read_manifest(MANIFEST / f"{name}.jsonl") for name in BASES}
    for name in BASES:
        assert [d["id"] for d in texts[name]] == bases[name].ids
    for name in PARENT:
        _, rows, sentinel = variants[name]
        n = bases[base_of(name)].n
        changed = np.zeros(n, dtype=bool)
        changed[rows[~sentinel]] = True
        marked = np.zeros(n, dtype=bool)
        marked[rows[sentinel]] = True
        out[f"changed__{name}"], out[f"sentinel__{name}"] = changed, marked
        new = read_manifest(VARIANTS / f"{name}.jsonl")
        old = texts[PARENT[name]] if PARENT[name] in texts else read_manifest(VARIANTS / f"{PARENT[name]}.jsonl")
        before, after = [], []
        for i in range(n):
            # text is stored only for the example documents I chose by reading
            quote = changed[i] and new[i]["id"] in EXAMPLE_IDS
            pair = snippet_pair(old[i]["text"], new[i]["text"]) if quote else ("", "")
            before.append(pair[0])
            after.append(pair[1])
        out[f"before__{name}"], out[f"after__{name}"] = np.array(before), np.array(after)

    agreement = {}
    for name in detectors:
        with np.load(parts / f"{name}.npz", allow_pickle=False) as z:
            for key in z.files:
                if key.startswith("score__") or key.startswith("rescore__"):
                    kind, rest = key.split("__", 1)
                    out[f"{kind}__{name}__{rest}"] = z[key]
        theirs = aplib.CACHE / "scores" / args.rung / f"{name}.npz"
        if theirs.exists() and not args.detector_dir:
            with np.load(theirs, allow_pickle=False) as z:
                agreement[name] = max(
                    float(np.abs(z[f"score__{b}"] - out[f"score__{name}__{b}"]).max()) for b in BASES
                )
                assert all((z[f"ids__{b}"] == out[f"ids__{b}"]).all() for b in BASES)

    for key, (scores, again) in mahalanobis(max_len, int(settings["n_train"]), bases, variants).items():
        for n, v in scores.items():
            out[f"score__{key}__{n}"] = v
        for n, v in again.items():
            out[f"rescore__{key}__{n}"] = v
    theirs = aplib.CACHE / "scores" / args.rung / "maha.npz"
    if theirs.exists():
        with np.load(theirs, allow_pickle=False) as z:
            for key in ("maha", "maha_lw"):
                agreement[key] = max(
                    float(np.abs(z[f"score__{key}__{b}"] - out[f"score__{key}__{b}"]).max()) for b in BASES
                )

    now, peak = aplib.footprint_mb()
    meta = {
        "rung": args.rung,
        "detector_dir": str(det_dir.relative_to(aplib.ROOT)),
        "settings": settings,
        "detectors": detectors,
        "detector_names": sorted(detectors),
        "parent": PARENT,
        "score_sign": "higher = more in-distribution; a document is rejected below the threshold",
        "device": "cpu",
        "threads": args.threads,
        "variant_lists_sha256": {n: sha256_file(VARIANTS / f"{n}.L{max_len}.jsonl") for n in PARENT},
        "variant_manifests_sha256": {n: sha256_file(VARIANTS / f"{n}.jsonl") for n in PARENT},
        "base_manifests_sha256": {n: sha256_file(MANIFEST / f"{n}.jsonl") for n in BASES},
        "max_abs_diff_from_fit_py_scores": agreement,
        "peak_footprint_mb": peak,
        "upstream_commit": aplib.UPSTREAM_COMMIT,
    }
    out["meta_json"] = np.array(json.dumps(meta))
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = OUT / f"{out_name}_scores.tmp.npz"
    np.savez_compressed(tmp, **out)
    os.replace(tmp, OUT / f"{out_name}_scores.npz")
    print(f"{args.rung}: wrote {OUT / (out_name + '_scores.npz')} with {sorted(detectors)} and Mahalanobis; "
          f"largest difference from fit.py's scores {agreement}; peak footprint {peak:.0f} MB; {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
