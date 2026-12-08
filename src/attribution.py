"""Where the frozen detectors look: attention on the opening quotation marks, before and after a swap.

Usage:
    python src/attribution.py --rung R0 [--arms A B] [--seeds 0 1 2] [--max-docs 300]

For a document and a detector, every head h pools the tokens with weights
p[h, q, s] = softmax over (query q, token s) of beta * <w[h, q], x[s]>, and the score is
minus the mean over heads of (pooled[h] - mean[h])^2. Two per-token quantities follow:

    attention        a[s] = mean over heads of sum over queries of p[h, q, s]
    weighted         the same with head h weighted by its share of the squared error,
                     (pooled[h] - mean[h])^2 / sum over heads; this is the attention of
                     the heads that make the document look unusual

Both sum to one over the tokens of a document. I compare the mass on the opening
quotation mark tokens with the share of positions those tokens take up. A ratio near 1
means the marks are looked at like any other token.

I use the opening marks only, '▁"' (and "▁“") against "▁'" (and "▁‘"), because the
closing single quote shares its token with the apostrophe.

Pairs of documents, each scored with the same detector:
    xsum     XSum test as released (opening double marks) against the same documents
             with " reset as ' (opening single marks)
    dm       Daily Mail test, repaired (opening single marks) against the same documents
             with ' reset as " (opening double marks)
A pair is used if the swap changed the truncated input and both versions hold at least
one opening mark of their kind. At most --max-docs pairs per source, in manifest order.

Reads the embeddings in cache/emb and the detectors in cache/detectors. One CPU thread.
Output: results/quotes/attribution_<rung>.json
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
from score_variants import load_variant, variant_dir

OUT = aplib.ROOT / "results" / "quotes"
OPEN_DOUBLE = (198, 185)     # ▁" and ▁“
OPEN_SINGLE = (1034, 402)    # ▁' and ▁‘
# name -> (split before, variant after, released split the first derives from, marks before, marks after)
PAIRS = {
    "xsum": ("xsum_test", "xsum_test_d2s", None, OPEN_DOUBLE, OPEN_SINGLE),
    "dm": ("dm_test_rep", "dm_test_rep_s2d", "dm_test", OPEN_SINGLE, OPEN_DOUBLE),
}


@torch.no_grad()
def token_attention(det, x, mask):
    """(attention, weighted attention), each [B, S], for one batch."""
    sims = det._pairwise_similarity(det.params, x, None, mask)          # H, B, Q, S
    h, b, q, s = sims.shape
    m4 = mask.bool().reshape(1, b, 1, s)
    logits = (det.beta * sims).masked_fill(~m4, -float("inf"))
    p = (logits - torch.logsumexp(logits, dim=(-2, -1), keepdim=True)).exp()
    pooled = (p * (det.beta * sims).masked_fill(~m4, 0.0)).sum(dim=(-2, -1))   # H, B
    err = (pooled - det.mean.unsqueeze(1)) ** 2
    per_token = p.sum(dim=2)                                                   # H, B, S
    plain = per_token.mean(dim=0)
    weighted = (per_token * (err / err.sum(dim=0, keepdim=True)).unsqueeze(-1)).sum(dim=0)
    return plain.double().numpy(), weighted.double().numpy()


def collect(max_len, key, max_docs):
    """For one source: per pair, (split, row, positions of the marks, length) before and after."""
    before_name, after_name, base_name, marks_before, marks_after = PAIRS[key]
    released = aplib.open_split(aplib.split_dir(max_len, base_name or before_name))
    after_split, _, sentinel = load_variant(max_len, after_name, released.ids)
    sources = [released]
    skip = set()
    if base_name is not None:
        # a repaired document sits in the repaired split if the repair changed its input,
        # otherwise it is the released document
        sources = [aplib.open_split(variant_dir(max_len, before_name)), released]
        with open(aplib.CACHE / "manifest" / "variants" / f"{before_name}.L{max_len}.jsonl", encoding="utf-8") as f:
            skip = {d["id"] for d in map(json.loads, f) if d["sentinel"]}
    tables = [{doc_id: i for i, doc_id in enumerate(s.ids)} for s in sources]
    items, n_changed = [], 0
    for j, doc_id in enumerate(after_split.ids):
        if sentinel[j]:
            continue
        n_changed += 1
        if doc_id in tables[0] and not (len(sources) == 2 and doc_id in skip):
            src = (sources[0], tables[0][doc_id])
        else:
            src = (sources[-1], tables[-1][doc_id])
        t_before, t_after = src[0].tokens(src[1]), after_split.tokens(j)
        pos_before = np.nonzero(np.isin(t_before, marks_before))[0]
        pos_after = np.nonzero(np.isin(t_after, marks_after))[0]
        if len(pos_before) == 0 or len(pos_after) == 0:
            continue
        items.append(((src[0], src[1], pos_before, len(t_before)), (after_split, j, pos_after, len(t_after))))
        if len(items) == max_docs:
            break
    return items, n_changed


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--rung", required=True)
    ap.add_argument("--arms", nargs="*", default=["A", "B"])
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    ap.add_argument("--max-docs", type=int, default=300)
    ap.add_argument("--batch-docs", type=int, default=4)
    args = ap.parse_args()
    torch.set_num_threads(1)
    t0 = time.time()

    det_dir = aplib.CACHE / "detectors" / args.rung
    with open(det_dir / "rung.json", encoding="utf-8") as f:
        settings = json.load(f)
    max_len = int(settings["max_len"])

    work = {}
    report = {"rung": args.rung, "settings": settings, "max_docs": args.max_docs, "pairs": {}, "detectors": {}}
    for key in PAIRS:
        items, n_changed = collect(max_len, key, args.max_docs)
        work[key] = items
        report["pairs"][key] = {
            "before": PAIRS[key][0], "after": PAIRS[key][1],
            "pairs_used": len(items), "changed_docs_looked_at": n_changed,
            "share_of_positions_before": float(np.mean([len(b[2]) / b[3] for b, _ in items])),
            "share_of_positions_after": float(np.mean([len(a[2]) / a[3] for _, a in items])),
        }
        print(f"{key}: {len(items)} pairs used of {n_changed} changed documents looked at", flush=True)

    for arm in args.arms:
        for seed in args.seeds:
            name = f"{arm}_s{seed}"
            if not (det_dir / f"{name}.pt").exists():
                continue
            det = aplib.load_detector(det_dir / f"{name}.pt")
            entry = report["detectors"][name] = {}
            for key, items in work.items():
                out = {}
                for side, pos in (("before", 0), ("after", 1)):
                    mass = {"plain": 0.0, "weighted": 0.0}
                    share = 0.0
                    # documents of one side may sit in two splits, so batch per split
                    by_split = {}
                    for item in items:
                        split, row, marks, length = item[pos]
                        by_split.setdefault(id(split), (split, []))[1].append((row, marks))
                        share += len(marks) / length
                    for split, members in by_split.values():
                        for start in range(0, len(members), args.batch_docs):
                            chunk = members[start:start + args.batch_docs]
                            x, mask = split.batch([row for row, _ in chunk])
                            plain, weighted = token_attention(det, x, mask)
                            for r, (_, marks) in enumerate(chunk):
                                mass["plain"] += float(plain[r, marks].sum())
                                mass["weighted"] += float(weighted[r, marks].sum())
                    n = len(items)
                    out[f"share_of_positions_{side}"] = share / n
                    for kind in ("plain", "weighted"):
                        out[f"{kind}_mass_{side}"] = mass[kind] / n
                        out[f"{kind}_ratio_{side}"] = mass[kind] / share
                entry[key] = out
                print(f"{args.rung} {name} {key}: positions {out['share_of_positions_before']:.4f} / {out['share_of_positions_after']:.4f} | "
                      f"attention x{out['plain_ratio_before']:.2f} to x{out['plain_ratio_after']:.2f} | "
                      f"weighted {out['weighted_mass_before']:.4f} to {out['weighted_mass_after']:.4f} "
                      f"(x{out['weighted_ratio_before']:.2f} to x{out['weighted_ratio_after']:.2f}) [{time.time() - t0:.0f}s]", flush=True)
            del det

    _, peak = aplib.footprint_mb()
    report["peak_footprint_mb"] = peak
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / f"attribution_{args.rung}.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1)
    print(f"wrote {OUT / ('attribution_' + args.rung + '.json')}; peak footprint {peak:.0f} MB; {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
