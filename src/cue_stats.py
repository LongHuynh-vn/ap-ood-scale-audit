"""How much of each surface cue is inside the first 192 and the first 512 tokens.

Usage:
    python src/cue_stats.py

Tokenizer only, no encoder. For the evaluation documents and their variants
(see variants.py) I tokenise exactly as embed.py does, at 192 and at 512 tokens, and count

    the standalone "▁" token (id 110), which is what the builder's " ." turns into,
    the opening single quote tokens "▁'" (1034) and "▁‘" (402),
    the opening double quote tokens '▁"' (198) and "▁“" (185),

per document and per source. A score that is nothing but minus one of these counts gives
the AUROC that the cue alone could buy, which is my reference for "the cue is available".
Whether a detector uses it is a separate question that only the embeddings can answer.

I also work out which documents each transform changes inside the truncated input. Only
those need new embeddings, so I write them to cache/manifest/variants/<name>.L<len>.jsonl
together with up to 20 unchanged documents marked "sentinel". The sentinels are embedded
a second time on purpose: they show how much a score moves when nothing in the text moved.

Output: results/quotes/cue_stats.json
"""
import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import aplib
from variants import MANIFEST, PARENT, VARIANTS, read_manifest, sha256_file, write_manifest

OUT = aplib.ROOT / "results" / "quotes" / "cue_stats.json"
LENGTHS = (192, 512)
W_CNN = 1093 / 11490          # share of CNN in cnn_dailymail 1.0.0 test
N_SENTINELS = 20

SPACE_TOKEN = 110             # "▁" on its own
OPEN_SINGLE = (1034, 402)     # "▁'" and "▁‘"
OPEN_DOUBLE = (198, 185)      # '▁"' and "▁“"

# PARENT (from variants.py): variant name -> the split it is compared with
BASES = ("xsum_test", "cnn_test", "dm_test")


def manifest_path(name):
    return (VARIANTS if name in PARENT else MANIFEST) / f"{name}.jsonl"


def count(tokens, wanted):
    wanted = np.atleast_1d(wanted)
    return np.array([int(np.isin(t, wanted).sum()) for t in tokens])


def describe(tokens, wanted):
    c = count(tokens, wanted)
    n = np.array([len(t) for t in tokens])
    return {
        "per_doc": float(c.mean()),
        "share_of_docs_with_one": float((c > 0).mean()),
        "per_100_tokens": float(100 * c.sum() / n.sum()),
    }


def cue_auroc(id_tokens, cnn_tokens, dm_tokens, wanted):
    """AUROC of the score 'minus the number of cue tokens', XSum as the positive class."""
    s_id = -count(id_tokens, wanted)
    a_cnn = aplib.auroc(s_id, -count(cnn_tokens, wanted))
    a_dm = aplib.auroc(s_id, -count(dm_tokens, wanted))
    return {"cnn": a_cnn, "dm": a_dm, "mixture": W_CNN * a_cnn + (1 - W_CNN) * a_dm}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--local-files-only", action="store_true", help="require google/pegasus-xsum in the local HF cache")
    args = ap.parse_args()

    from transformers import PegasusTokenizer

    tok = PegasusTokenizer.from_pretrained("google/pegasus-xsum", local_files_only=args.local_files_only)
    assert tok.convert_ids_to_tokens([SPACE_TOKEN, *OPEN_SINGLE, *OPEN_DOUBLE]) == \
        ["▁", "▁'", "▁‘", '▁"', "▁“"]

    names = list(BASES) + list(PARENT)
    docs = {name: read_manifest(manifest_path(name)) for name in names}
    for name, parent in PARENT.items():
        assert [d["id"] for d in docs[name]] == [d["id"] for d in docs[parent]]

    report = {"w_cnn": W_CNN, "tokens": {"space": SPACE_TOKEN, "open_single": OPEN_SINGLE, "open_double": OPEN_DOUBLE},
              "manifests": {name: sha256_file(manifest_path(name)) for name in names}}
    for max_len in LENGTHS:
        tokens = {
            name: [np.asarray(t, dtype=np.int32) for t in
                   tok([d["text"] for d in docs[name]], truncation=True, max_length=max_len)["input_ids"]]
            for name in names
        }
        r = report[f"L{max_len}"] = {"splits": {}, "changed": {}, "cue_only_auroc": {}}
        for name in names:
            n = np.array([len(t) for t in tokens[name]])
            r["splits"][name] = {
                "n_docs": len(n),
                "mean_tokens": float(n.mean()),
                "share_truncated": float((n == max_len).mean()),
                "space_token": describe(tokens[name], SPACE_TOKEN),
                "open_single": describe(tokens[name], OPEN_SINGLE),
                "open_double": describe(tokens[name], OPEN_DOUBLE),
            }
        for name, parent in PARENT.items():
            changed = np.array([not np.array_equal(a, b) for a, b in zip(tokens[name], tokens[parent])])
            text_changed = np.array([d["changed"] for d in docs[name]])
            assert not (changed & ~text_changed).any()
            sentinels = np.nonzero(~changed)[0][:N_SENTINELS]
            keep = sorted(set(np.nonzero(changed)[0].tolist()) | set(sentinels.tolist()))
            sub = [{"id": docs[name][i]["id"], "text": docs[name][i]["text"],
                    "sentinel": bool(not changed[i])} for i in keep]
            path = VARIANTS / f"{name}.L{max_len}.jsonl"
            write_manifest(path, sub)
            r["changed"][name] = {
                "compared_with": parent,
                "n_docs": len(changed),
                "n_text_changed": int(text_changed.sum()),
                "n_changed_inside_input": int(changed.sum()),
                "n_sentinels": int(len(sentinels)),
                "to_embed": str(path.relative_to(aplib.ROOT)),
                "to_embed_sha256": sha256_file(path),
            }
        x, xs = tokens["xsum_test"], tokens["xsum_test_d2s"]
        r["cue_only_auroc"] = {
            "space_token": {
                "raw": cue_auroc(x, tokens["cnn_test"], tokens["dm_test"], SPACE_TOKEN),
                "repaired": cue_auroc(x, tokens["cnn_test_rep"], tokens["dm_test_rep"], SPACE_TOKEN),
            },
            "open_single": {
                "repaired": cue_auroc(x, tokens["cnn_test_rep"], tokens["dm_test_rep"], OPEN_SINGLE),
                "ood_single_to_double": cue_auroc(x, tokens["cnn_test_rep_s2d"], tokens["dm_test_rep_s2d"], OPEN_SINGLE),
                "id_double_to_single": cue_auroc(xs, tokens["cnn_test_rep"], tokens["dm_test_rep"], OPEN_SINGLE),
                "crossed": cue_auroc(xs, tokens["cnn_test_rep_s2d"], tokens["dm_test_rep_s2d"], OPEN_SINGLE),
            },
        }

        print(f"\n== {max_len} tokens")
        print(f"{'split':22s} {'tokens':>7s} {'trunc':>6s} | {'▁ /doc':>7s} {'docs':>5s} {'/100':>5s} | "
              f"{'open sgl':>8s} {'docs':>5s} | {'open dbl':>8s} {'docs':>5s}")
        for name in names:
            s = r["splits"][name]
            print(f"{name:22s} {s['mean_tokens']:7.1f} {s['share_truncated']:6.2f} | "
                  f"{s['space_token']['per_doc']:7.2f} {s['space_token']['share_of_docs_with_one']:5.2f} "
                  f"{s['space_token']['per_100_tokens']:5.2f} | "
                  f"{s['open_single']['per_doc']:8.2f} {s['open_single']['share_of_docs_with_one']:5.2f} | "
                  f"{s['open_double']['per_doc']:8.2f} {s['open_double']['share_of_docs_with_one']:5.2f}")
        for name, c in r["changed"].items():
            print(f"{name:22s} changed inside the input: {c['n_changed_inside_input']:4d} of {c['n_docs']} "
                  f"(text changed in {c['n_text_changed']}), {c['n_sentinels']} sentinels")
        for cue, arms in r["cue_only_auroc"].items():
            for arm, a in arms.items():
                print(f"cue-only AUROC {cue:12s} {arm:22s} cnn {a['cnn']:.4f}  dm {a['dm']:.4f}  mixture {a['mixture']:.4f}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1)
    print("\nreport:", OUT)


if __name__ == "__main__":
    main()
