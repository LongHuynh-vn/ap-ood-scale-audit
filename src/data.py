"""Draw the fixed document samples for the scale audit and write them as manifests.

Usage:
    python src/data.py

Output, all under cache/manifest/:
    train.jsonl      20,000 XSum train documents in a fixed random order.
                     A rung with N training documents uses the first N lines.
    cal.jsonl        500 XSum validation documents (fixes the 5% rejection threshold).
    val_id.jsonl     500 other XSum validation documents (exploratory work only).
    xsum_test.jsonl  1,000 XSum test documents.
    cnn_test.jsonl   300 documents from the CNN block of cnn_dailymail 1.0.0 test.
    dm_test.jsonl    700 documents from the Daily Mail block of the same split.
    val_ood.jsonl    500 cnn_dailymail 1.0.0 validation documents (exploratory work only).
    meta.json        seed, split sizes, sampled row numbers, publisher block check,
                     short and duplicate document counts, SHA-256 of every manifest.

Each manifest line is a JSON object with exactly two keys, "id" and "text".
For cnn_dailymail the id is prefixed with the split name so that ids stay unique.

I sample uniformly and apply no length filter, because upstream does not filter either
(create_embeddings.py shuffles the whole split and takes the first n).
My earlier reduced run took the first documents with at least 80 words instead.

The splits are streamed, so nothing large is stored outside this folder. I draw the row
numbers first from the published split sizes and then check those sizes during the pass.
"""
import hashlib
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np

SEED = 20261207
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "cache" / "manifest"

XSUM = "EdinburghNLP/xsum"
CNNDM = "abisee/cnn_dailymail"
CNNDM_CONFIG = "1.0.0"

# Published split sizes. The pass below fails if a split has a different number of rows.
SIZES = {
    "xsum_train": 204045,
    "xsum_validation": 11332,
    "xsum_test": 11334,
    "cnndm_validation": 13368,
    "cnndm_test": 11490,
}
# In cnn_dailymail 1.0.0 test the first 1,093 rows are CNN and the other 10,397 are Daily Mail.
N_CNN_BLOCK = 1093

N_TRAIN, N_CAL, N_VAL_ID, N_XSUM_TEST = 20000, 500, 500, 1000
N_CNN, N_DM, N_VAL_OOD = 300, 700, 500


def draw_rows():
    """Return {manifest name: (source key, row numbers in manifest order)}."""
    def rng(k):
        return np.random.default_rng([SEED, k])

    train = rng(0).permutation(SIZES["xsum_train"])[:N_TRAIN]
    val = rng(1).permutation(SIZES["xsum_validation"])[: N_CAL + N_VAL_ID]
    test = rng(2).permutation(SIZES["xsum_test"])[:N_XSUM_TEST]
    cnn = rng(3).permutation(N_CNN_BLOCK)[:N_CNN]
    dm = N_CNN_BLOCK + rng(4).permutation(SIZES["cnndm_test"] - N_CNN_BLOCK)[:N_DM]
    val_ood = rng(5).permutation(SIZES["cnndm_validation"])[:N_VAL_OOD]
    return {
        "train": ("xsum_train", train),
        "cal": ("xsum_validation", val[:N_CAL]),
        "val_id": ("xsum_validation", val[N_CAL:]),
        "xsum_test": ("xsum_test", test),
        "cnn_test": ("cnndm_test", cnn),
        "dm_test": ("cnndm_test", dm),
        "val_ood": ("cnndm_validation", val_ood),
    }


def stream_split(source):
    """Yield (row number, id, text) for every row of one source split."""
    from datasets import load_dataset

    if source.startswith("xsum_"):
        split = source[len("xsum_"):]
        ds = load_dataset(XSUM, split=split, streaming=True)
        column, prefix = "document", ""
    else:
        split = source[len("cnndm_"):]
        ds = load_dataset(CNNDM, CNNDM_CONFIG, split=split, streaming=True)
        column, prefix = "article", f"cnndm-{split}-"
    for row_number, row in enumerate(ds):
        yield row_number, prefix + str(row["id"]), row[column] or ""


def publisher_marks(text):
    """Cheap publisher cues, used only to check the CNN and Daily Mail blocks."""
    head = text[:400]
    cnn = "(CNN)" in head or "CNN" in head[:60]
    dm = (
        head.lstrip().startswith("By .")
        or "PUBLISHED:" in head
        or "Daily Mail" in head
        or "MailOnline" in head
        or "Mail Online" in head
    )
    return cnn, dm


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def text_key(text):
    return hashlib.sha256(" ".join(text.split()).encode("utf-8")).hexdigest()


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    rows = draw_rows()

    # For each source split, which row goes to which manifest position.
    wanted = {}
    for name, (source, numbers) in rows.items():
        table = wanted.setdefault(source, {})
        for position, number in enumerate(numbers.tolist()):
            assert number not in table, "a row was drawn twice"
            table[number] = (name, position)

    picked = {name: [None] * len(numbers) for name, (_, numbers) in rows.items()}
    block_check = {}
    for source, table in wanted.items():
        count = 0
        marks = []
        for number, doc_id, text in stream_split(source):
            count += 1
            if source == "cnndm_test":
                marks.append(publisher_marks(text))
            if number in table:
                name, position = table[number]
                picked[name][position] = {"id": doc_id, "text": text}
        assert count == SIZES[source], f"{source}: expected {SIZES[source]} rows, saw {count}"
        print(f"{source}: {count} rows read, {len(table)} kept ({time.time() - t0:.0f}s)", flush=True)
        if source == "cnndm_test":
            marks = np.array(marks, dtype=bool)
            first, rest = marks[:N_CNN_BLOCK], marks[N_CNN_BLOCK:]
            cnn_rows = np.nonzero(marks[:, 0] & ~marks[:, 1])[0]
            dm_rows = np.nonzero(marks[:, 1] & ~marks[:, 0])[0]
            block_check = {
                "rows_0_to_1092_cnn_cue_rate": float(first[:, 0].mean()),
                "rows_0_to_1092_daily_mail_cue_rate": float(first[:, 1].mean()),
                "rows_1093_on_cnn_cue_rate": float(rest[:, 0].mean()),
                "rows_1093_on_daily_mail_cue_rate": float(rest[:, 1].mean()),
                "last_row_with_cnn_cue_only": int(cnn_rows.max()) if len(cnn_rows) else None,
                "first_row_with_daily_mail_cue_only": int(dm_rows.min()) if len(dm_rows) else None,
                "n_cnn_cue_only_rows_after_1092": int((cnn_rows >= N_CNN_BLOCK).sum()),
                "n_daily_mail_cue_only_rows_before_1093": int((dm_rows < N_CNN_BLOCK).sum()),
            }
            print("publisher block check:", json.dumps(block_check), flush=True)

    meta = {
        "seed": SEED,
        "sources": {"xsum": XSUM, "cnn_dailymail": [CNNDM, CNNDM_CONFIG]},
        "split_sizes_checked": SIZES,
        "cnn_block_rows": [0, N_CNN_BLOCK],
        "daily_mail_block_rows": [N_CNN_BLOCK, SIZES["cnndm_test"]],
        "publisher_block_check": block_check,
        "manifests": {},
    }
    train_keys = None
    for name, docs in picked.items():
        assert all(d is not None for d in docs), f"{name}: a drawn row was not found"
        ids = [d["id"] for d in docs]
        assert len(set(ids)) == len(ids), f"{name}: ids are not unique"
        path = OUT / f"{name}.jsonl"
        with open(path, "w", encoding="utf-8") as f:
            for d in docs:
                f.write(json.dumps(d, ensure_ascii=False) + "\n")
        words = np.array([len(d["text"].split()) for d in docs])
        keys = {text_key(d["text"]) for d in docs}
        if name == "train":
            train_keys = keys
        meta["manifests"][name] = {
            "source": rows[name][0],
            "n": len(docs),
            "rows": rows[name][1].tolist(),
            "sha256": sha256_file(path),
            "words_median": float(np.median(words)),
            "n_empty": int((words == 0).sum()),
            "n_under_10_words": int((words < 10).sum()),
            "n_distinct_texts": len(keys),
            "n_texts_also_in_train": None if name == "train" else len(keys & train_keys),
        }
        print(name, {k: v for k, v in meta["manifests"][name].items() if k != "rows"}, flush=True)

    with open(OUT / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
    print(f"done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    sys.exit(main())
