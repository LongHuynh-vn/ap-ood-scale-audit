"""Embed a manifest with the Pegasus-XSum encoder and store the valid-token embeddings.

Usage:
    python src/embed.py --manifest cache/manifest/xsum_test.jsonl --max-len 512 \
        --out cache/emb/L512/xsum_test [--limit N] [--device auto|mps|cpu] \
        [--chunk-docs 200] [--batch-docs 16] [--max-seconds 1100]

What it pins from upstream (task/summarization.py, config_shared/model/pegasus.yaml):
    PegasusTokenizer of google/pegasus-xsum with truncation=True and max_length=L, so a
    192-token document is truncated at encode time and ends with </s>; it is never a prefix
    of the 512-token encoding. The embedding is the encoder's last_hidden_state in fp32.
    The valid tokens are the ones with attention_mask 1, which includes the final </s>.

What differs from upstream:
    I pad each batch to its longest document instead of to max_length. Padded positions
    are masked in the encoder, so the valid-token embeddings are the same up to rounding;
    the first batch of every run measures the difference and writes it to meta.json.
    I store fp16, upstream stores bfloat16. I load only the encoder weights.

Output directory (one set of files per chunk of --chunk-docs documents, manifest order):
    c00000.emb.npy   float16 [tokens in chunk, 1024], valid tokens only, documents back to back
    c00000.tok.npy   int32   [tokens in chunk], the token ids
    c00000.ids.json  list of document ids
    c00000.len.npy   int32   [documents in chunk], valid tokens per document (written last)
    meta.json        manifest path and SHA-256, max_len, chunk_docs, n_docs embedded so far

A chunk is finished once its .len.npy exists, and a finished chunk is skipped, so the script
can be stopped and started again. It stops cleanly after the chunk that crosses the
--max-seconds budget, or once its footprint passes 4.3 GB (on MPS the footprint creeps up
over a long run); run the same command again to continue. Read the result with
aplib.open_split.
"""
import argparse
import gc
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

MODEL = "google/pegasus-xsum"
FOOTPRINT_LIMIT_MB = 5000.0
FOOTPRINT_SOFT_LIMIT_MB = 4300.0


def load_encoder(device, local_files_only=False):
    from transformers import PegasusModel, PegasusTokenizer

    tok = PegasusTokenizer.from_pretrained(MODEL, local_files_only=local_files_only)
    try:
        full = PegasusModel.from_pretrained(MODEL, dtype=torch.float32, local_files_only=local_files_only)
    except TypeError:
        full = PegasusModel.from_pretrained(MODEL, torch_dtype=torch.float32, local_files_only=local_files_only)
    enc = full.get_encoder()
    del full
    gc.collect()
    enc = enc.float().eval().to(device)
    for p in enc.parameters():
        p.requires_grad_(False)
    return tok, enc


def pad_batch(token_lists, pad_id, width=None):
    width = max(len(t) for t in token_lists) if width is None else width
    ids = np.full((len(token_lists), width), pad_id, dtype=np.int64)
    att = np.zeros((len(token_lists), width), dtype=np.int64)
    for r, t in enumerate(token_lists):
        ids[r, : len(t)] = t
        att[r, : len(t)] = 1
    return torch.from_numpy(ids), torch.from_numpy(att)


@torch.no_grad()
def encode(enc, device, token_lists, pad_id, width=None):
    """Return a list with one fp32 array [valid tokens, dim] per document."""
    ids, att = pad_batch(token_lists, pad_id, width)
    hidden = enc(input_ids=ids.to(device), attention_mask=att.to(device)).last_hidden_state
    hidden = hidden.float().cpu().numpy()
    return [hidden[r, : len(t)] for r, t in enumerate(token_lists)]


def save_atomic(path, array):
    tmp = path.with_name(path.name + ".tmp.npy")
    np.save(tmp, array)
    os.replace(tmp, path)


def write_meta(out, meta):
    tmp = out / "meta.json.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
    os.replace(tmp, out / "meta.json")


def chunk_done(out, c, n_expected):
    path = out / f"c{c:05d}.len.npy"
    return path.exists() and len(np.load(path)) == n_expected


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--max-len", type=int, required=True, choices=[192, 512])
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=None, help="embed only the first N manifest lines")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--chunk-docs", type=int, default=200)
    ap.add_argument("--batch-docs", type=int, default=16)
    ap.add_argument("--max-seconds", type=float, default=1100.0)
    ap.add_argument("--local-files-only", action="store_true", help="require google/pegasus-xsum in the local HF cache")
    args = ap.parse_args()

    torch.set_num_threads(3)
    t0 = time.time()
    device = aplib.pick_device(args.device)
    manifest = Path(args.manifest).resolve()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)

    docs = []
    with open(manifest, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                docs.append(json.loads(line))
            if args.limit is not None and len(docs) >= args.limit:
                break
    n = len(docs)
    n_chunks = (n + args.chunk_docs - 1) // args.chunk_docs
    sizes = [min(args.chunk_docs, n - c * args.chunk_docs) for c in range(n_chunks)]

    meta = {}
    if (out / "meta.json").exists():
        with open(out / "meta.json", encoding="utf-8") as f:
            meta = json.load(f)
        assert meta["max_len"] == args.max_len and meta["chunk_docs"] == args.chunk_docs, "settings differ from the stored split"
        assert meta["manifest_sha256"] == aplib.sha256_file(manifest), "the manifest changed since this split was started"
    meta.update(
        {
            "manifest": str(manifest),
            "manifest_sha256": aplib.sha256_file(manifest),
            "model": MODEL,
            "tokenizer": "PegasusTokenizer, truncation=True, max_length=max_len",
            "embedding": "encoder last_hidden_state, fp32, stored as fp16, valid tokens only (attention_mask 1, includes </s>)",
            "padding": "longest document in the batch",
            "max_len": args.max_len,
            "chunk_docs": args.chunk_docs,
            "torch": torch.__version__,
        }
    )

    def n_done():
        total = 0
        for c in range(n_chunks):
            if not chunk_done(out, c, sizes[c]):
                break
            total += sizes[c]
        return total

    todo = [c for c in range(n_chunks) if not chunk_done(out, c, sizes[c])]
    meta["n_docs"] = max(int(meta.get("n_docs", 0)), n_done())
    write_meta(out, meta)
    if not todo:
        print(f"{out}: all {n} documents are embedded already", flush=True)
        return 0

    tok, enc = load_encoder(device, local_files_only=args.local_files_only)
    pad_id = tok.pad_token_id
    print(f"encoder on {device} after {time.time() - t0:.1f}s; {len(todo)} of {n_chunks} chunks to do", flush=True)

    batches_seen = 0
    docs_seen = 0
    t_enc = time.time()
    finished = True
    for c in todo:
        rows = docs[c * args.chunk_docs : c * args.chunk_docs + sizes[c]]
        encoded = tok([d["text"] for d in rows], truncation=True, max_length=args.max_len)["input_ids"]
        order = np.argsort([len(t) for t in encoded], kind="stable")
        parts = [None] * len(rows)
        for start in range(0, len(rows), args.batch_docs):
            idx = order[start : start + args.batch_docs]
            batch = [encoded[i] for i in idx]
            arrays = encode(enc, device, batch, pad_id)
            if batches_seen == 0:
                # How much does padding to max_length, as upstream does, change the valid tokens?
                full = encode(enc, device, batch, pad_id, width=args.max_len)
                diff = max(float(np.abs(a - b).max()) for a, b in zip(arrays, full))
                scale = float(np.mean([np.abs(a).mean() for a in arrays]))
                meta["padding_check"] = {"max_abs_diff_fp32": diff, "mean_abs_value": scale, "device": str(device)}
                print(f"padding check: max abs diff {diff:.3e} against mean abs value {scale:.3e}", flush=True)
                del full
            for i, a in zip(idx, arrays):
                parts[i] = a.astype(np.float16)
            batches_seen += 1
            docs_seen += len(idx)
            aplib.rest(device, batches_seen)
            if batches_seen == 20:
                now, peak = aplib.footprint_mb()
                note = aplib.thermal_note()
                print(f"after 20 batches: footprint {now:.0f} MB (peak {peak:.0f} MB); {note}", flush=True)
                if peak > FOOTPRINT_LIMIT_MB or aplib.cpu_is_limited(note):
                    print("stopping: over the footprint limit or the CPU is speed limited", flush=True)
                    return 2
        lens = np.array([len(t) for t in encoded], dtype=np.int32)
        assert all(p.shape[0] == l for p, l in zip(parts, lens))
        stem = out / f"c{c:05d}"
        save_atomic(stem.with_suffix(".emb.npy"), np.concatenate(parts, axis=0))
        save_atomic(stem.with_suffix(".tok.npy"), np.concatenate([np.asarray(t, dtype=np.int32) for t in encoded]))
        with open(stem.with_suffix(".ids.json.tmp"), "w", encoding="utf-8") as f:
            json.dump([d["id"] for d in rows], f)
        os.replace(stem.with_suffix(".ids.json.tmp"), stem.with_suffix(".ids.json"))
        save_atomic(stem.with_suffix(".len.npy"), lens)
        meta["n_docs"] = max(int(meta.get("n_docs", 0)), n_done())
        write_meta(out, meta)
        rate = docs_seen / (time.time() - t_enc)
        print(f"chunk {c + 1}/{n_chunks} saved, {rate:.1f} docs/s, mean valid tokens {lens.mean():.0f}, {time.time() - t0:.0f}s", flush=True)
        del parts, arrays
        gc.collect()
        if device.type == "mps":
            torch.mps.empty_cache()
        # The GPU allocator keeps blocks for every batch shape it has seen, so the footprint
        # creeps up over a long run. A fresh process starts low again.
        now, _ = aplib.footprint_mb()
        too_big = now > FOOTPRINT_SOFT_LIMIT_MB
        if c != todo[-1] and (too_big or time.time() - t0 > args.max_seconds or aplib.past_stop_time()):
            if too_big:
                print(f"footprint {now:.0f} MB is over the soft limit", flush=True)
            finished = False
            break

    now, peak = aplib.footprint_mb()
    print(
        f"{'finished' if finished else 'stopped at the time or footprint budget, run again to continue'}: "
        f"{meta['n_docs']} of {n} documents embedded, peak footprint {peak:.0f} MB, {time.time() - t0:.0f}s",
        flush=True,
    )
    del enc
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()
    return 0


if __name__ == "__main__":
    sys.exit(main())
