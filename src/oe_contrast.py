"""AP-OOD with outlier exposure on C4, as the contrast for the quote test.

Usage:
    python src/oe_contrast.py manifest [--n 3000]
        streams allenai/c4 (en, train) and writes the first n non-empty documents to
        cache/manifest/c4_aux.jsonl; embed it with embed.py into cache/emb/L<len>/c4_aux
    python src/oe_contrast.py fit --rung R0 [--seeds 0 1 2] [--device auto] [--max-seconds 1100]
        trains the detectors and writes cache/detectors_oe/<rung>/OE_s<seed>.pt

The unsupervised detectors react to the quote convention. In my earlier reduced run the
detector trained with auxiliary outliers hardly did. This script trains that detector on
the training documents of a rung, so that score_variants.py can put it through the same
variants (--detector-dir cache/detectors_oe/<rung> --arms OE --out-name <rung>oe).

Pinned from upstream (method/ap_ood_oe.py, method/ap-ood-oe.yaml and the summarization
input override): the ap_ood.APOOD class with 256 heads and 4 queries, beta 1,
init_std 1/sqrt(D), no normaliser, AdamW lr 0.01 without weight decay, cosine schedule
over 1,000 steps, lamb 1, the loss
    mean(score of the XSum half) + lamb * mean(-log(1 - exp(-score of the C4 half)))
with the batch mean taken over the XSum half only, both loaders shuffled per epoch with
the last short batch dropped, the C4 set repeated to the length of the XSum set, and the
mean fitted afterwards over every training document.

What differs from upstream: 3,000 C4 documents instead of 10,000, and they are the first
3,000 non-empty documents of the C4 stream in the order it is served, not a shuffled
draw as upstream takes. A step holds half the rung's batch from each source (upstream:
512 and 512). I use aplib.PaddedAPOOD, which builds the same similarity tensor with less
memory.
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

N_STEPS = 1000
LAMB = 1.0
CONFIG = {"n_queries": 4, "beta": 1.0, "init_std": "feature_dim", "similarity": "dot", "normalization": False}
AUX_MANIFEST = aplib.CACHE / "manifest" / "c4_aux.jsonl"
FOOTPRINT_LIMIT_MB = 5000.0


def write_aux_manifest(n):
    from datasets import load_dataset

    ds = load_dataset("allenai/c4", "en", split="train", streaming=True)
    docs = []
    for k, row in enumerate(ds):
        text = (row["text"] or "").strip()
        if text:
            docs.append({"id": f"c4-en-train-{k}", "text": text})
        if len(docs) == n:
            break
    AUX_MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    with open(AUX_MANIFEST, "w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    print(f"{AUX_MANIFEST}: {len(docs)} documents, SHA-256 {aplib.sha256_file(AUX_MANIFEST)}")


def joint_batch(train, aux, idx_id, idx_aux, device):
    """One batch with the XSum documents first, padded to the longer of the two halves."""
    x1, m1 = train.batch(idx_id, half=True)
    x2, m2 = aux.batch(idx_aux, half=True)
    width = max(x1.shape[1], x2.shape[1])

    def widen(x, m):
        if x.shape[1] == width:
            return x, m
        return (torch.nn.functional.pad(x, (0, 0, 0, width - x.shape[1])),
                torch.nn.functional.pad(m, (0, width - m.shape[1])))

    x1, m1 = widen(x1, m1)
    x2, m2 = widen(x2, m2)
    x = torch.cat([x1, x2]).to(device).float()
    mask = torch.cat([m1, m2]).to(device)
    is_id = torch.cat([torch.ones(len(idx_id)), torch.zeros(len(idx_aux))]).bool().to(device)
    return x, mask, is_id


def train_one(seed, train, aux, half_batch, device, ckpt_path):
    cfg = dict(CONFIG, feature_dim=train.dim, n_heads=train.dim // CONFIG["n_queries"])
    np.random.seed(seed)
    torch.manual_seed(seed)
    det = aplib.make_detector(cfg, padded=True).to(device)
    opt = torch.optim.AdamW(det.parameters(), lr=0.01, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=N_STEPS)
    rng = np.random.RandomState(seed)
    n_id = train.n
    n_aux_repeated = aux.n * (n_id // aux.n + 1) if aux.n < n_id else aux.n
    steps_per_epoch = n_id // half_batch
    step, losses, seconds = 0, [], 0.0
    perm_id = perm_aux = None
    pos = steps_per_epoch
    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        det.load_state_dict(ckpt["det"])
        opt.load_state_dict(ckpt["opt"])
        sched.load_state_dict(ckpt["sched"])
        rng.set_state(ckpt["rng"])
        perm_id, perm_aux, pos = ckpt["perm_id"], ckpt["perm_aux"], ckpt["pos"]
        step, losses, seconds = ckpt["step"], ckpt["losses"], ckpt["seconds"]
        print(f"  continuing from step {step}", flush=True)

    def save_ckpt():
        tmp = ckpt_path.with_suffix(".tmp")
        torch.save({"det": {k: v.detach().cpu() for k, v in det.state_dict().items()}, "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "rng": rng.get_state(), "perm_id": perm_id, "perm_aux": perm_aux,
                    "pos": pos, "step": step, "losses": losses, "seconds": seconds}, tmp)
        os.replace(tmp, ckpt_path)

    det.train()
    peak_seen = 0.0
    t_last = time.time()
    while step < N_STEPS:
        if pos >= steps_per_epoch:
            perm_id = rng.permutation(n_id)
            perm_aux = rng.permutation(n_aux_repeated) % aux.n
            pos = 0
        idx_id = perm_id[pos * half_batch:(pos + 1) * half_batch]
        idx_aux = perm_aux[pos * half_batch:(pos + 1) * half_batch]
        pos += 1
        x, mask, is_id = joint_batch(train, aux, idx_id, idx_aux, device)
        scores = det(x, mask, use_for_mean=is_id)
        id_loss = scores[:len(idx_id)].mean()
        aux_loss = (-torch.log(1 - torch.exp(-scores[len(idx_id):]))).mean()
        loss = id_loss + LAMB * aux_loss
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        value = float(loss.item())
        if not np.isfinite(value):
            raise RuntimeError(f"loss is not finite at step {step}")
        losses.append(value)
        step += 1
        del x, mask, scores, loss
        aplib.rest(device, step)
        now = time.time()
        seconds += now - t_last
        t_last = now
        if step in (20, 500):
            fp_now, fp_peak = aplib.footprint_mb()
            note = aplib.thermal_note()
            peak_seen = max(peak_seen, fp_peak)
            print(f"  step {step}: loss {value:.4f}, {seconds / step:.3f} s/step, footprint {fp_now:.0f} MB (peak {fp_peak:.0f} MB)", flush=True)
            if fp_peak > FOOTPRINT_LIMIT_MB or aplib.cpu_is_limited(note):
                save_ckpt()
                raise SystemExit("stopping: over the footprint limit or the CPU is speed limited")
            t_last = time.time()
        if step % 250 == 0 and step < N_STEPS:
            save_ckpt()
            t_last = time.time()
            if aplib.past_stop_time():
                raise SystemExit("stopping: past the stop time, the run continues from its checkpoint")

    aplib.fit_mean(det, train, batch_docs=min(2 * half_batch, 64), device=device)
    det.eval()
    _, fp_peak = aplib.footprint_mb()
    diag = {"seed": seed, "half_batch": half_batch, "n_aux": aux.n, "lamb": LAMB, "loss_step0": losses[0],
            "final_loss": float(np.mean(losses[-50:])), "seconds_per_step": seconds / N_STEPS,
            "peak_footprint_mb": max(peak_seen, fp_peak), "device": str(device), "class": "PaddedAPOOD"}
    return det, cfg, diag, losses


def fit(args):
    torch.set_num_threads(3)
    t0 = time.time()
    device = aplib.pick_device(args.device)
    with open(aplib.CACHE / "detectors" / args.rung / "rung.json", encoding="utf-8") as f:
        settings = json.load(f)
    out_dir = aplib.CACHE / "detectors_oe" / args.rung
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "rung.json", "w", encoding="utf-8") as f:
        json.dump(settings, f, indent=1)
    half_batch = int(settings["batch"]) // 2
    train = aplib.open_split(aplib.split_dir(settings["max_len"], "train"), limit=settings["n_train"])
    aux = aplib.open_split(aplib.split_dir(settings["max_len"], "c4_aux"))
    assert aux.meta["manifest_sha256"] == aplib.sha256_file(AUX_MANIFEST)
    print(f"{args.rung}: {settings}, {aux.n} C4 documents, {half_batch} + {half_batch} per step, device {device}", flush=True)
    for seed in args.seeds:
        path = out_dir / f"OE_s{seed}.pt"
        if path.exists():
            continue
        if time.time() - t0 > args.max_seconds or aplib.past_stop_time():
            print("stopped at the time budget, run again to continue", flush=True)
            return 0
        print(f"{args.rung} OE_s{seed}: start at {time.time() - t0:.0f}s", flush=True)
        det, cfg, diag, losses = train_one(seed, train, aux, half_batch, device, out_dir / f"OE_s{seed}.ckpt")
        aplib.save_detector(path, det, cfg, {"rung": args.rung, "settings": settings, "diagnostics": diag, "losses": losses})
        print(f"{args.rung} OE_s{seed}: loss {diag['loss_step0']:.4f} to {diag['final_loss']:.4f}, "
              f"{diag['seconds_per_step']:.3f} s/step, peak {diag['peak_footprint_mb']:.0f} MB", flush=True)
        del det
        if device.type == "mps":
            torch.mps.empty_cache()
    print(f"{args.rung}: nothing left to do ({time.time() - t0:.0f}s)", flush=True)
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    m = sub.add_parser("manifest")
    m.add_argument("--n", type=int, default=3000)
    f = sub.add_parser("fit")
    f.add_argument("--rung", required=True)
    f.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    f.add_argument("--device", default="auto")
    f.add_argument("--max-seconds", type=float, default=1100.0)
    args = ap.parse_args()
    if args.command == "manifest":
        write_aux_manifest(args.n)
        return 0
    return fit(args)


if __name__ == "__main__":
    sys.exit(main())
