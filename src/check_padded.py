"""Check the padded similarity override against the upstream class, and time one step.

Usage:
    python src/check_padded.py compare --max-len 512 --batch 16 [--out results/ladder/padded_check_L512.json]
    python src/check_padded.py bench --cls upstream|padded --device cpu|mps --max-len 512 --batch 64 --steps 12

compare
    Takes real training batches, builds the upstream APOOD on the CPU as the reference and
    compares three other ways of computing the same thing: the padded subclass on the CPU,
    the upstream class on MPS and the padded subclass on MPS. For arms A and B it reports
    the largest absolute difference in the training loss, in the gradient of the queries
    and in the eval-mode scores after the mean was fitted on the same batch.

bench
    Runs a few AdamW steps on random training batches and prints seconds per step, the
    share spent on reading the batch, and the peak footprint. One setting per call, so
    the footprint belongs to that setting alone.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import aplib

ARMS = {
    "A": {"init_std": 1.0, "beta": 0.25},
    "B": {"init_std": "feature_dim", "beta": 2.0},
}


def config(arm, dim):
    return {"feature_dim": dim, "n_heads": dim // 4, "n_queries": 4, "similarity": "dot", "normalization": True, **ARMS[arm]}


def build(arm, dim, padded, device, seed=0):
    torch.manual_seed(seed)
    return aplib.make_detector(config(arm, dim), padded=padded).to(device)


def loss_grad_scores(det, x, mask):
    det.train()
    det.zero_grad()
    loss = det(x, mask).mean()
    loss.backward()
    grad = det.params.grad.detach().cpu().double()
    with torch.no_grad():
        det.reset_mean()
        det.partial_fit_mean(x, mask)
        det.eval()
        scores = (-det(x, mask)).cpu().double()
    return float(loss.item()), grad, scores


def compare(args):
    train = aplib.open_split(aplib.split_dir(args.max_len, "train"), limit=args.limit)
    rng = np.random.RandomState(0)
    ways = [("padded_cpu", True, "cpu")]
    if torch.backends.mps.is_available():
        ways += [("upstream_mps", False, "mps"), ("padded_mps", True, "mps")]
    report = {"max_len": args.max_len, "batch": args.batch, "n_batches": args.batches, "reference": "upstream APOOD on the CPU", "arms": {}}
    for arm in ARMS:
        worst = {name: {"loss": 0.0, "grad": 0.0, "grad_rel": 0.0, "score": 0.0} for name, _, _ in ways}
        ref_scale = {"loss": 0.0, "grad": 0.0, "score": 0.0}
        for _ in range(args.batches):
            idx = rng.randint(0, train.n, size=args.batch)
            x, mask = train.batch(idx)
            ref = loss_grad_scores(build(arm, train.dim, False, "cpu"), x.clone(), mask)
            ref_scale["loss"] = max(ref_scale["loss"], abs(ref[0]))
            ref_scale["grad"] = max(ref_scale["grad"], float(ref[1].abs().max()))
            ref_scale["score"] = max(ref_scale["score"], float(ref[2].abs().max()))
            for name, padded, device in ways:
                try:
                    got = loss_grad_scores(build(arm, train.dim, padded, device), x.clone().to(device), mask.to(device))
                except Exception as error:  # a way that cannot run is reported, not hidden
                    worst[name]["error"] = repr(error)[:300]
                    continue
                w = worst[name]
                w["loss"] = max(w["loss"], abs(got[0] - ref[0]))
                w["grad"] = max(w["grad"], float((got[1] - ref[1]).abs().max()))
                w["grad_rel"] = max(w["grad_rel"], float((got[1] - ref[1]).abs().max() / ref[1].abs().max()))
                w["score"] = max(w["score"], float((got[2] - ref[2]).abs().max()))
                if device == "mps":
                    torch.mps.empty_cache()
        report["arms"][arm] = {"reference_max_abs": ref_scale, "max_abs_diff": worst}
        print(arm, json.dumps(report["arms"][arm]), flush=True)
    _, peak = aplib.footprint_mb()
    report["peak_footprint_mb"] = peak
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=1)
    print(f"peak footprint {peak:.0f} MB", flush=True)


def bench(args):
    device = torch.device(args.device)
    train = aplib.open_split(aplib.split_dir(args.max_len, "train"), limit=args.limit)
    det = build(args.arm, train.dim, args.cls == "padded", device)
    opt = torch.optim.AdamW(det.parameters(), lr=0.01, weight_decay=0.0)
    rng = np.random.RandomState(0)
    det.train()
    t_read, t_step = [], []
    for step in range(args.steps):
        t0 = time.time()
        x, mask = train.batch_on(rng.randint(0, train.n, size=args.batch), device)
        t1 = time.time()
        loss = det(x, mask).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        value = float(loss.item())
        t2 = time.time()
        t_read.append(t1 - t0)
        t_step.append(t2 - t0)
        aplib.rest(device, step)
        if step == 1:
            now, peak = aplib.footprint_mb()
            print(f"step 1: loss {value:.4f}, tokens wide {x.shape[1]}, footprint {now:.0f} MB (peak {peak:.0f} MB)", flush=True)
    now, peak = aplib.footprint_mb()
    skip = min(2, args.steps - 1)
    print(
        f"{args.cls} on {args.device}, L{args.max_len}, batch {args.batch}, arm {args.arm}: "
        f"{np.mean(t_step[skip:]):.3f} s/step (reading {np.mean(t_read[skip:]):.3f} s), "
        f"last loss {value:.4f}, peak footprint {peak:.0f} MB; {aplib.thermal_note()}",
        flush=True,
    )


def main():
    torch.set_num_threads(3)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)
    c = sub.add_parser("compare")
    c.add_argument("--max-len", type=int, default=192)
    c.add_argument("--batch", type=int, default=64)
    c.add_argument("--batches", type=int, default=3)
    c.add_argument("--limit", type=int, default=1200)
    c.add_argument("--out", default=None)
    b = sub.add_parser("bench")
    b.add_argument("--cls", choices=["upstream", "padded"], required=True)
    b.add_argument("--device", choices=["cpu", "mps"], required=True)
    b.add_argument("--max-len", type=int, default=192)
    b.add_argument("--batch", type=int, default=64)
    b.add_argument("--steps", type=int, default=12)
    b.add_argument("--arm", choices=list(ARMS), default="A")
    b.add_argument("--limit", type=int, default=1200)
    args = ap.parse_args()
    compare(args) if args.mode == "compare" else bench(args)


if __name__ == "__main__":
    main()
