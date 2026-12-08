"""Train and score the unsupervised AP-OOD arms on one rung of the scale ladder.

Usage:
    python src/fit.py --rung R0 --arms A B --seeds 0 1 2 [--device auto|mps|cpu]
        [--n-train N] [--batch B] [--padded] [--maha] [--max-seconds 1100]

Rungs (PLAN.md): R0 1,200 documents at 192 tokens, batch 64; R1 1,200 at 512; R2 5,000 at
512; R3 20,000 at 512; R4 as R3 with the largest batch that fits and upstream's fit loop.
The table below keeps the target batch of 256 for R4. On my 24 GiB laptop that went to
5.4 GB (CPU) and the limit was 5 GB, so I ran R4 with --batch 192 --device cpu --padded,
which peaks at 4.4 GB. The first call writes the rung's settings to
cache/detectors/<rung>/rung.json and later calls must use the same ones.
Arms: A paper (init_std 1, beta 0.25, lr 0.01), B small init (init_std 1/sqrt(D), beta 2,
lr 0.01), C step only (init_std 1, beta 0.25, lr 0.08).

What is pinned from upstream (method/ap_ood.py, method/ap-ood.yaml and the summarization
override): the ap_ood.APOOD class with 256 heads and 4 queries, dot similarity, the
normaliser on, AdamW with weight decay 0, CosineAnnealingLR over 1,000 steps, the loss
mean(detector(x, mask)), the mean fitted afterwards with partial_fit_mean over every
training document in order, and the score -detector(x, mask) in eval mode.

The two samplers:
    replacement  random indices with replacement, as in my earlier reduced run (R0 to R3)
    epoch        upstream's DataLoader(shuffle=True, drop_last=True): a fresh permutation
                 per epoch, cut into full batches (R4)

One call trains every (arm, seed) of the rung that is not finished yet, one after the
other, and stops cleanly once --max-seconds has passed. A run in progress is checkpointed
every 250 steps and continues from there. Finished pieces:
    cache/detectors/<rung>/<arm>_s<seed>.pt   state dict with the mean buffers, config, diagnostics
    cache/scores/<rung>/<arm>_s<seed>.npz     scores of cal, xsum_test, cnn_test, dm_test
    results/ladder/<rung>_scores.npz          everything above for the rung in one file
--maha adds the mean-pooled Mahalanobis reference (upstream's plain inverse covariance,
and the Ledoit-Wolf version my earlier reduced run used).

Controls outside PLAN.md get their own name with --label and are stored like a rung under
that name, so they never mix with a rung:
    --rung R3 --label R3cpu --device cpu                 R3 retrained on the CPU (device)
    --rung R3 --label R3epoch --sampler epoch            R3 with upstream's sampler (sampler)
ladder_stats.py lists them as post hoc controls and uses them in no verdict.
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import aplib

RUNGS = {
    "R0": {"n_train": 1200, "max_len": 192, "batch": 64, "sampler": "replacement"},
    "R1": {"n_train": 1200, "max_len": 512, "batch": 64, "sampler": "replacement"},
    "R2": {"n_train": 5000, "max_len": 512, "batch": 64, "sampler": "replacement"},
    "R3": {"n_train": 20000, "max_len": 512, "batch": 64, "sampler": "replacement"},
    "R4": {"n_train": 20000, "max_len": 512, "batch": 256, "sampler": "epoch"},
}
ARMS = {
    "A": {"init_std": 1.0, "beta": 0.25, "lr": 0.01},
    "B": {"init_std": "feature_dim", "beta": 2.0, "lr": 0.01},
    "C": {"init_std": 1.0, "beta": 0.25, "lr": 0.08},
}
N_STEPS = 1000
EVAL_SPLITS = ["cal", "xsum_test", "cnn_test", "dm_test"]
W_CNN = 1093 / 11490
FOOTPRINT_LIMIT_MB = 5000.0
RESULTS = aplib.ROOT / "results" / "ladder"


def rung_settings(args):
    """The rung's settings, written down on first use so that later calls cannot drift."""
    settings = dict(RUNGS[args.rung])
    if args.n_train is not None:
        settings["n_train"] = args.n_train
    if args.batch is not None:
        settings["batch"] = args.batch
    if args.sampler is not None:
        settings["sampler"] = args.sampler
    settings["n_steps"] = N_STEPS
    path = aplib.CACHE / "detectors" / args.label / "rung.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        with open(path, encoding="utf-8") as f:
            stored = json.load(f)
        assert stored == settings, f"{args.label} was started with {stored}, not {settings}"
    else:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(settings, f, indent=1)
    return settings


def diagnostics(det, x, mask):
    return {
        "attention_entropy": aplib.attention_entropy(det, x, mask),
        "beta_w_norm": float(det.beta * det.params.detach().norm().item()),
    }


def train_run(settings, arm, seed, train, device, padded, ckpt_path):
    arm_cfg = ARMS[arm]
    det_cfg = {
        "feature_dim": train.dim,
        "n_heads": train.dim // 4,
        "n_queries": 4,
        "beta": arm_cfg["beta"],
        "init_std": arm_cfg["init_std"],
        "similarity": "dot",
        "normalization": True,
    }
    np.random.seed(seed)
    torch.manual_seed(seed)
    det = aplib.make_detector(det_cfg, padded=padded).to(device)  # initialised on the CPU, then moved
    opt = torch.optim.AdamW(det.parameters(), lr=arm_cfg["lr"], weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=settings["n_steps"])
    rng = np.random.RandomState(seed)
    n, batch = train.n, settings["batch"]
    perm, pos = None, n
    diag_x, diag_mask = train.batch_on(range(min(64, n)), device)

    step, losses, seconds, pending = 0, [], 0.0, None
    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        det.load_state_dict(ckpt["det"])
        opt.load_state_dict(ckpt["opt"])
        sched.load_state_dict(ckpt["sched"])
        rng.set_state(ckpt["rng"])
        perm, pos, pending = ckpt["perm"], ckpt["pos"], ckpt.get("pending")
        step, losses, seconds, start = ckpt["step"], ckpt["losses"], ckpt["seconds"], ckpt["start"]
        print(f"  continuing from step {step}", flush=True)
    else:
        start = diagnostics(det, diag_x, diag_mask)

    def save_ckpt():
        tmp = ckpt_path.with_suffix(".tmp")
        torch.save(
            {
                "det": {k: v.detach().cpu() for k, v in det.state_dict().items()},
                "opt": opt.state_dict(),
                "sched": sched.state_dict(),
                "rng": rng.get_state(),
                "perm": perm,
                "pos": pos,
                "pending": pending,
                "step": step,
                "losses": losses,
                "seconds": seconds,
                "start": start,
            },
            tmp,
        )
        os.replace(tmp, ckpt_path)

    def draw():
        nonlocal perm, pos
        if settings["sampler"] == "replacement":
            return rng.randint(0, n, size=batch)
        if pos + batch > n:
            perm, pos = rng.permutation(n), 0
        idx = perm[pos : pos + batch]
        pos += batch
        return idx

    # One reader thread fetches the next batch from disk while the current step computes.
    # The indices are still drawn here, in order, so the batches do not depend on timing.
    reader = ThreadPoolExecutor(max_workers=1)
    if pending is None:
        pending = draw()
    future = reader.submit(train.batch, pending, True)

    det.train()
    peak_seen = 0.0
    t_last = time.time()
    while step < settings["n_steps"]:
        x, mask = future.result()
        if step + 1 < settings["n_steps"]:
            pending = draw()
            future = reader.submit(train.batch, pending, True)
        x, mask = x.to(device).float(), mask.to(device)
        loss = det(x, mask).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        value = float(loss.item())
        if not np.isfinite(value):
            raise RuntimeError(f"loss is not finite at step {step}")
        losses.append(value)
        step += 1
        del x, mask, loss
        aplib.rest(device, step)
        now = time.time()
        seconds += now - t_last
        t_last = now
        if step in (20, 500):
            fp_now, fp_peak = aplib.footprint_mb()
            note = aplib.thermal_note()
            peak_seen = max(peak_seen, fp_peak)
            print(f"  step {step}: loss {value:.4f}, {seconds / step:.3f} s/step, footprint {fp_now:.0f} MB (peak {fp_peak:.0f} MB); {note}", flush=True)
            if fp_peak > FOOTPRINT_LIMIT_MB or aplib.cpu_is_limited(note):
                raise SystemExit("stopping: over the footprint limit or the CPU is speed limited")
            t_last = time.time()
        if step % 250 == 0 and step < settings["n_steps"]:
            save_ckpt()
            t_last = time.time()
            if aplib.past_stop_time():
                raise SystemExit("stopping: past the stop time, the run continues from its checkpoint")

    reader.shutdown(wait=False)
    t_mean = time.time()
    aplib.fit_mean(det, train, batch_docs=min(batch, 64), device=device)
    det.eval()
    end = diagnostics(det, diag_x, diag_mask)
    _, fp_peak = aplib.footprint_mb()
    diag = {
        "arm": arm,
        "seed": seed,
        "lr": arm_cfg["lr"],
        "class": "PaddedAPOOD" if padded else "APOOD",
        "device": str(device),
        "attention_entropy_step0": start["attention_entropy"],
        "attention_entropy_end": end["attention_entropy"],
        "beta_w_norm_step0": start["beta_w_norm"],
        "beta_w_norm_end": end["beta_w_norm"],
        "loss_step0": losses[0],
        "final_loss": float(np.mean(losses[-50:])),
        "last_loss": losses[-1],
        "seconds_per_step": seconds / settings["n_steps"],
        "mean_fit_seconds": time.time() - t_mean,
        "peak_footprint_mb": max(peak_seen, fp_peak),
    }
    return det, det_cfg, diag, losses


def pooled(max_len, name, n):
    """Mean-pooled embeddings of the first n documents of a split, cached on disk."""
    path = aplib.CACHE / "pooled" / f"L{max_len}" / f"{name}.npy"
    if path.exists():
        stored = np.load(path)
        if len(stored) >= n:
            return stored[:n]
    values = aplib.open_split(aplib.split_dir(max_len, name), limit=n).mean_pooled()
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, values)
    return values


def ledoit_wolf(centered):
    """Ledoit-Wolf shrinkage towards a scaled identity, the same estimate as scikit-learn's."""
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


def mahalanobis(settings, out_path):
    """Mean-pooled Mahalanobis fitted on the rung's training documents (float64)."""
    train = pooled(settings["max_len"], "train", settings["n_train"])
    mean = train.mean(axis=0)
    centered = train - mean
    cov = centered.T @ centered / (len(train) - 1)  # upstream method/mahalanobis.py
    precision = np.linalg.inv(cov)
    cov_lw, shrinkage = ledoit_wolf(centered)
    precision_lw = np.linalg.inv(cov_lw)
    out = {"info_json": np.array(json.dumps({"n_train": len(train), "ledoit_wolf_shrinkage": shrinkage, "cov_condition": float(np.linalg.cond(cov))}))}
    for name in EVAL_SPLITS:
        split = aplib.open_split(aplib.split_dir(settings["max_len"], name))
        z = pooled(settings["max_len"], name, split.n) - mean
        out[f"ids__{name}"] = np.array(split.ids)
        out[f"score__maha__{name}"] = -np.einsum("bf,bf->b", z @ precision, z)
        out[f"score__maha_lw__{name}"] = -np.einsum("bf,bf->b", z @ precision_lw, z)
    np.savez(out_path, **out)


def quick_view(scores):
    """Mixture AUROC and upstream FPR95 of one run, only for the log line."""
    ind, cnn, dm = scores["xsum_test"], scores["cnn_test"], scores["dm_test"]
    a_cnn, a_dm = aplib.auroc(ind, cnn), aplib.auroc(ind, dm)
    thr = np.sort(ind)[::-1][int(round(0.95 * len(ind)))]
    fpr = W_CNN * np.mean(cnn > thr) + (1 - W_CNN) * np.mean(dm > thr)
    return f"AUROC cnn {a_cnn:.4f} dm {a_dm:.4f} mixture {W_CNN * a_cnn + (1 - W_CNN) * a_dm:.4f}, FPR95 {fpr:.3f}"


def assemble(rung, settings):
    """Collect every finished run of the rung into results/ladder/<rung>_scores.npz."""
    score_dir = aplib.CACHE / "scores" / rung
    out, runs, ids = {}, {}, {}
    for path in sorted(score_dir.glob("*.npz")):
        if path.stem.endswith(".tmp"):
            continue
        with np.load(path, allow_pickle=False) as z:
            for name in EVAL_SPLITS:
                these = z[f"ids__{name}"]
                if name in ids:
                    assert (ids[name] == these).all(), f"{path.name}: ids differ from the other runs"
                ids[name] = these
            if path.stem == "maha":
                for key in z.files:
                    if key.startswith("score__"):
                        out[key] = z[key]
                runs["maha"] = json.loads(str(z["info_json"]))
            else:
                for name in EVAL_SPLITS:
                    out[f"score__{path.stem}__{name}"] = z[f"score__{name}"]
                runs[path.stem] = json.loads(str(z["diag_json"]))
    if not runs:
        return
    for name in EVAL_SPLITS:
        out[f"ids__{name}"] = ids[name]
    meta = {
        "rung": rung,
        "settings": settings,
        "arms": ARMS,
        "runs": runs,
        "score_sign": "higher = more in-distribution (minus the AP-OOD loss, minus the squared Mahalanobis distance)",
        "upstream_commit": aplib.UPSTREAM_COMMIT,
        "mixture_weight_cnn": W_CNN,
    }
    out["meta_json"] = np.array(json.dumps(meta))
    RESULTS.mkdir(parents=True, exist_ok=True)
    tmp = RESULTS / f"{rung}_scores.tmp.npz"
    np.savez(tmp, **out)
    os.replace(tmp, RESULTS / f"{rung}_scores.npz")
    print(f"assembled {RESULTS / (rung + '_scores.npz')} with {sorted(runs)}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rung", required=True, choices=list(RUNGS))
    ap.add_argument("--arms", nargs="*", default=["A", "B"], choices=list(ARMS))
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    ap.add_argument("--device", default="auto")
    ap.add_argument("--n-train", type=int, default=None)
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--padded", action="store_true", help="use the padded similarity override")
    ap.add_argument("--maha", action="store_true", help="also compute the Mahalanobis reference")
    ap.add_argument("--max-seconds", type=float, default=1100.0)
    ap.add_argument("--sampler", choices=["replacement", "epoch"], default=None, help="only for controls")
    ap.add_argument("--label", default=None, help="store a control under this name instead of the rung's")
    args = ap.parse_args()
    args.label = args.label or args.rung
    if args.label == args.rung:
        assert args.sampler is None, "a sampler override is only for a control stored under its own --label"

    torch.set_num_threads(3)
    t0 = time.time()
    device = aplib.pick_device(args.device)
    settings = rung_settings(args)
    det_dir = aplib.CACHE / "detectors" / args.label
    score_dir = aplib.CACHE / "scores" / args.label
    score_dir.mkdir(parents=True, exist_ok=True)
    print(f"{args.label}: {settings}, device {device}, class {'PaddedAPOOD' if args.padded else 'APOOD'}", flush=True)

    todo = [(arm, seed) for seed in args.seeds for arm in args.arms if not (score_dir / f"{arm}_s{seed}.npz").exists()]
    train = evals = None
    stopped = False
    for arm, seed in todo:
        if time.time() - t0 > args.max_seconds or aplib.past_stop_time():
            stopped = True
            break
        if train is None:
            train = aplib.open_split(aplib.split_dir(settings["max_len"], "train"), limit=settings["n_train"])
            evals = {name: aplib.open_split(aplib.split_dir(settings["max_len"], name)) for name in EVAL_SPLITS}
        name = f"{arm}_s{seed}"
        det_path = det_dir / f"{name}.pt"
        print(f"{args.label} {name}: start at {time.time() - t0:.0f}s", flush=True)
        if det_path.exists():
            det = aplib.load_detector(det_path).to(device)
            diag = det.audit_extra["diagnostics"]
        else:
            det, det_cfg, diag, losses = train_run(settings, arm, seed, train, device, args.padded, det_dir / f"{name}.ckpt")
            extra = {"rung": args.label, "settings": settings, "arm": ARMS[arm], "diagnostics": diag, "losses": losses}
            aplib.save_detector(det_path, det, det_cfg, extra)
        out, scores = {}, {}
        for split_name, split in evals.items():
            ids, values = aplib.score_split(det, split, batch_docs=32, device=device)
            out[f"ids__{split_name}"] = np.array(ids)
            out[f"score__{split_name}"] = values
            scores[split_name] = values
        out["diag_json"] = np.array(json.dumps(diag))
        tmp = score_dir / f"{name}.tmp.npz"
        np.savez(tmp, **out)
        os.replace(tmp, score_dir / f"{name}.npz")
        print(
            f"{args.label} {name}: {quick_view(scores)}; entropy {diag['attention_entropy_step0']:.3f} to {diag['attention_entropy_end']:.3f}, "
            f"|beta w| {diag['beta_w_norm_step0']:.0f} to {diag['beta_w_norm_end']:.0f}, final loss {diag['final_loss']:.4f}, "
            f"{diag['seconds_per_step']:.3f} s/step, peak {diag['peak_footprint_mb']:.0f} MB",
            flush=True,
        )
        del det
        if device.type == "mps":
            torch.mps.empty_cache()

    if args.maha and not (score_dir / "maha.npz").exists() and not stopped:
        mahalanobis(settings, score_dir / "maha.npz")
        print(f"{args.label}: Mahalanobis reference done at {time.time() - t0:.0f}s", flush=True)
    assemble(args.label, settings)
    print(f"{args.label}: {'stopped at the time budget, run again to continue' if stopped else 'nothing left to do'} ({time.time() - t0:.0f}s)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
