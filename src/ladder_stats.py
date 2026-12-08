"""Summarise the scale ladder from the saved score files alone.

Usage:
    python src/ladder_stats.py

Reads only results/ladder/*_scores.npz and writes results/ladder/summary.json.
Nothing is trained, embedded or scored here. R0 to R4 are the rungs of PLAN.md. Any other
file saved in the same format is listed under post_hoc_controls and enters no verdict.

Scores are higher for in-distribution documents. Per rung, arm and seed I report:
    AUROC against CNN, against Daily Mail, and the publisher mixture
        W_CNN * AUROC_CNN + (1 - W_CNN) * AUROC_DM with W_CNN = 1093 / 11490 = 0.0951,
        which equals the AUROC against a random draw from cnn_dailymail 1.0.0 test.
    FPR95 with upstream's protocol (ood/metrics.py, fpr_and_fdr_at_recall): the threshold
        keeps 95% of the XSum test documents, the rate is the share of OOD documents kept.
    The calibrated version: the threshold is the 5% quantile of the separate XSum
        validation sample (cal); I report the share of OOD documents kept and the share
        of XSum test documents rejected.

Gaps B minus A and C minus A in seed-mean mixture AUROC come with two 95% percentile
intervals from 2,000 bootstrap draws. Both resample the XSum, CNN and Daily Mail test
documents inside their strata, with the same draw for every arm and seed. The second one
also resamples the seeds inside each arm. The training sample is fixed in both. With three
seeds the seed part of that bootstrap is coarse, so I also give a Welch t interval from the
per-seed values alone (documents fixed); it is the widest of the three when seeds differ.

The verdict applies the criteria of PLAN.md to the decision rung (R4, or R3 if R4 is not
complete), with the documents-and-seeds interval.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
from scipy.stats import t as student_t

ROOT = Path(__file__).resolve().parent.parent
LADDER = ROOT / "results" / "ladder"
W_CNN = 1093 / 11490
N_BOOT = 2000
BOOT_SEED = 20261207
RUNG_ORDER = ["R0", "R1", "R2", "R3", "R4"]
SEEDS_FOR_DECISION = 3


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def auroc(id_scores, ood_scores):
    ranks = rankdata(np.concatenate([id_scores, ood_scores]))
    n_id, n_ood = len(id_scores), len(ood_scores)
    return float((ranks[:n_id].sum() - n_id * (n_id + 1) / 2) / (n_id * n_ood))


def fpr95_upstream(id_scores, ood_scores, recall_level=0.95):
    """Port of upstream's FPR95OODMetric.fpr_and_fdr_at_recall, in-distribution positive."""
    y_true = np.concatenate([np.ones(len(id_scores), dtype=bool), np.zeros(len(ood_scores), dtype=bool)])
    y_score = np.concatenate([id_scores, ood_scores])
    order = np.argsort(y_score, kind="mergesort")[::-1]
    y_score, y_true = y_score[order], y_true[order]
    distinct = np.where(np.diff(y_score))[0]
    threshold_idxs = np.r_[distinct, y_true.size - 1]
    tps = np.cumsum(y_true, dtype=np.float64)[threshold_idxs]
    fps = 1 + threshold_idxs - tps
    recall = tps / tps[-1]
    last = tps.searchsorted(tps[-1])
    sl = slice(last, None, -1)
    recall, fps = np.r_[recall[sl], 1], np.r_[fps[sl], 0]
    cutoff = np.argmin(np.abs(recall - recall_level))
    return float(fps[cutoff] / np.sum(~y_true))


def mix(cnn, dm):
    return W_CNN * cnn + (1 - W_CNN) * dm


def run_metrics(s):
    ind, cal, cnn, dm = s["xsum_test"], s["cal"], s["cnn_test"], s["dm_test"]
    thr = float(np.quantile(cal, 0.05))
    a_cnn, a_dm = auroc(ind, cnn), auroc(ind, dm)
    f_cnn, f_dm = fpr95_upstream(ind, cnn), fpr95_upstream(ind, dm)
    k_cnn, k_dm = float(np.mean(cnn >= thr)), float(np.mean(dm >= thr))
    return {
        "auroc_cnn": a_cnn,
        "auroc_dm": a_dm,
        "auroc_mixture": mix(a_cnn, a_dm),
        "fpr95_upstream_cnn": f_cnn,
        "fpr95_upstream_dm": f_dm,
        "fpr95_upstream_mixture": mix(f_cnn, f_dm),
        "cal_threshold": thr,
        "cal_threshold_ood_kept_cnn": k_cnn,
        "cal_threshold_ood_kept_dm": k_dm,
        "cal_threshold_ood_kept_mixture": mix(k_cnn, k_dm),
        "cal_threshold_xsum_test_rejected": float(np.mean(ind < thr)),
    }


def win_matrix(id_scores, ood_scores):
    """K[i, j] = 1 if in-distribution document i scores above OOD document j, 0.5 on a tie."""
    a, b = id_scores[:, None], ood_scores[None, :]
    return (a > b).astype(np.float32) + 0.5 * (a == b).astype(np.float32)


def boot_mixture_auroc(runs, counts):
    """Mixture AUROC of every run under every bootstrap draw: array [draws, runs]."""
    c_id, c_cnn, c_dm = counts
    out = np.zeros((c_id.shape[0], len(runs)))
    for r, s in enumerate(runs):
        a_cnn = np.einsum("bj,bj->b", c_id @ win_matrix(s["xsum_test"], s["cnn_test"]), c_cnn) / (c_id.sum(1) * c_cnn.sum(1))
        a_dm = np.einsum("bj,bj->b", c_id @ win_matrix(s["xsum_test"], s["dm_test"]), c_dm) / (c_id.sum(1) * c_dm.sum(1))
        out[:, r] = mix(a_cnn, a_dm)
    return out


def draw_counts(rng, n, draws):
    counts = np.zeros((draws, n), dtype=np.float32)
    idx = rng.integers(0, n, size=(draws, n))
    for b in range(draws):
        counts[b] = np.bincount(idx[b], minlength=n)
    return counts


def interval(values):
    lo, hi = np.percentile(values, [2.5, 97.5])
    return {"low": float(lo), "high": float(hi), "se": float(np.std(values, ddof=1))}


def welch_interval(x, y):
    """95% t interval for mean(x) - mean(y) from the per-seed values alone (documents fixed)."""
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if len(x) < 2 or len(y) < 2:
        return None
    vx, vy = x.var(ddof=1) / len(x), y.var(ddof=1) / len(y)
    se = float(np.sqrt(vx + vy))
    if se == 0:
        return None
    df = (vx + vy) ** 2 / (vx ** 2 / (len(x) - 1) + vy ** 2 / (len(y) - 1))
    half = float(student_t.ppf(0.975, df)) * se
    diff = float(x.mean() - y.mean())
    return {"low": diff - half, "high": diff + half, "se": se, "df": float(df)}


def summarise_rung(path):
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["meta_json"]))
        data = {k: z[k] for k in z.files if k != "meta_json"}
    splits = ["cal", "xsum_test", "cnn_test", "dm_test"]
    runs = {}
    for key in data:
        if key.startswith("score__"):
            _, run, split = key.split("__")
            runs.setdefault(run, {})[split] = np.asarray(data[key], dtype=np.float64)
    for run, s in runs.items():
        assert sorted(s) == sorted(splits), f"{path.name} {run}: a split is missing"
        for split in splits:
            assert len(s[split]) == len(data[f"ids__{split}"])
            assert np.isfinite(s[split]).all(), f"{path.name} {run} {split}: non-finite scores"

    out = {
        "settings": meta["settings"],
        "n_documents": {split: int(len(data[f"ids__{split}"])) for split in splits},
        "arms": {},
        "references": {},
        "gaps": {},
    }
    by_arm = {}
    for run in sorted(runs):
        if run.startswith("maha"):
            out["references"][run] = run_metrics(runs[run])
        else:
            arm, seed = run.split("_s")
            by_arm.setdefault(arm, []).append((int(seed), run))

    rng = np.random.default_rng(BOOT_SEED)
    n_id, n_cnn, n_dm = (out["n_documents"][k] for k in ("xsum_test", "cnn_test", "dm_test"))
    counts = (draw_counts(rng, n_id, N_BOOT), draw_counts(rng, n_cnn, N_BOOT), draw_counts(rng, n_dm, N_BOOT))
    boot = {}
    for arm, members in sorted(by_arm.items()):
        members.sort()
        per_seed = {str(seed): run_metrics(runs[run]) for seed, run in members}
        keys = [k for k in next(iter(per_seed.values())) if k != "cal_threshold"]
        mean = {k: float(np.mean([m[k] for m in per_seed.values()])) for k in keys}
        diag = {str(seed): meta["runs"][run] for seed, run in members}
        diag_keys = [
            "attention_entropy_step0", "attention_entropy_end", "beta_w_norm_step0", "beta_w_norm_end",
            "final_loss", "seconds_per_step", "peak_footprint_mb",
        ]
        boot[arm] = boot_mixture_auroc([runs[run] for _, run in members], counts)
        n_seeds = len(members)
        seed_draw = rng.integers(0, n_seeds, size=(N_BOOT, n_seeds))
        level_docs = boot[arm].mean(axis=1)
        level_both = np.take_along_axis(boot[arm], seed_draw, axis=1).mean(axis=1)
        out["arms"][arm] = {
            "config": meta["arms"][arm],
            "seeds": [seed for seed, _ in members],
            "per_seed": per_seed,
            "mean": mean,
            "sd_over_seeds_auroc_mixture": float(np.std([m["auroc_mixture"] for m in per_seed.values()], ddof=1)) if n_seeds > 1 else None,
            "auroc_mixture_ci95_documents": interval(level_docs),
            "auroc_mixture_ci95_documents_and_seeds": interval(level_both),
            "diagnostics_mean": {k: float(np.mean([d[k] for d in diag.values()])) for k in diag_keys},
            "diagnostics_max_peak_footprint_mb": float(np.max([d["peak_footprint_mb"] for d in diag.values()])),
            "diagnostics_per_seed": diag,
        }
        boot[arm] = (boot[arm], seed_draw)

    for other in ("B", "C"):
        if other in boot and "A" in boot:
            (b_other, s_other), (b_a, s_a) = boot[other], boot["A"]
            docs = b_other.mean(axis=1) - b_a.mean(axis=1)
            both = np.take_along_axis(b_other, s_other, axis=1).mean(axis=1) - np.take_along_axis(b_a, s_a, axis=1).mean(axis=1)
            m_other, m_a = out["arms"][other]["mean"], out["arms"]["A"]["mean"]
            out["gaps"][f"{other}_minus_A"] = {
                "auroc_mixture": m_other["auroc_mixture"] - m_a["auroc_mixture"],
                "auroc_mixture_ci95_documents": interval(docs),
                "auroc_mixture_ci95_documents_and_seeds": interval(both),
                "auroc_mixture_ci95_seeds_only_welch_t": welch_interval(
                    [m["auroc_mixture"] for m in out["arms"][other]["per_seed"].values()],
                    [m["auroc_mixture"] for m in out["arms"]["A"]["per_seed"].values()],
                ),
                "auroc_cnn": m_other["auroc_cnn"] - m_a["auroc_cnn"],
                "auroc_dm": m_other["auroc_dm"] - m_a["auroc_dm"],
                "fpr95_upstream_mixture": m_other["fpr95_upstream_mixture"] - m_a["fpr95_upstream_mixture"],
                "cal_threshold_ood_kept_mixture": m_other["cal_threshold_ood_kept_mixture"] - m_a["cal_threshold_ood_kept_mixture"],
                "n_seeds": [len(out["arms"][other]["seeds"]), len(out["arms"]["A"]["seeds"])],
            }
    return out


def verdict(rungs):
    def complete(name):
        arms = rungs.get(name, {}).get("arms", {})
        return all(len(arms.get(a, {}).get("seeds", [])) >= SEEDS_FOR_DECISION for a in ("A", "B"))

    decision = "R4" if complete("R4") else ("R3" if complete("R3") else None)
    trend = {
        name: {
            "B_minus_A": rungs[name]["gaps"]["B_minus_A"]["auroc_mixture"],
            "ci95_documents_and_seeds": [
                rungs[name]["gaps"]["B_minus_A"]["auroc_mixture_ci95_documents_and_seeds"]["low"],
                rungs[name]["gaps"]["B_minus_A"]["auroc_mixture_ci95_documents_and_seeds"]["high"],
            ],
            "A": rungs[name]["arms"]["A"]["mean"]["auroc_mixture"],
            "B": rungs[name]["arms"]["B"]["mean"]["auroc_mixture"],
            "seeds": rungs[name]["gaps"]["B_minus_A"]["n_seeds"],
        }
        for name in RUNG_ORDER
        if name in rungs and "B_minus_A" in rungs[name]["gaps"]
    }
    if decision is None:
        return {"decision_rung": None, "coupling": "undecided: neither R4 nor R3 has three seeds of arms A and B", "trend": trend}
    gap = rungs[decision]["gaps"]["B_minus_A"]
    value, low = gap["auroc_mixture"], gap["auroc_mixture_ci95_documents_and_seeds"]["low"]
    if value < 0.003:
        coupling = "dies"
    elif value >= 0.010 and low > 0:
        coupling = "survives"
    else:
        coupling = "shrinks"
    arm_a = rungs[decision]["arms"]["A"]["mean"]["auroc_mixture"]
    high = gap["auroc_mixture_ci95_documents_and_seeds"]["high"]
    welch = gap["auroc_mixture_ci95_seeds_only_welch_t"]
    return {
        "decision_rung": decision,
        "coupling": coupling,
        "rule_applied": (
            "The point estimate decides first: below +0.3 pp is 'dies'. I read 'shrinks' as an estimate of at least "
            "+0.3 pp that is either under +1.0 pp or has an interval touching 0. When the estimate is below +0.3 pp and "
            "the interval also contains 0, both sentences of PLAN.md apply literally and I report 'dies'."
        ),
        "shrinks_clause_also_applies_literally": bool(value < 0.003 and low <= 0 <= high),
        "caution": (
            "With three seeds per arm the intervals are wide. They do not rule out a difference of about 1 pp in either "
            "direction; the seeds-only t interval is given next to the bootstrap ones."
        ),
        "B_minus_A_auroc_mixture": value,
        "ci95_documents_and_seeds": [low, high],
        "ci95_documents": [gap["auroc_mixture_ci95_documents"]["low"], gap["auroc_mixture_ci95_documents"]["high"]],
        "ci95_seeds_only_welch_t": None if welch is None else [welch["low"], welch["high"]],
        "arm_A_auroc_mixture": arm_a,
        "arm_A_reached_0.95": bool(arm_a >= 0.95),
        "paper_regime_note": None if arm_a >= 0.95 else "arm A stays below 0.95, so only the trend across rungs is claimed",
        "issue_worth_filing_on_coupling": bool(coupling == "survives" and arm_a >= 0.95),
        "criteria": "survives: gap >= +1.0 pp and interval above 0; shrinks: +0.3 to +1.0 pp or interval touches 0; dies: below +0.3 pp",
        "trend": trend,
    }


def main():
    files = [LADDER / f"{name}_scores.npz" for name in RUNG_ORDER if (LADDER / f"{name}_scores.npz").exists()]
    if not files:
        print("no score files yet")
        return 1
    rungs = {path.name.split("_")[0]: summarise_rung(path) for path in files}
    # Anything else saved like a rung is a control I added after seeing the ladder.
    control_files = sorted(
        p for p in LADDER.glob("*_scores.npz") if p not in files and not p.name.endswith(".tmp.npz")
    )
    controls = {path.name[: -len("_scores.npz")]: summarise_rung(path) for path in control_files}
    summary = {
        "mixture_weight_cnn": W_CNN,
        "bootstrap": {"draws": N_BOOT, "seed": BOOT_SEED, "strata": ["xsum_test", "cnn_test", "dm_test"]},
        "verdict": verdict(rungs),
        "rungs": rungs,
        "post_hoc_controls": {
            "note": (
                "Not rungs of PLAN.md. I added these after the ladder to separate what changes between R3 and R4 "
                "(batch, sampler, device). They use the fixed arms on the same test documents and enter no verdict."
            ),
            "labels": controls,
            "arm_means_auroc_mixture": {
                name: {arm: a["mean"]["auroc_mixture"] for arm, a in block["arms"].items()} | {"settings": block["settings"]}
                for name, block in {**{k: rungs[k] for k in ("R3", "R4") if k in rungs}, **controls}.items()
            },
        },
        "sha256": {path.name: sha256_file(path) for path in files + control_files},
    }
    with open(LADDER / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)

    print("rung arm seeds  mixture   cnn      dm     fpr95  kept@cal  entropy0>end   |bw|0>end  s/step")
    for name, rung in {**rungs, **controls}.items():
        for arm, a in rung["arms"].items():
            m, d = a["mean"], a["diagnostics_mean"]
            print(
                f"{name}   {arm}   {len(a['seeds'])}     {m['auroc_mixture']:.4f}  {m['auroc_cnn']:.4f}  {m['auroc_dm']:.4f}  "
                f"{m['fpr95_upstream_mixture']:.3f}  {m['cal_threshold_ood_kept_mixture']:.3f}     "
                f"{d['attention_entropy_step0']:.2f}>{d['attention_entropy_end']:.2f}   {d['beta_w_norm_step0']:.0f}>{d['beta_w_norm_end']:.0f}  {d['seconds_per_step']:.3f}"
            )
        for ref, m in rung["references"].items():
            print(f"{name}   {ref:8s} {m['auroc_mixture']:.4f}  {m['auroc_cnn']:.4f}  {m['auroc_dm']:.4f}  {m['fpr95_upstream_mixture']:.3f}  {m['cal_threshold_ood_kept_mixture']:.3f}")
        for gap_name, g in rung["gaps"].items():
            d, b = g["auroc_mixture_ci95_documents"], g["auroc_mixture_ci95_documents_and_seeds"]
            w = g["auroc_mixture_ci95_seeds_only_welch_t"]
            seeds_only = "" if w is None else f", seeds only (t) [{100 * w['low']:+.2f}, {100 * w['high']:+.2f}]"
            print(
                f"{name}   {gap_name}: {100 * g['auroc_mixture']:+.2f} pp, documents [{100 * d['low']:+.2f}, {100 * d['high']:+.2f}], "
                f"documents and seeds [{100 * b['low']:+.2f}, {100 * b['high']:+.2f}]{seeds_only}"
            )
    v = summary["verdict"]
    print("verdict:", json.dumps({k: v[k] for k in v if k != "trend"}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
