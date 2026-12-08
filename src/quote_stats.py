"""Quote and builder-space effects per rung, from the saved per-document scores only.

Usage:
    python src/quote_stats.py [--draws 2000]

Reads results/quotes/R*_scores.npz (written by score_variants.py) and nothing else, and
writes results/quotes/summary.json. No detector, embedding or text file is opened here.

Conventions
    score          higher = more in-distribution
    threshold      per detector, the 5% quantile of its scores on the 500 unmodified
                   calibration documents; a document is rejected below it. On the
                   unmodified test documents this threshold does not reject exactly 5%,
                   so "before" is always the measured rate.
    test threshold the upstream convention instead: the threshold that keeps 95% of the
                   unmodified XSum test documents (FPR95). Quantities that use it carry
                   "_test_thr" or "fpr95" in their name.
    mixture AUROC  0.0951 x AUROC against CNN + 0.9049 x AUROC against Daily Mail, the
                   publisher shares of cnn_dailymail 1.0.0 test; XSum test is the
                   positive class
    arm value      the mean over the arm's seeds of the per-seed statistic

Effects, each in percentage points
    fr_changed_rise     false rejection of the XSum test documents that the change
                        " to ' touched, after minus before, at the calibrated threshold
    fr_all_rise         the same over all XSum test documents
    fr_changed_rise_test_thr, fr_all_rise_test_thr   the same at the test threshold
    dm_auroc_drop       Daily Mail AUROC on repaired text minus after ' to "
    dm_auroc_drop_fold  the same when the curly apostrophes left inside words are made
                        straight as well
    mixture_drop_ood    mixture AUROC on repaired text minus after ' to " on CNN and Daily Mail
    mixture_drop_id     mixture AUROC on repaired text minus after " to ' on XSum
    mixture_drop_crossed  repaired text minus both swaps at once
    dm_accept_rise      share of Daily Mail documents accepted at the calibrated
                        threshold, after ' to " minus before
    dm_fpr95_rise       the same at the test threshold (upstream's FPR95)
    builder_raw_minus_repaired  mixture AUROC on the released text minus on repaired text

Placebo edits (variants.py): for each one, on the XSum test documents that both the
placebo and the real swap changed inside the input, false rejection before, after the
placebo and after the real swap, the swap minus the placebo (the part of the rise that
is specific to the single-quote convention), the mean score shift in units of the
standard deviation of the unmodified XSum test scores, and the mixture AUROC drop.

A natural control with no edited text: Daily Mail AUROC separately for the articles with
and without a single speech mark inside the input (dm_auroc_no_marks_*,
dm_auroc_with_marks_*).

Three 95% intervals per effect, from the same 2,000 bootstrap draws
    ci_docs            documents resampled inside XSum test, CNN and Daily Mail, the
                       trained detectors held fixed; the draw is shared by all arms and
                       variants, so it is paired over documents
    ci_docs_seeds      the same, and the seeds of the arm resampled as well
    ci_docs_seeds_cal  the same, and the 500 calibration documents resampled too, so the
                       calibrated threshold moves with them (equal to ci_docs_seeds for
                       quantities that use no calibrated threshold)
PLAN.md asks for intervals over documents and seeds, so the verdict uses ci_docs_seeds.
"""
import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
FOLDER = ROOT / "results" / "quotes"
W_CNN = 1093 / 11490
SEED = 20261207

ID_NAMES = {"raw": "xsum_test", "d2s": "xsum_test_d2s"}
OOD_NAMES = {
    "cnn_raw": "cnn_test", "cnn_rep": "cnn_test_rep", "cnn_s2d": "cnn_test_rep_s2d",
    "dm_raw": "dm_test", "dm_rep": "dm_test_rep", "dm_s2d": "dm_test_rep_s2d",
    "dm_fold": "dm_test_rep_s2d_fold",
}
PLACEBOS = {
    "curly_double": "xsum_test_dcurly", "curly_single": "xsum_test_scurly",
    "marks_deleted": "xsum_test_nomarks", "comma_to_semicolon": "xsum_test_semi",
    "comma_to_semicolon_same_count": "xsum_test_semi_doc",
}
# The criteria of PLAN.md, in percentage points.
PLAN = {
    "quotes_survive": {"fr_changed_rise": 5.0, "dm_auroc_drop": 2.0},
    "quotes_die": {"fr_changed_rise": 2.0, "dm_auroc_drop": 1.0},
    "builder_matters": {"builder_raw_minus_repaired": 1.0},
    "decision_arm": "A",
    "decision_rung_order": ["R4", "R3"],
}


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def comparisons(id_scores, ood_scores):
    """[n_id, n_ood] with 1 where the XSum document scores higher, one half for a tie."""
    a, b = id_scores[:, None], ood_scores[None, :]
    return (a > b).astype(np.float32) + 0.5 * (a == b).astype(np.float32)


def draw_weights(rng, n, draws):
    return (rng.multinomial(n, np.full(n, 1.0 / n), size=draws) / n).astype(np.float32)


def interval(values):
    return [float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))]


def share_below(scores, thr, weights, subset=None, inclusive=False):
    """Weighted share of documents below a threshold, per draw.

    thr is one number or one number per draw. subset restricts the share to some
    documents. inclusive counts a score equal to the threshold as below it.
    """
    sub = np.ones(len(scores), dtype=np.float32) if subset is None else subset.astype(np.float32)
    if np.ndim(thr) == 0:
        below = ((scores <= thr) if inclusive else (scores < thr)).astype(np.float32)
        return (weights @ (below * sub)) / (weights @ sub)
    s, t = scores[None, :], np.asarray(thr)[:, None]
    below = ((s <= t) if inclusive else (s < t)).astype(np.float32) * sub[None, :]
    return (weights * below).sum(axis=1) / (weights @ sub)


def test_threshold(scores):
    """Upstream's FPR95 threshold: the score at rank round(0.95 n) from the top."""
    return float(np.sort(scores)[::-1][int(round(0.95 * len(scores)))])


def test_threshold_draws(scores, weights):
    """The same threshold on every resampled set of test documents."""
    order = np.argsort(-scores, kind="stable")
    mass = np.cumsum(weights[:, order], axis=1)
    k = np.argmax(mass >= 0.95 - 1e-6, axis=1)
    return scores[order][np.minimum(k + 1, len(scores) - 1)]


class Arm:
    """Per-seed statistics of one arm on one rung: point values and bootstrap draws."""

    def __init__(self, z, detectors, weights, seed_weights, cal_rows):
        self.z, self.detectors = z, detectors
        self.wx, self.wc, self.wd = weights
        self.seed_weights, self.cal_rows = seed_weights, cal_rows
        self.changed = z["changed__xsum_test_d2s"]
        # Daily Mail documents with a single speech mark inside the input (the swap changed them)
        self.dm_marks = z["changed__dm_test_rep_s2d"]
        self.placebos = {k: v for k, v in PLACEBOS.items() if f"changed__{v}" in z}
        self.has_fold = "changed__dm_test_rep_s2d_fold" in z
        self.point, self.draws, self.draws_cal = {}, {}, {}
        for det in detectors:
            self._one(det)

    def _put(self, key, point, draws, draws_cal=None):
        self.point.setdefault(key, []).append(float(point))
        self.draws.setdefault(key, []).append(np.asarray(draws, dtype=np.float64))
        self.draws_cal.setdefault(key, []).append(np.asarray(draws if draws_cal is None else draws_cal, dtype=np.float64))

    def _rate(self, key, scores, thr, thr_cal, weights, subset=None):
        """A rejection rate at the calibrated threshold, fixed and resampled."""
        one = np.full((1, len(scores)), 1.0 / len(scores), dtype=np.float32)
        self._put(key, share_below(scores, thr, one, subset)[0],
                  share_below(scores, thr, weights, subset), share_below(scores, thr_cal, weights, subset))

    def _rate_test(self, key, scores, thr, thr_draws, weights, subset=None):
        """A rejection rate at the test threshold, which moves with the resampled test documents."""
        one = np.full((1, len(scores)), 1.0 / len(scores), dtype=np.float32)
        self._put(key, share_below(scores, thr, one, subset, inclusive=True)[0],
                  share_below(scores, thr_draws, weights, subset, inclusive=True))

    def _one(self, det):
        z = self.z
        cal = z[f"score__{det}__cal"]
        thr = float(np.quantile(cal, 0.05))
        thr_cal = np.quantile(cal[self.cal_rows], 0.05, axis=1)
        raw = z[f"score__{det}__xsum_test"]
        thr_t, thr_t_draws = test_threshold(raw), test_threshold_draws(raw, self.wx)
        self.point.setdefault("threshold", []).append(thr)
        self.point.setdefault("test_threshold", []).append(thr_t)
        sd = float(raw.std())
        ids = {k: z[f"score__{det}__{name}"] for k, name in ID_NAMES.items()}
        oods = {k: z[f"score__{det}__{name}"] for k, name in OOD_NAMES.items() if f"score__{det}__{name}" in z}
        ch, un = self.changed, ~self.changed
        for ik, s_id in ids.items():
            for ok, s_ood in oods.items():
                c = comparisons(s_id, s_ood)
                w_ood = self.wc if ok.startswith("cnn") else self.wd
                self._put(f"auroc__{ik}__{ok}", c.mean(), ((self.wx @ c) * w_ood).sum(axis=1))
                if ik == "raw" and ok in ("dm_raw", "dm_rep", "dm_s2d"):
                    # the natural control: Daily Mail articles with and without speech
                    # marks inside the input, no text edited for the first two
                    for label, sub in (("marks", self.dm_marks), ("nomarks", ~self.dm_marks)):
                        s = sub.astype(np.float32)
                        self._put(f"aurocsub__{label}__{ok}", c[:, sub].mean(),
                                  ((self.wx @ c) * w_ood * s).sum(axis=1) / (w_ood @ s))
            for label, subset in (("all", None), ("changed", ch), ("unchanged", un)):
                self._rate(f"fr_{label}__{ik}", s_id, thr, thr_cal, self.wx, subset)
                self._rate_test(f"frT_{label}__{ik}", s_id, thr_t, thr_t_draws, self.wx, subset)
        for ok, s_ood in oods.items():
            w_ood = self.wc if ok.startswith("cnn") else self.wd
            one = np.full((1, len(s_ood)), 1.0 / len(s_ood), dtype=np.float32)
            self._put(f"accept__{ok}", 1 - share_below(s_ood, thr, one)[0],
                      1 - share_below(s_ood, thr, w_ood), 1 - share_below(s_ood, thr_cal, w_ood))
            self._put(f"fpr95__{ok}", 1 - share_below(s_ood, thr_t, one, inclusive=True)[0],
                      1 - share_below(s_ood, thr_t_draws, w_ood, inclusive=True))
        for pk, name in self.placebos.items():
            s_p = z[f"score__{det}__{name}"]
            both = ch & z[f"changed__{name}"]
            for label, s in (("before", raw), ("placebo", s_p), ("swap", ids["d2s"])):
                self._rate(f"pfr__{pk}__{label}", s, thr, thr_cal, self.wx, both)
            b = both.astype(np.float32)
            for label, s in (("placebo", s_p), ("swap", ids["d2s"])):
                shift = ((s - raw) / sd).astype(np.float32)
                self._put(f"pshift__{pk}__{label}", shift[both].mean(), (self.wx @ (shift * b)) / (self.wx @ b))
            for ok in ("cnn_rep", "dm_rep"):
                c = comparisons(s_p, oods[ok])
                self._put(f"auroc__{pk}__{ok}", c.mean(), ((self.wx @ c) * (self.wc if ok == "cnn_rep" else self.wd)).sum(axis=1))

    def combine(self, terms):
        """A linear combination of base statistics: point per seed, arm point, the intervals."""
        per_seed = sum(w * np.array(self.point[k]) for k, w in terms.items())
        draws = sum(w * np.stack(self.draws[k]) for k, w in terms.items())          # [seeds, draws]
        draws_cal = sum(w * np.stack(self.draws_cal[k]) for k, w in terms.items())
        return {
            "point": float(per_seed.mean()),
            "per_seed": [float(v) for v in per_seed],
            "ci_docs": interval(draws.mean(axis=0)),
            "ci_docs_seeds": interval((self.seed_weights * draws.T).sum(axis=1)),
            "ci_docs_seeds_cal": interval((self.seed_weights * draws_cal.T).sum(axis=1)),
        }


def mixture(id_key, cnn_key, dm_key):
    return {f"auroc__{id_key}__{cnn_key}": W_CNN, f"auroc__{id_key}__{dm_key}": 1 - W_CNN}


def minus(a, b):
    out = dict(a)
    for k, w in b.items():
        out[k] = out.get(k, 0.0) - w
    return out


LEVELS = {
    "fr_all_before": {"fr_all__raw": 1}, "fr_all_after": {"fr_all__d2s": 1},
    "fr_changed_before": {"fr_changed__raw": 1}, "fr_changed_after": {"fr_changed__d2s": 1},
    "fr_unchanged_before": {"fr_unchanged__raw": 1}, "fr_unchanged_after": {"fr_unchanged__d2s": 1},
    "fr_all_before_test_thr": {"frT_all__raw": 1}, "fr_all_after_test_thr": {"frT_all__d2s": 1},
    "fr_changed_before_test_thr": {"frT_changed__raw": 1}, "fr_changed_after_test_thr": {"frT_changed__d2s": 1},
    "dm_auroc_raw": {"auroc__raw__dm_raw": 1}, "dm_auroc_repaired": {"auroc__raw__dm_rep": 1},
    "dm_auroc_after_s2d": {"auroc__raw__dm_s2d": 1},
    "cnn_auroc_raw": {"auroc__raw__cnn_raw": 1}, "cnn_auroc_repaired": {"auroc__raw__cnn_rep": 1},
    "cnn_auroc_after_s2d": {"auroc__raw__cnn_s2d": 1},
    "mixture_raw": mixture("raw", "cnn_raw", "dm_raw"),
    "mixture_repaired": mixture("raw", "cnn_rep", "dm_rep"),
    "mixture_after_s2d": mixture("raw", "cnn_s2d", "dm_s2d"),
    "mixture_after_d2s": mixture("d2s", "cnn_rep", "dm_rep"),
    "mixture_crossed": mixture("d2s", "cnn_s2d", "dm_s2d"),
    "dm_accept_repaired": {"accept__dm_rep": 1}, "dm_accept_after_s2d": {"accept__dm_s2d": 1},
    "dm_fpr95_raw": {"fpr95__dm_raw": 1}, "dm_fpr95_repaired": {"fpr95__dm_rep": 1},
    "dm_fpr95_after_s2d": {"fpr95__dm_s2d": 1},
    "dm_auroc_no_marks_released": {"aurocsub__nomarks__dm_raw": 1},
    "dm_auroc_no_marks_repaired": {"aurocsub__nomarks__dm_rep": 1},
    "dm_auroc_with_marks_released": {"aurocsub__marks__dm_raw": 1},
    "dm_auroc_with_marks_repaired": {"aurocsub__marks__dm_rep": 1},
    "dm_auroc_with_marks_after_s2d": {"aurocsub__marks__dm_s2d": 1},
}
EFFECTS = {
    "fr_changed_rise": minus(LEVELS["fr_changed_after"], LEVELS["fr_changed_before"]),
    "fr_all_rise": minus(LEVELS["fr_all_after"], LEVELS["fr_all_before"]),
    "fr_unchanged_rise": minus(LEVELS["fr_unchanged_after"], LEVELS["fr_unchanged_before"]),
    "fr_changed_rise_test_thr": minus(LEVELS["fr_changed_after_test_thr"], LEVELS["fr_changed_before_test_thr"]),
    "fr_all_rise_test_thr": minus(LEVELS["fr_all_after_test_thr"], LEVELS["fr_all_before_test_thr"]),
    "dm_auroc_drop": minus(LEVELS["dm_auroc_repaired"], LEVELS["dm_auroc_after_s2d"]),
    "mixture_drop_ood": minus(LEVELS["mixture_repaired"], LEVELS["mixture_after_s2d"]),
    "mixture_drop_id": minus(LEVELS["mixture_repaired"], LEVELS["mixture_after_d2s"]),
    "mixture_drop_crossed": minus(LEVELS["mixture_repaired"], LEVELS["mixture_crossed"]),
    "dm_accept_rise": minus(LEVELS["dm_accept_after_s2d"], LEVELS["dm_accept_repaired"]),
    "dm_fpr95_rise": minus(LEVELS["dm_fpr95_after_s2d"], LEVELS["dm_fpr95_repaired"]),
    "builder_raw_minus_repaired": minus(LEVELS["mixture_raw"], LEVELS["mixture_repaired"]),
}
FOLD_LEVELS = {"dm_auroc_after_s2d_fold": {"auroc__raw__dm_fold": 1}}
FOLD_EFFECTS = {"dm_auroc_drop_fold": minus(LEVELS["dm_auroc_repaired"], FOLD_LEVELS["dm_auroc_after_s2d_fold"])}


def in_pp(entry):
    return {k: ([100 * x for x in v] if isinstance(v, list) else 100 * v) for k, v in entry.items()}


def placebo_table(arm):
    out = {}
    for pk, name in arm.placebos.items():
        both = arm.changed & arm.z[f"changed__{name}"]
        before = {f"pfr__{pk}__before": 1}
        out[pk] = {
            "variant": name,
            "n_docs_changed_by_both": int(both.sum()),
            "fr_before": arm.combine(before),
            "fr_after_placebo": arm.combine({f"pfr__{pk}__placebo": 1}),
            "fr_after_swap": arm.combine({f"pfr__{pk}__swap": 1}),
            "fr_rise_placebo_pp": in_pp(arm.combine(minus({f"pfr__{pk}__placebo": 1}, before))),
            "fr_rise_swap_pp": in_pp(arm.combine(minus({f"pfr__{pk}__swap": 1}, before))),
            # the part of the rise that is specific to the single-quote convention
            "swap_minus_placebo_pp": in_pp(arm.combine(minus({f"pfr__{pk}__swap": 1}, {f"pfr__{pk}__placebo": 1}))),
            "score_shift_placebo_in_sd": arm.combine({f"pshift__{pk}__placebo": 1}),
            "score_shift_swap_in_sd": arm.combine({f"pshift__{pk}__swap": 1}),
            "mixture_drop_pp": in_pp(arm.combine(minus(LEVELS["mixture_repaired"], mixture(pk, "cnn_rep", "dm_rep")))),
        }
    return out


def copy_checks(z, detectors):
    """Unchanged documents must carry their parent's score exactly; sentinels show the noise."""
    parent = json.loads(str(z["meta_json"]))["parent"]
    worst_unchanged, worst_sentinel, spread = 0.0, 0.0, []
    for det in detectors:
        for name, par in parent.items():
            new, old = z[f"score__{det}__{name}"], z[f"score__{det}__{par}"]
            same = ~z[f"changed__{name}"]
            worst_unchanged = max(worst_unchanged, float(np.abs(new[same] - old[same]).max()))
            again = z[f"rescore__{det}__{name}"]
            mark = z[f"sentinel__{name}"]
            assert not np.isnan(again[mark]).any() and np.isnan(again[~mark]).all()
            worst_sentinel = max(worst_sentinel, float(np.abs(again[mark] - old[mark]).max()))
        spread.append(float(z[f"score__{det}__xsum_test"].std()))
    return {
        "unchanged_docs_max_abs_score_diff": worst_unchanged,
        "sentinel_docs_max_abs_score_diff_after_second_embedding": worst_sentinel,
        "xsum_test_score_sd": float(np.mean(spread)),
    }


def excludes_zero(ci):
    return ci[0] > 0 or ci[1] < 0


def judge(effects):
    """PLAN.md's criteria applied to one arm on one rung (percentage points, ci_docs_seeds)."""
    fr, dm, bs = effects["fr_changed_rise"], effects["dm_auroc_drop"], effects["builder_raw_minus_repaired"]
    s, d = PLAN["quotes_survive"], PLAN["quotes_die"]
    fr_out, dm_out = excludes_zero(fr["ci_docs_seeds"]), excludes_zero(dm["ci_docs_seeds"])
    survives = (fr["point"] >= s["fr_changed_rise"] and fr_out) or (dm["point"] >= s["dm_auroc_drop"] and dm_out)
    dies = (fr["point"] < d["fr_changed_rise"] and dm["point"] < d["dm_auroc_drop"]) or (not fr_out and not dm_out)
    quotes = "survives" if survives else ("dies" if dies else "between the two criteria")
    matters = bs["point"] >= PLAN["builder_matters"]["builder_raw_minus_repaired"] and bs["ci_docs_seeds"][0] > 0
    return {
        "quotes": quotes,
        "quotes_reason": {
            "fr_changed_rise_pp": fr["point"], "fr_changed_rise_ci_docs_seeds": fr["ci_docs_seeds"],
            "fr_changed_rise_ci_docs_seeds_cal": fr["ci_docs_seeds_cal"],
            "fr_changed_rise_test_thr_pp": effects["fr_changed_rise_test_thr"]["point"],
            "fr_changed_rise_test_thr_ci_docs_seeds": effects["fr_changed_rise_test_thr"]["ci_docs_seeds"],
            "dm_auroc_drop_pp": dm["point"], "dm_auroc_drop_ci_docs_seeds": dm["ci_docs_seeds"],
        },
        "builder_spaces_matter": bool(matters),
        "builder_reason": {"raw_minus_repaired_pp": bs["point"], "ci_docs_seeds": bs["ci_docs_seeds"]},
    }


def examples(z, det):
    """The example documents (chosen in variants.py) with one detector's scores."""
    thr = float(np.quantile(z[f"score__{det}__cal"], 0.05))
    out = []
    plans = [
        ("xsum_test_d2s", "xsum_test", "xsum_test", 'XSum test, " reset as \''),
        ("dm_test_rep_s2d", "dm_test_rep", "dm_test", "Daily Mail test (repaired), ' reset as \""),
    ]
    for name, parent, base, what in plans:
        before, after = z[f"score__{det}__{parent}"], z[f"score__{det}__{name}"]
        for i in np.nonzero(np.array([len(s) > 0 for s in z[f"before__{name}"]]))[0]:
            out.append({
                "what": what, "detector": det, "id": str(z[f"ids__{base}"][i]),
                "before_text": str(z[f"before__{name}"][i]), "after_text": str(z[f"after__{name}"][i]),
                "score_before": float(before[i]), "score_after": float(after[i]), "threshold": thr,
                "rejected_before": bool(before[i] < thr), "rejected_after": bool(after[i] < thr),
            })
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--draws", type=int, default=2000)
    args = ap.parse_args()

    files = sorted(FOLDER.glob("R*_scores.npz"), key=lambda p: p.name)
    summary = {
        "plan_criteria_pp": PLAN, "w_cnn": W_CNN, "draws": args.draws, "bootstrap_seed": SEED,
        "files": {p.name: sha256_file(p) for p in files}, "rungs": {},
    }
    loaded = {}
    for path in files:
        rung = path.name.split("_")[0]
        with np.load(path, allow_pickle=False) as f:
            z = {k: f[k] for k in f.files}
        loaded[rung] = z
        meta = json.loads(str(z["meta_json"]))
        n_x, n_c, n_d, n_cal = (len(z[f"ids__{k}"]) for k in ("xsum_test", "cnn_test", "dm_test", "cal"))
        # one set of document draws per rung, shared by every arm
        number = int(re.sub(r"\D", "", rung))
        rng = np.random.default_rng([SEED, number])
        weights = (draw_weights(rng, n_x, args.draws), draw_weights(rng, n_c, args.draws), draw_weights(rng, n_d, args.draws))
        cal_rows = np.random.default_rng([SEED, number, 1]).integers(0, n_cal, size=(args.draws, n_cal))
        groups = {}
        for det in meta["detector_names"]:
            groups.setdefault(det.split("_s")[0], []).append(det)
        groups["maha"], groups["maha_lw"] = ["maha"], ["maha_lw"]
        r = summary["rungs"][rung] = {
            "settings": meta["settings"],
            "detector_dir": meta.get("detector_dir"),
            "n_docs": {"xsum_test": n_x, "cnn_test": n_c, "dm_test": n_d, "cal": n_cal},
            "n_changed_inside_input": {k[len("changed__"):]: int(v.sum()) for k, v in z.items() if k.startswith("changed__")},
            "max_abs_diff_from_fit_py_scores": meta["max_abs_diff_from_fit_py_scores"],
            "arms": {},
        }
        for arm, dets in groups.items():
            n_seeds = len(dets)
            seed_weights = rng.multinomial(n_seeds, np.full(n_seeds, 1.0 / n_seeds), size=args.draws) / n_seeds
            a = Arm(z, dets, weights, seed_weights, cal_rows)
            levels = dict(LEVELS, **(FOLD_LEVELS if a.has_fold else {}))
            wanted = dict(EFFECTS, **(FOLD_EFFECTS if a.has_fold else {}))
            effects = {k: in_pp(a.combine(t)) for k, t in wanted.items()}
            r["arms"][arm] = {
                "detectors": dets,
                "thresholds": a.point["threshold"],
                "test_thresholds": a.point["test_threshold"],
                "levels": {k: a.combine(t) for k, t in levels.items()},
                "effects_pp": effects,
                "placebos": placebo_table(a),
                "against_plan": judge(effects),
                "checks": copy_checks(z, dets),
            }

    present = [r for r in PLAN["decision_rung_order"] if r in summary["rungs"] and PLAN["decision_arm"] in summary["rungs"][r]["arms"]]
    decision = present[0] if present else None
    top = decision or (sorted(summary["rungs"])[-1] if summary["rungs"] else None)
    summary["verdict"] = {
        "decision_rung": decision,
        "note": None if decision else "no decision rung (R4 or R3) has been scored yet; the verdict below is for the highest rung present and is not the one PLAN.md asks for",
        "rung_used": top,
        "arm": PLAN["decision_arm"],
        **(summary["rungs"][top]["arms"][PLAN["decision_arm"]]["against_plan"] if top else {}),
    }
    summary["examples"] = {
        rung: examples(z, f"{PLAN['decision_arm']}_s0") for rung, z in loaded.items()
        if f"score__{PLAN['decision_arm']}_s0__cal" in z
    }

    with open(FOLDER / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1, ensure_ascii=False)

    def cell(e, digits=2):
        return (f"{e['point']:+.{digits}f} [{e['ci_docs'][0]:+.{digits}f}, {e['ci_docs'][1]:+.{digits}f}] "
                f"[{e['ci_docs_seeds'][0]:+.{digits}f}, {e['ci_docs_seeds'][1]:+.{digits}f}] "
                f"[{e['ci_docs_seeds_cal'][0]:+.{digits}f}, {e['ci_docs_seeds_cal'][1]:+.{digits}f}]")

    def pct(e):
        return f"{100 * e['point']:.2f}%"

    for rung, r in summary["rungs"].items():
        print(f"\n== {rung} {r['settings']} changed inside the input: {r['n_changed_inside_input']}")
        for arm, a in r["arms"].items():
            lv, ef = a["levels"], a["effects_pp"]
            print(f"-- {arm} ({len(a['detectors'])} seed{'s' if len(a['detectors']) > 1 else ''}); point [docs] [docs, seeds] [docs, seeds, calibration], pp")
            print(f"   XSum false rejection at the calibrated threshold, changed docs: {pct(lv['fr_changed_before'])} to {pct(lv['fr_changed_after'])}, "
                  f"all: {pct(lv['fr_all_before'])} to {pct(lv['fr_all_after'])}, unchanged: {pct(lv['fr_unchanged_before'])} to {pct(lv['fr_unchanged_after'])}")
            print(f"   at the test threshold, changed docs: {pct(lv['fr_changed_before_test_thr'])} to {pct(lv['fr_changed_after_test_thr'])}, "
                  f"all: {pct(lv['fr_all_before_test_thr'])} to {pct(lv['fr_all_after_test_thr'])}")
            print(f"   Daily Mail AUROC raw {lv['dm_auroc_raw']['point']:.4f}, repaired {lv['dm_auroc_repaired']['point']:.4f}, after s2d {lv['dm_auroc_after_s2d']['point']:.4f}"
                  + (f", after s2d and fold {lv['dm_auroc_after_s2d_fold']['point']:.4f}" if "dm_auroc_after_s2d_fold" in lv else "")
                  + f"; FPR95 repaired {pct(lv['dm_fpr95_repaired'])}, after s2d {pct(lv['dm_fpr95_after_s2d'])}")
            print(f"   Daily Mail AUROC by speech marks inside the input, nothing edited: without {lv['dm_auroc_no_marks_released']['point']:.4f}, "
                  f"with {lv['dm_auroc_with_marks_released']['point']:.4f} (repaired {lv['dm_auroc_with_marks_repaired']['point']:.4f}); "
                  f"with marks after s2d {lv['dm_auroc_with_marks_after_s2d']['point']:.4f}")
            print(f"   mixture AUROC raw {lv['mixture_raw']['point']:.4f}, repaired {lv['mixture_repaired']['point']:.4f}, after s2d {lv['mixture_after_s2d']['point']:.4f}, "
                  f"after d2s {lv['mixture_after_d2s']['point']:.4f}, crossed {lv['mixture_crossed']['point']:.4f}")
            for k in ef:
                if k != "fr_unchanged_rise":
                    print(f"   {k:26s} {cell(ef[k])}")
            for pk, p in a["placebos"].items():
                print(f"   placebo {pk:18s} n {p['n_docs_changed_by_both']:3d}: rejection {pct(p['fr_before'])} to {pct(p['fr_after_placebo'])} "
                      f"(real swap {pct(p['fr_after_swap'])}); rise {cell(p['fr_rise_placebo_pp'])}; swap minus placebo {cell(p['swap_minus_placebo_pp'])}; "
                      f"shift {p['score_shift_placebo_in_sd']['point']:+.2f} SD (real swap {p['score_shift_swap_in_sd']['point']:+.2f} SD); "
                      f"mixture drop {p['mixture_drop_pp']['point']:+.2f}")
            print(f"   against PLAN.md: quotes {a['against_plan']['quotes']}, builder spaces matter {a['against_plan']['builder_spaces_matter']}; "
                  f"unchanged docs differ by at most {a['checks']['unchanged_docs_max_abs_score_diff']:.1e}, sentinels by {a['checks']['sentinel_docs_max_abs_score_diff_after_second_embedding']:.2e} "
                  f"(score SD {a['checks']['xsum_test_score_sd']:.3f})")
    print("\nverdict:", json.dumps(summary["verdict"], indent=1))
    for e in summary["examples"].get(top, []):
        print(f"example {e['id']} ({e['what']}, {e['detector']} on {top}): {e['score_before']:.4f} to {e['score_after']:.4f}, threshold {e['threshold']:.4f}\n"
              f"   before: {e['before_text']}\n   after:  {e['after_text']}")
    print("summary:", FOLDER / "summary.json")


if __name__ == "__main__":
    main()
