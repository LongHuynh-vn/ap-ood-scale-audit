"""Zero-dependency verification of the committed summaries, SHA-256 hashes, and 5 examples.

Usage:
    python3 src/spot_check.py

Reads only committed files under results/, README.md, and src/test_period_offsets.json.gz
using Python's standard library. To recompute the summaries from the per-document .npz
score files themselves, run src/ladder_stats.py and src/quote_stats.py (numpy and scipy).
"""
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    hashes = re.findall(r"([0-9a-f]{64})\s+(\S+)", readme)
    assert len(hashes) == 16, f"expected 16 hashes in README.md, found {len(hashes)}"
    for expected, rel in hashes:
        got = sha256_file(ROOT / rel)
        assert got == expected, f"SHA-256 mismatch for {rel}: got {got}, expected {expected}"
    print(f"Verified SHA-256 hashes: {len(hashes)}/{len(hashes)} files match README.md")

    ladder = json.loads((ROOT / "results" / "ladder" / "summary.json").read_text(encoding="utf-8"))
    quotes = json.loads((ROOT / "results" / "quotes" / "summary.json").read_text(encoding="utf-8"))
    summary_check = json.loads((ROOT / "results" / "quotes" / "summary_check.json").read_text(encoding="utf-8"))
    attr = json.loads((ROOT / "results" / "quotes" / "attribution_R4.json").read_text(encoding="utf-8"))

    print("\n--- Optimizer ladder (mixture AUROC, 3 seeds) ---")
    for rung in ("R0", "R1", "R2", "R3", "R4"):
        r = ladder["rungs"][rung]
        a = r["arms"]["A"]["mean"]["auroc_mixture"]
        b = r["arms"]["B"]["mean"]["auroc_mixture"]
        c = r["arms"]["C"]["mean"]["auroc_mixture"]
        gap = 100 * r["gaps"]["B_minus_A"]["auroc_mixture"]
        print(f"  {rung}: A={a:.4f}  B={b:.4f}  C={c:.4f}  (B-A {gap:+.2f} pp)")
    r3e = ladder["post_hoc_controls"]["labels"]["R3epoch"]
    print(
        f"  R3epoch: A={r3e['arms']['A']['mean']['auroc_mixture']:.4f}  "
        f"B={r3e['arms']['B']['mean']['auroc_mixture']:.4f}  "
        f"(B-A {100 * r3e['gaps']['B_minus_A']['auroc_mixture']:+.2f} pp)"
    )
    lv = ladder["verdict"]
    print(f"  Verdict ({lv['decision_rung']}): coupling={lv['coupling']}, issue_worth_filing={lv['issue_worth_filing_on_coupling']}")

    r4a = quotes["rungs"]["R4"]["arms"]["A"]
    lv4, ef4, pl4 = r4a["levels"], r4a["effects_pp"], r4a["placebos"]
    print("\n--- Quote test on R4, arm A ---")
    print(
        f"  DM AUROC (repaired -> s2d): {lv4['dm_auroc_repaired']['point']:.4f} -> "
        f"{lv4['dm_auroc_after_s2d']['point']:.4f} "
        f"(drop {ef4['dm_auroc_drop']['point']:.2f} pp, CI [{ef4['dm_auroc_drop']['ci_docs_seeds'][0]:.2f}, "
        f"{ef4['dm_auroc_drop']['ci_docs_seeds'][1]:.2f}])"
    )
    print(
        f"  DM FPR95 (repaired -> s2d): {100 * lv4['dm_fpr95_repaired']['point']:.1f}% -> "
        f"{100 * lv4['dm_fpr95_after_s2d']['point']:.1f}%"
    )
    print(
        f"  DM natural control (no edit): no-marks {lv4['dm_auroc_no_marks_released']['point']:.4f} vs "
        f"with-marks released {lv4['dm_auroc_with_marks_released']['point']:.4f} "
        f"(after s2d {lv4['dm_auroc_with_marks_after_s2d']['point']:.4f})"
    )
    print(
        f"  BBC 806 quote-bearing rejected: {100 * lv4['fr_changed_before']['point']:.1f}% -> "
        f"{100 * lv4['fr_changed_after']['point']:.1f}% (cal thr), "
        f"{100 * lv4['fr_changed_before_test_thr']['point']:.1f}% -> "
        f"{100 * lv4['fr_changed_after_test_thr']['point']:.1f}% (exact-5% test thr)"
    )
    print(
        f"  BBC all 1,000 rejected: {100 * lv4['fr_all_before']['point']:.1f}% -> "
        f"{100 * lv4['fr_all_after']['point']:.1f}% (cal thr), "
        f"{100 * lv4['fr_all_before_test_thr']['point']:.1f}% -> "
        f"{100 * lv4['fr_all_after_test_thr']['point']:.1f}% (exact-5% test thr)"
    )
    print(
        f"  Placebos (cal thr): curly double {100 * pl4['curly_double']['fr_after_placebo']['point']:.1f}% (n={pl4['curly_double']['n_docs_changed_by_both']}), "
        f"semicolons {100 * pl4['comma_to_semicolon_same_count']['fr_after_placebo']['point']:.1f}% (n={pl4['comma_to_semicolon_same_count']['n_docs_changed_by_both']}), "
        f"marks deleted {100 * pl4['marks_deleted']['fr_after_placebo']['point']:.1f}% (n={pl4['marks_deleted']['n_docs_changed_by_both']}), "
        f"curly single {100 * pl4['curly_single']['fr_after_placebo']['point']:.1f}% (n={pl4['curly_single']['n_docs_changed_by_both']})"
    )
    print(
        f"  Builder spaces (raw - repaired): {ef4['builder_raw_minus_repaired']['point']:+.2f} pp "
        f"(CI [{ef4['builder_raw_minus_repaired']['ci_docs_seeds'][0]:+.2f}, "
        f"{ef4['builder_raw_minus_repaired']['ci_docs_seeds'][1]:+.2f}])"
    )
    x_ratios = [attr["detectors"][f"A_s{s}"]["xsum"]["weighted_ratio_after"] for s in (0, 1, 2)]
    d_ratios = [attr["detectors"][f"A_s{s}"]["dm"]["weighted_ratio_before"] for s in (0, 1, 2)]
    print(
        f"  Attention attribution (300 pairs): BBC weighted ratio after swap "
        f"{min(x_ratios):.1f}x to {max(x_ratios):.1f}x; DM before swap {min(d_ratios):.1f}x to {max(d_ratios):.1f}x"
    )
    print(
        f"  Pegasus-XSum summary check (n={summary_check['n_summarised']}): "
        f"identical {100 * summary_check['identical_summaries']['mean']:.1f}%, "
        f"LCS F1 vs ref {summary_check['against_the_reference']['lcs_f1_released']['mean']:.3f} -> "
        f"{summary_check['against_the_reference']['lcs_f1_reset']['mean']:.3f}"
    )

    print("\n--- 5 Concrete Examples (R4, arm A, seed 0) ---")
    for ex in quotes["examples"]["R4"]:
        print(
            f"  [{ex['id']}] {ex['score_before']:.4f} -> {ex['score_after']:.4f} "
            f"(thr {ex['threshold']:.4f}, rej {ex['rejected_before']} -> {ex['rejected_after']})"
        )
        print(f"    before: {ex['before_text']}")
        print(f"    after : {ex['after_text']}")


if __name__ == "__main__":
    main()
