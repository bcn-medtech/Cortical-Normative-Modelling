"""
Compare the rebuilt results (outputs/summary.json, cohort.csv, sex_differences.csv)
with the numbers quoted in the manuscript. Writes outputs/paper_comparison.md.

    .venv/bin/python compare_to_paper.py
"""
import json

import pandas as pd

from normative import config as C

OUT = C.OUT_DIR

# (section, quantity, value in the manuscript, function(summary, cohort) -> rebuilt value)
CHECKS = [
    ("Table 1", "dHCP fetal scans (male)", "241 (129)",
     lambda s, c: f"{c.loc[('dhcp','fetal','normative'),'n']} ({c.loc[('dhcp','fetal','normative'),'n_male']})"),
    ("Table 1", "fetal GA median (range)", "29.3 (21.4–37.4)",
     lambda s, c: "{age_median} ({age_min}–{age_max})".format(**c.loc[("dhcp", "fetal", "normative")])),
    ("Table 1", "fetal scans with surfaces", "212",
     lambda s, c: c.loc[("dhcp", "fetal", "normative"), "n_surf"]),
    ("Table 1", "dHCP neonatal scans (male)", "510 (276)",
     lambda s, c: f"{c.loc[('dhcp','neonatal','normative'),'n']} ({c.loc[('dhcp','neonatal','normative'),'n_male']})"),
    ("Table 1", "neonatal PMA median (range)", "41.4 (37.4–44.9)",
     lambda s, c: "{age_median} ({age_min}–{age_max})".format(**c.loc[("dhcp", "neonatal", "normative")])),
    ("Table 1", "neonatal scans with surfaces", "507",
     lambda s, c: c.loc[("dhcp", "neonatal", "normative"), "n_surf"]),
    ("Table 1", "paired subjects (male)", "78 (39)",
     lambda s, c: f"{c.loc[('dhcp','fetal','paired'),'n']} ({c.loc[('dhcp','fetal','paired'),'n_male']})"),
    ("Table 1", "paired fetal GA median (range)", "29.5 (21.4–37.4)",
     lambda s, c: "{age_median} ({age_min}–{age_max})".format(**c.loc[("dhcp", "fetal", "paired")])),
    ("Table 1", "paired neonatal PMA median (range)", "43.0 (38.6–44.7)",
     lambda s, c: "{age_median} ({age_min}–{age_max})".format(**c.loc[("dhcp", "neonatal", "paired")])),
    ("A.3", "mean z range", "−0.003 to 0.03", lambda s, c: s["calibration"]["mean_z_range"]),
    ("A.3", "SD of z range", "0.99 to 1.04", lambda s, c: s["calibration"]["sd_z_range"]),
    ("A.3", "% below 2.5th / above 97.5th", "2.3 / 2.8",
     lambda s, c: f"{s['calibration']['pct_below']:.1f} / {s['calibration']['pct_above']:.1f}"),
    ("A.3", "models with age-dependent spread (FDR)", "0", lambda s, c: s["calibration"]["n_levene_fdr"]),
    ("3.2", "significant sex differences of 56", "34", lambda s, c: s["sex"]["n_sig_welch"]),
    ("3.3.1", "models fitted on longitudinal subjects", "104", lambda s, c: s["cross_vs_long"]["n_fitted"]),
    ("3.3.1", "differing after FDR", "2 (DPF, mean curvature; neonatal male)",
     lambda s, c: f"{s['cross_vs_long']['n_sig_fdr']}: " + "; ".join(
         f"{m} {st} {sx}" for m, st, sx, *_ in s["cross_vs_long"]["sig"])),
    ("3.3.1", "differing after FDR, neonatal adjusted for postnatal age", "(not in paper)",
     lambda s, c: f"{s['cross_vs_long'].get('n_sig_fdr_adj_pna', 'n/a')}: " + "; ".join(
         f"{m} {st} {sx}" for m, st, sx in s["cross_vs_long"].get("sig_adj_pna", []))),
    ("3.3.1", "median weeks from birth to neonatal scan (long / pool)", "(not in paper)",
     lambda s, c: s["cross_vs_long"].get("postnatal_weeks_median_long_vs_pool", "n/a")),
    ("3.3.1", "median |d| (IQR)", "0.22 (0.10–0.36)",
     lambda s, c: f"{s['cross_vs_long']['median_abs_d']} ({s['cross_vs_long']['iqr_abs_d'][0]}–{s['cross_vs_long']['iqr_abs_d'][1]})"),
    ("3.3.1", "median % difference of medians", "3.9", lambda s, c: s["cross_vs_long"]["median_pct_diff"]),
    ("3.3.1", "median derivative correlation", "0.65", lambda s, c: s["cross_vs_long"]["median_shape_r"]),
    ("3.3.1", "median scans per model", "38", lambda s, c: s["cross_vs_long"]["median_n_long"]),
    ("3.3.1", "equivalent within |d|<0.3 (raw / FDR)", "7 / 0",
     lambda s, c: f"{s['cross_vs_long']['n_equivalent_raw']} / {s['cross_vs_long']['n_equivalent_fdr']}"),
    ("3.3.2", "Kruskal–Wallis H, p", "11.3, 0.003",
     lambda s, c: f"{s['rank_stability']['kruskal_absolute_volumes']['H']}, {s['rank_stability']['kruskal_absolute_volumes']['p']}"),
    ("3.3.2", "absolute volumes: median r (range), n sig", "0.63 (0.45–0.71), 8",
     lambda s, c: f"{s['rank_stability']['vol_abs_median_r']} ({s['rank_stability']['vol_abs_range'][0]}–{s['rank_stability']['vol_abs_range'][1]}), {s['rank_stability']['vol_abs_n_sig']}"),
    ("3.3.2", "morphometry: median r (range), n sig", "0.26 (−0.11–0.69), 6",
     lambda s, c: f"{s['rank_stability']['morph_median_r']} ({s['rank_stability']['morph_range'][0]}–{s['rank_stability']['morph_range'][1]}), {s['rank_stability']['morph_n_sig']}"),
    ("3.3.2", "spectral r B4 / B5 / B6", "0.17 / 0.43 / 0.42",
     lambda s, c: " / ".join(str(s["rank_stability"]["spectral_r"][k]) for k in ("b4_power", "b5_power", "b6_power"))),
    ("3.3.2", "median r, folding descriptors", "0.26", lambda s, c: s["rank_stability"]["median_r_folding"]),
    ("3.3.2", "r surface area / DPF / thickness", "0.69 / −0.11 / 0.13",
     lambda s, c: " / ".join(str(s["rank_stability"]["r_by_metric"][k]) for k in ("surface_area", "dpf", "thickness"))),
    ("3.3.2", "relative power r B4 / B5 / B6", "0.34 / 0.02 / 0.26",
     lambda s, c: " / ".join(str(s["rank_stability"]["rel_bands"][k]["r"]) for k in ("b4_rel", "b5_rel", "b6_rel"))),
    ("3.3.3", "Δz vs fetal z: median r (range)", "−0.56 (−0.69 to −0.28)",
     lambda s, c: f"{s['rank_stability']['dz_vs_zfetal_median']} ({s['rank_stability']['dz_vs_zfetal_range'][0]} to {s['rank_stability']['dz_vs_zfetal_range'][1]})"),
    ("3.3.3", "% |cSDS|>1.96: median (range)", "4.8 (1.5–7.7)",
     lambda s, c: f"{s['csds']['pct_extreme_median']:.1f} ({s['csds']['pct_extreme_range'][0]:.1f}–{s['csds']['pct_extreme_range'][1]:.1f})"),
    ("3.3.3", "LOO: median % (range), median SD", "6.2 (1.5–9.2), 1.04",
     lambda s, c: f"{s['csds']['pct_extreme_loo_median']:.1f} ({s['csds']['pct_extreme_loo_range'][0]:.1f}–{s['csds']['pct_extreme_loo_range'][1]:.1f}), {s['csds']['sd_loo_median']:.2f}"),
    ("3.3.3", "between-descriptor cSDS r (within domain)", "0.15 (0.19)",
     lambda s, c: f"{s['csds']['between_r_median']:.2f} ({s['csds']['within_domain_r_median']:.2f})"),
    ("3.3.3", "% pairs with |r|<0.3", "60", lambda s, c: round(s["csds"]["pct_pairs_abs_r_below_0_3"])),
    ("3.3.3", "cSDS vs interval / fetal age: median |r|", "0.13 / 0.07",
     lambda s, c: f"{s['csds']['interval_abs_r_median']:.2f} / {s['csds']['fetal_age_abs_r_median']:.2f}"),
    ("3.3.3", "significant after FDR (interval / age)", "0 / 0",
     lambda s, c: f"{s['csds']['n_interval_fdr']} / {s['csds']['n_fetal_age_fdr']}"),
    ("3.3.3", "r adjusted vs unadjusted cSDS", "0.98", lambda s, c: f"{s['csds']['r_adj_median']:.2f}"),
    ("A.4", "% controls outside centiles, absolute volumes", "34.5 → 4.0",
     lambda s, c: "{:.1f} → {:.1f}".format(*s["harmonization"]["pct_outside_abs"])),
    ("A.4", "% controls outside centiles, relative volumes", "37.7 → 4.6",
     lambda s, c: "{:.1f} → {:.1f}".format(*s["harmonization"]["pct_outside_rel"])),
]

TABLE2 = """vol_tbv -0.57 <0.001 -0.85 <0.001
vol_cgm -0.27 0.061 -0.77 <0.001
vol_wm -0.70 <0.001 -0.88 <0.001
vol_csf -0.33 0.023 -0.31 0.002
vol_ventricles -0.40 0.005 -0.30 0.002
vol_cerebellum -0.11 0.434 -0.49 <0.001
vol_dgm -0.73 <0.001 -0.64 <0.001
vol_brainstem -0.33 0.023 -0.54 <0.001
rel_cgm 0.41 0.004 0.04 0.664
rel_wm -0.52 <0.001 -0.41 <0.001
rel_csf -0.03 0.822 0.15 0.111
rel_ventricles -0.34 0.021 -0.10 0.300
rel_cerebellum 0.39 0.008 0.40 <0.001
rel_dgm -0.08 0.561 0.51 <0.001
rel_brainstem 0.24 0.093 0.62 <0.001
surface_area -0.36 0.023 -0.77 <0.001
thickness -0.09 0.561 -0.18 0.069
sulc -0.13 0.382 -0.15 0.109
dpf -0.08 0.578 -0.16 0.096
lgi 0.25 0.095 0.12 0.203
mean_curvature 0.32 0.037 0.22 0.023
gaussian_curvature 0.31 0.046 -0.20 0.035
curvedness_index 0.36 0.020 -0.17 0.093
folding_index 0.25 0.096 -0.14 0.144
shape_index 0.33 0.032 -0.40 <0.001
b4_power 0.14 0.382 0.27 0.006
b5_power -0.24 0.112 -0.70 <0.001
b6_power -0.12 0.434 -0.76 <0.001"""


def table2_comparison():
    rows = []
    for line in TABLE2.splitlines():
        k, d1, q1, d2, q2 = line.split()
        for st, d, q in (("fetal", d1, q1), ("neonatal", d2, q2)):
            rows.append(dict(metric=k, stage=st, d_paper=float(d),
                             q_paper=0.0005 if q.startswith("<") else float(q)))
    p = pd.DataFrame(rows)
    s = pd.read_csv(OUT / "sex_differences.csv")
    m = p.merge(s, on=["metric", "stage"])
    m["sig_agree"] = (m.q_paper < 0.05) == (m.q_welch < 0.05)
    return m


def main():
    s = json.load(open(OUT / "summary.json"))
    c = pd.read_csv(OUT / "cohort.csv").set_index(["cohort", "stage", "subset"])
    lines = ["# Rebuilt results vs manuscript", "",
             "| Section | Quantity | Manuscript | Rebuilt |", "|---|---|---|---|"]
    for sec, name, paper, f in CHECKS:
        try:
            v = f(s, c)
        except Exception as e:  # noqa: BLE001
            v = f"n/a ({e})"
        if isinstance(v, list):
            v = f"{v[0]} to {v[1]}"
        lines.append(f"| {sec} | {name} | {paper} | {v} |")
    m = table2_comparison()
    lines += ["", "## Table 2 (sex differences)", "",
              f"Effect sizes: r = {m.d_paper.corr(m.d):.3f} with the manuscript, median |Δd| = "
              f"{(m.d_paper - m.d).abs().median():.3f}; significance agrees for "
              f"{m.sig_agree.sum()}/56 comparisons.", "",
              "| Descriptor | Stage | d (paper) | d (rebuilt) | q (paper) | q (rebuilt) |",
              "|---|---|---|---|---|---|"]
    for _, r in m.iterrows():
        flag = "" if r.sig_agree and abs(r.d_paper - r.d) < 0.1 else " ⚠"
        lines.append(f"| {r.metric} | {r.stage} | {r.d_paper:.2f} | {r.d:.2f}{flag} | "
                     f"{r.q_paper:.3f} | {r.q_welch:.3f} |")
    text = "\n".join(lines) + "\n"
    open(OUT / "paper_comparison.md", "w").write(text)
    print(text)


if __name__ == "__main__":
    main()
