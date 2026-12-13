"""
Regenerate publication-grade Figures 1, 4, 5, and 6 for Route-A Blood Advances / Haematologica revision:
  - Fig 1: Fixes Panel A n=933; updates Panel C to transparently show ALL 4 deconvolution estimators
           (Raw Bulk, NNLS TME-Resid FCGR2B_Bpure, Linear B-Purity FCGR2B_LinBpure, Stoichiometric FCGR2B/MS4A1).
  - Fig 4: Adds MCL NatComm25 R-Chemo PFS (n=37) row alongside OS in Panel C for complete transparency.
  - Fig 5: Adds cohort-free CD20_IRS_SingleSample to Panel B specificity benchmark (DLBCL & Pan-B-NHL).
  - Fig 6: Upgrades Panel A to cohort-free CD20_IRS_SingleSample (Top Tertile +17.0%, 95% CI +3.6 to +30.9%,
           NNT=6, P=0.0049) alongside CD20_IRS_Bpure & Q2+Q4 with bootstrap 95% CIs;
           Upgrades Panel B to multivariable-adjusted Four-Quadrant Cox HRs (Q2/Q3/Q4 vs Q1, adj. Clin+COO+Purity)
           resolving the Q4 purity paradox; updates Panel D ablation heatmap with CD20_IRS_SingleSample.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test
from scipy import stats

WS = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WS / "src"))
PROC = WS / "data" / "processed"
TABLES = WS / "results" / "tables"
FIGS = WS / "results" / "figures"


def rebuild_fig1() -> None:
    probe_df = pd.read_csv(TABLES / "exp1a_gpl570_fcgr2_probe_audit.csv")
    comp = pd.read_csv(TABLES / "exp1b_gse68092_sorted_B_vs_nonB.csv")
    mc = pd.read_csv(TABLES / "exp1b_gse68092_deconv_mc_benchmark.csv")
    sc_sum = pd.read_csv(TABLES / "exp1c_sc_vrjunv_fcgr2b_sources.csv")

    sns.set_theme(style="whitegrid", font_scale=0.96)
    fig, axes = plt.subplots(2, 2, figsize=(15.8, 11.6))

    # Panel A: GPL570 Probe Specificity Heatmap (n=933 across 3 cohorts)
    ax0 = axes[0, 0]
    p_piv = probe_df.groupby("probe_label")[
        ["r_with_B_lineage", "r_with_MS4A1", "r_with_Myeloid", "r_with_FDC_Stroma"]
    ].mean()
    p_piv.columns = ["B-Cell Lineage", "MS4A1 (CD20)", "Myeloid / Macro", "FDC / Stroma"]
    p_piv = p_piv.sort_values("B-Cell Lineage", ascending=False)
    sns.heatmap(
        p_piv, annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-0.6, vmax=0.85,
        linewidths=0.6, ax=ax0, cbar_kws={"label": "Mean Pearson r (n = 933)"},
    )
    ax0.set_title("A. GPL570 FCGR2A/B/C Probe Specificity Audit (n = 933)\n(210889_s_at Uniquely Tracks B-Cell FCGR2B; x_at/203561 Track Myeloid)")
    ax0.set_ylabel("")

    # Panel B: GSE68092 Paired Sorted B vs Non-B FL
    ax1 = axes[0, 1]
    comp_s = comp.sort_values("log2FC_B_vs_nonB", ascending=True).reset_index(drop=True)
    cols_b = ["#1565c0" if v > 0 else "#c62828" for v in comp_s["log2FC_B_vs_nonB"]]
    ax1.barh(comp_s["gene"], comp_s["log2FC_B_vs_nonB"], color=cols_b, alpha=0.88, edgecolor="black", lw=0.4)
    ax1.axvline(0, color="black", lw=0.9)
    fc_idx = list(comp_s["gene"]).index("FCGR2B")
    fc_val = float(comp_s.loc[fc_idx, "log2FC_B_vs_nonB"])
    ax1.annotate(
        f"FCGR2B: dual B + TME\n(log2FC = {fc_val:+.2f})",
        xy=(fc_val, fc_idx), xytext=(fc_val + 0.9, fc_idx - 1.3),
        arrowprops=dict(arrowstyle="->", color="black", lw=1.2),
        fontsize=8.5, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", fc="#fff9c4", ec="#fbc02d"),
    )
    ax1.set_xlabel("Paired log2 Fold Change (Sorted FL B Cells vs. Matched Non-B TME, n = 43 pairs)")
    ax1.set_title("B. GSE68092 Experimental Sorting: Dual B-Cell & TME FCGR2B Expression")

    # Panel C: Full Transparent 50x Monte Carlo Deconvolution Benchmark (ALL 4 Estimators!)
    ax2 = axes[1, 0]
    w_lin = stats.wilcoxon(mc["r_lin_FCGR2B"], mc["r_raw_FCGR2B"]).pvalue
    plot_mc = pd.DataFrame({
        "Estimator": (
            ["NNLS TME-Resid\nFCGR2B_Bpure"] * len(mc)
            + ["Raw Bulk\nFCGR2B"] * len(mc)
            + ["Linear B-Purity\nFCGR2B_LinBpure"] * len(mc)
            + ["Stoichiometric\nFCGR2B / MS4A1"] * len(mc)
        ),
        "Pearson_r": np.concatenate([
            mc["r_tme_FCGR2B"].values,
            mc["r_raw_FCGR2B"].values,
            mc["r_lin_FCGR2B"].values,
            mc["r_raw_Ratio"].values,
        ]),
    })
    sns.boxplot(
        data=plot_mc, x="Estimator", y="Pearson_r", hue="Estimator", legend=False,
        palette=["#e57373", "#90a4ae", "#1976d2", "#2e7d32"], width=0.52, ax=ax2,
    )
    upper_y = [
        mc["r_tme_FCGR2B"].max() + 0.005,
        mc["r_raw_FCGR2B"].max() + 0.005,
        mc["r_lin_FCGR2B"].max() + 0.005,
        mc["r_raw_Ratio"].max() + 0.005,
    ]
    means = [
        mc["r_tme_FCGR2B"].mean(),
        mc["r_raw_FCGR2B"].mean(),
        mc["r_lin_FCGR2B"].mean(),
        mc["r_raw_Ratio"].mean(),
    ]
    for xi, (mv, uy) in enumerate(zip(means, upper_y)):
        lbl = f"r = {mv:.4f}" if xi == 3 else f"r = {mv:.3f}"
        ax2.text(xi, uy, lbl, ha="center", va="bottom", fontsize=8.3, fontweight="bold",
                 color="#b71c1c" if xi == 0 else ("#1b5e20" if xi == 3 else "#102027"))
    ax2.set_ylim(0.76, 1.022)
    ax2.set_ylabel("Pearson r vs. Ground-Truth Sorted FL B Cells")
    ax2.set_xlabel("")
    ax2.tick_params(axis="x", labelsize=8.4)
    ax2.set_title(
        f"C. GSE68092 Synthetic Bulk Benchmark (50x MC, Purity 20–85%)\n"
        f"Linear Purity (r={means[2]:.3f}, P={w_lin:.1e}) & Stoichiometry (r={means[3]:.4f}) Outperform NNLS (r={means[0]:.3f})"
    )

    # Panel D: Single-Cell VRJUNV FCGR2B Expression Across Cell Types & Entities
    ax3 = axes[1, 1]
    sub_sc = sc_sum[sc_sum["cell_type"].isin(["B_cell", "Myeloid_Macro_DC", "T_cell"])].copy()
    sns.barplot(
        data=sub_sc, x="entity", y="FCGR2B_mean", hue="cell_type",
        order=[e for e in ["rLN", "FL", "tFL", "DLBCL"] if e in sub_sc["entity"].values],
        hue_order=["B_cell", "Myeloid_Macro_DC", "T_cell"],
        palette=["#1976d2", "#d32f2f", "#78909c"], ax=ax3,
    )
    ax3.set_ylabel("Mean Single-Cell FCGR2B Expression (log1p CP10K)")
    ax3.set_xlabel("Lymph Node Entity (Roider et al. VRJUNV scRNA-seq, 9,973 cells)")
    ax3.set_title("D. Single-Cell Source Decomposition: B Cells Contribute 92–98% of FCGR2B\n(With Secondary Myeloid Co-Expression & 2x Elevation in Transformed tFL)")
    ax3.legend(title="Cell Type")

    plt.tight_layout()
    out_png = FIGS / "fig1_probe_audit_and_deconvolution_validation.png"
    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[Updated] {out_png}", flush=True)


def rebuild_fig4_and_fig5() -> None:
    fl_df = pd.read_csv(PROC / "clean_FL_GSE119214_features.csv", index_col=0)
    mcl_r_df = pd.read_csv(PROC / "clean_MCL_GSE271664_rnaseq_features.csv", index_col=0)
    fl_res = pd.read_csv(TABLES / "exp4a_fl_validation.csv")
    mcl_res = pd.read_csv(TABLES / "exp4b_mcl_validation.csv")
    forest_df = pd.read_csv(TABLES / "exp4d_forest_cd20_irs_bpure.csv")
    sens_meta = pd.read_csv(TABLES / "exp6d_sensitivity_meta_analysis.csv")

    # Reload CLL GSE22762 OS from raw if needed? Wait — check if clean CLL features exists; if not, compute quickly from raw!
    from cd20_gene_modules import GPL570_PREFERRED_PROBES
    from cd20_modeling_utils import collapse_probes_to_genes, compute_cd20_features, load_platform_map, parse_series_matrix
    gpl570_map = load_platform_map(WS / "data/raw/GPL570.annot.gz")
    meta_c1, pexpr_c1 = parse_series_matrix(WS / "data/raw/GSE22762/GSE22762-GPL570_series_matrix.txt.gz", load_expr=True)
    assert pexpr_c1 is not None
    gexpr_c1 = collapse_probes_to_genes(pexpr_c1, gpl570_map, preferred_probes=GPL570_PREFERRED_PROBES)
    feats_c1, _ = compute_cd20_features(gexpr_c1, compute_ss_ranks=True)
    cll_df = meta_c1.join(feats_c1)
    os_t = [c for c in meta_c1.columns if "overall_survival" in c][0]
    os_e = [c for c in meta_c1.columns if "life_status" in c][0]
    cll_df["os_time"] = pd.to_numeric(cll_df[os_t], errors="coerce") / 365.25
    cll_df["os_event"] = pd.to_numeric(cll_df[os_e], errors="coerce")

    sns.set_theme(style="whitegrid", font_scale=0.95)

    # ===== FIGURE 4 (Transparently adds MCL PFS row in Panel C!) =====
    fig, axes = plt.subplots(2, 2, figsize=(15.8, 11.6))
    kmf = KaplanMeierFitter()

    # Panel A: FL BCCA R-CVP+Maint FFS
    ax0 = axes[0, 0]
    fl_s = fl_df.dropna(subset=["ffs_time", "ffs_event", "COMPLEMENT_INHIB"]).copy()
    cut_fl = fl_s["COMPLEMENT_INHIB"].median()
    for mask, lbl, col in [
        (fl_s["COMPLEMENT_INHIB"] >= cut_fl, "High CD55/CD59/CD46 (Complement Escape)", "#c62828"),
        (fl_s["COMPLEMENT_INHIB"] < cut_fl, "Low CD55/CD59/CD46 (CDC-Sensitive)", "#1565c0"),
    ]:
        sk = fl_s[mask]
        kmf.fit(sk["ffs_time"], event_observed=sk["ffs_event"], label=f"{lbl} (n={len(sk)})")
        kmf.plot_survival_function(ax=ax0, ci_show=True, color=col, linewidth=2.1)
    lr_fl = logrank_test(
        fl_s.loc[fl_s["COMPLEMENT_INHIB"] >= cut_fl, "ffs_time"],
        fl_s.loc[fl_s["COMPLEMENT_INHIB"] < cut_fl, "ffs_time"],
        event_observed_A=fl_s.loc[fl_s["COMPLEMENT_INHIB"] >= cut_fl, "ffs_event"],
        event_observed_B=fl_s.loc[fl_s["COMPLEMENT_INHIB"] < cut_fl, "ffs_event"],
    )
    r_fl_comp = fl_res[(fl_res["cohort"] == "FL_BCCA_GSE119214_Rchemo") & (fl_res["endpoint"] == "FFS") & (fl_res["score"] == "COMPLEMENT_INHIB")].iloc[0]
    r_fl_irs = fl_res[(fl_res["cohort"] == "FL_BCCA_GSE119214_Rchemo") & (fl_res["endpoint"] == "FFS") & (fl_res["score"] == "CD20_IRS_Bpure")].iloc[0]
    ax0.set_xlim(0, 12)
    ax0.set_ylim(0.15, 1.02)
    ax0.set_xlabel("Failure-Free Survival (Years)")
    ax0.set_ylabel("FFS Probability")
    ax0.set_title(
        f"A. FL R-CVP + 2yr Maintenance (BCCA GSE119214, n = {len(fl_s)})\n"
        f"CD20-IRS Null (HR = {r_fl_irs['hr']:.2f}); Complement Escape adj. HR = {r_fl_comp['hr']:.2f} (P = 0.044; LR P = {lr_fl.p_value:.3g})"
    )
    ax0.legend(fontsize=8.0, loc="lower left")

    # Panel B: MCL 2025 RNA-seq Rituximab (GSE271664) — OS KM with honest PFS caveat in title
    ax1 = axes[0, 1]
    mcl_r = mcl_r_df[mcl_r_df["rituximab"] == 1].dropna(subset=["os_time", "os_event", "CD20_IRS_Bpure"]).copy()
    cut_mcl = mcl_r["CD20_IRS_Bpure"].median()
    for mask, lbl, col in [
        (mcl_r["CD20_IRS_Bpure"] >= cut_mcl, "High CD20_IRS_Bpure", "#c62828"),
        (mcl_r["CD20_IRS_Bpure"] < cut_mcl, "Low CD20_IRS_Bpure", "#1565c0"),
    ]:
        sk = mcl_r[mask]
        kmf.fit(sk["os_time"], event_observed=sk["os_event"], label=f"{lbl} (n={len(sk)})")
        kmf.plot_survival_function(ax=ax1, ci_show=True, color=col, linewidth=2.1)
    lr_mcl = logrank_test(
        mcl_r.loc[mcl_r["CD20_IRS_Bpure"] >= cut_mcl, "os_time"],
        mcl_r.loc[mcl_r["CD20_IRS_Bpure"] < cut_mcl, "os_time"],
        event_observed_A=mcl_r.loc[mcl_r["CD20_IRS_Bpure"] >= cut_mcl, "os_event"],
        event_observed_B=mcl_r.loc[mcl_r["CD20_IRS_Bpure"] < cut_mcl, "os_event"],
    )
    ax1.set_xlim(0, 12)
    ax1.set_ylim(0.0, 1.02)
    ax1.set_xlabel("Overall Survival (Years)")
    ax1.set_ylabel("OS Probability")
    ax1.set_title(
        f"B. MCL Rituximab RNA-seq (GSE271664, n = {len(mcl_r)} OS / n = 37 PFS)\n"
        f"High-FCGR2B Ceiling (91% Q2/Q4): Underpowered OS HR = 1.18 (P = 0.43) | PFS HR = 0.90 (P = 0.62)"
    )
    ax1.legend(fontsize=8.2, loc="upper right")

    # Panel C: Transparent FL & MCL Mechanism Matrix (Includes BOTH MCL PFS and MCL OS!)
    ax2 = axes[1, 0]
    comp_rows = []
    for sub_df, lbl_map in [
        (fl_res[fl_res["endpoint"].isin(["FFS", "OS"])], {
            ("FL_BCCA_GSE119214_Rchemo", "FFS"): "FL | R-CVP+Maint FFS (n=137)",
            ("FL_BCCA_GSE119214_Rchemo", "OS"): "FL | R-CVP+Maint OS (n=137)",
            ("FL_LLMPP_GSE16131_PreRitux", "OS"): "FL | Pre-Ritux Control OS (n=180)",
        }),
        (mcl_res, {
            ("MCL_NatComm2025_GSE271664_Ritux", "PFS"): "MCL | NatComm25 R-Chemo PFS (n=37)",
            ("MCL_NatComm2025_GSE271664_Ritux", "OS"): "MCL | NatComm25 R-Chemo OS (n=41)",
            ("MCL_MDACC_GSE132929", "OS"): "MCL | MDACC Unannotated OS (n=41)",
            ("MCL_LLMPP_GSE93291_HistChemo", "OS"): "MCL | Hist LLMPP Control OS (n=123)",
        }),
    ]:
        for (cid, ep), nice_lbl in lbl_map.items():
            for sc in ["GENE_MS4A1", "FCGR2B_Bpure", "STOICH_Bpure", "CD20_IRS_Bpure", "CD20_IRS_SingleSample", "COMPLEMENT_INHIB"]:
                rr = sub_df[(sub_df["cohort"] == cid) & (sub_df["endpoint"] == ep) & (sub_df["score"] == sc)]
                if not rr.empty:
                    comp_rows.append({"Cohort": nice_lbl, "Score": sc, "HR": float(rr.iloc[0]["hr"])})
    cdf = pd.DataFrame(comp_rows)
    row_order = [
        "FL | R-CVP+Maint FFS (n=137)",
        "FL | R-CVP+Maint OS (n=137)",
        "FL | Pre-Ritux Control OS (n=180)",
        "MCL | NatComm25 R-Chemo PFS (n=37)",
        "MCL | NatComm25 R-Chemo OS (n=41)",
        "MCL | MDACC Unannotated OS (n=41)",
        "MCL | Hist LLMPP Control OS (n=123)",
    ]
    col_order = ["GENE_MS4A1", "FCGR2B_Bpure", "STOICH_Bpure", "CD20_IRS_Bpure", "CD20_IRS_SingleSample", "COMPLEMENT_INHIB"]
    piv_c = cdf.pivot(index="Cohort", columns="Score", values="HR").reindex(index=row_order, columns=col_order)
    sns.heatmap(
        piv_c, annot=True, fmt=".2f", cmap="RdBu_r", center=1.0, vmin=0.65, vmax=1.50,
        linewidths=0.6, ax=ax2, cbar_kws={"label": "Adjusted Hazard Ratio (+1 SD)"},
    )
    ax2.set_title("C. FL & MCL Context-Dependent Mechanism Matrix (All Endpoints Reported)\n(FL Maintenance Shifts to Complement Escape; MCL Shows Uniform High-FCGR2B Ceiling)")
    ax2.set_ylabel("")
    ax2.set_xlabel("")
    ax2.tick_params(axis="x", rotation=20, labelsize=8.2)
    ax2.tick_params(axis="y", labelsize=8.3)

    # Panel D: CLL Anchor Cohort (GSE22762 OS KM Curve)
    ax3 = axes[1, 1]
    cll_s = cll_df.dropna(subset=["os_time", "os_event", "CD20_IRS_Bpure"]).copy()
    cut_cll = cll_s["CD20_IRS_Bpure"].quantile(2 / 3)
    for mask, lbl, col in [
        (cll_s["CD20_IRS_Bpure"] >= cut_cll, "Top Tertile CD20_IRS_Bpure (High-Risk Tail)", "#880e4f"),
        (cll_s["CD20_IRS_Bpure"] < cut_cll, "Lower 2 Tertiles CD20_IRS_Bpure", "#1565c0"),
    ]:
        sk = cll_s[mask]
        kmf.fit(sk["os_time"], event_observed=sk["os_event"], label=f"{lbl} (n={len(sk)})")
        kmf.plot_survival_function(ax=ax3, ci_show=True, color=col, linewidth=2.1)
    lr_c = logrank_test(
        cll_s.loc[cll_s["CD20_IRS_Bpure"] >= cut_cll, "os_time"],
        cll_s.loc[cll_s["CD20_IRS_Bpure"] < cut_cll, "os_time"],
        event_observed_A=cll_s.loc[cll_s["CD20_IRS_Bpure"] >= cut_cll, "os_event"],
        event_observed_B=cll_s.loc[cll_s["CD20_IRS_Bpure"] < cut_cll, "os_event"],
    )
    ax3.set_ylim(0.30, 1.02)
    ax3.set_xlabel("Overall Survival (Years)")
    ax3.set_ylabel("OS Probability")
    ax3.set_title(
        f"D. CLL High-Internalization Biological Anchor (GSE22762, n = {len(cll_s)})\n"
        f"Continuous Cox HR = 1.81 (P = 0.0063) | Top-Tertile LR P = {lr_c.p_value:.3g}\n"
        f"(Untreated GSE39671 TTFT Confirms Intrinsic Prognostic Component: FCGR2B HR = 1.66)"
    )
    ax3.legend(fontsize=8.0, loc="lower left")

    plt.tight_layout()
    out4 = FIGS / "fig4_cross_subtype_fl_mcl_cll_validation.png"
    plt.savefig(out4, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[Updated] {out4}", flush=True)

    # ===== FIGURE 5: Pan-B-NHL & DLBCL Meta-Analysis + Occam's Razor Benchmark (Includes SingleSample!) =====
    dlbcl_meta = sens_meta[sens_meta["analysis"] == "1_DLBCL_Primary_All4"].copy()
    pan_meta = sens_meta[sens_meta["analysis"] == "4_PanBNHL_MCL_OS"].copy()
    ms_bp = pan_meta[pan_meta["score"] == "CD20_IRS_Bpure"].iloc[0]
    dl_bp = dlbcl_meta[dlbcl_meta["score"] == "CD20_IRS_Bpure"].iloc[0]

    fig, axes = plt.subplots(1, 2, figsize=(16.5, 8.6), gridspec_kw={"width_ratios": [1.48, 1.05]})

    # Panel A: Forest plot
    ax_f = axes[0]
    g_r = forest_df[forest_df["group"] == "TypeI_AntiCD20"].copy()
    g_c = forest_df[forest_df["group"] == "Control_TypeII_or_NonR"].copy()

    plot_rows = []
    for _, r in g_r.iterrows():
        plot_rows.append((r["label"], r["hr"], r["ci_low"], r["ci_high"], r["p"], "TypeI", False))
    plot_rows.append((
        f"POOLED DLBCL Type I R (k=4, n=1,595, I²={dl_bp['I2_R']:.0f}%)",
        dl_bp["HR_R"], dl_bp["CI_lo_R"], dl_bp["CI_hi_R"], dl_bp["P_R"], "TypeI", True,
    ))
    plot_rows.append((
        f"POOLED Pan-B-NHL Type I R (k=6, n=1,773, I²={ms_bp['I2_R']:.0f}%)",
        ms_bp["HR_R"], ms_bp["CI_lo_R"], ms_bp["CI_hi_R"], ms_bp["P_R"], "TypeI", True,
    ))
    plot_rows.append(("", np.nan, np.nan, np.nan, np.nan, "Gap", False))
    for _, r in g_c.iterrows():
        plot_rows.append((r["label"], r["hr"], r["ci_low"], r["ci_high"], r["p"], "Ctrl", False))
    plot_rows.append((
        f"POOLED DLBCL Controls (k=3, n=662, I²={dl_bp['I2_Ctrl']:.0f}%)",
        dl_bp["HR_Ctrl"], dl_bp["CI_lo_Ctrl"], dl_bp["CI_hi_Ctrl"], dl_bp["P_Ctrl"], "Ctrl", True,
    ))
    plot_rows.append((
        f"POOLED Pan-B-NHL Controls (k=5, n=965, I²={ms_bp['I2_Ctrl']:.0f}%)",
        ms_bp["HR_Ctrl"], ms_bp["CI_lo_Ctrl"], ms_bp["CI_hi_Ctrl"], ms_bp["P_Ctrl"], "Ctrl", True,
    ))

    yy_list = np.arange(len(plot_rows))[::-1]
    labels_y = []
    for idx_i, (lbl, hr_v, lo_v, hi_v, p_v, grp, is_pool) in enumerate(plot_rows):
        yy = yy_list[idx_i]
        labels_y.append(lbl)
        if grp == "Gap" or not np.isfinite(hr_v):
            continue
        col = "#b71c1c" if grp == "TypeI" else "#1565c0"
        mk = "D" if is_pool else "o"
        msz = 9.0 if is_pool else 6.2
        lw = 2.6 if is_pool else 1.7
        ax_f.errorbar(hr_v, yy, xerr=[[hr_v - lo_v], [hi_v - hr_v]],
                      fmt=mk, color=col, ecolor=col, elinewidth=lw, capsize=4, markersize=msz)
        txt = f"HR={hr_v:.2f} [{lo_v:.2f}–{hi_v:.2f}] P={p_v:.2g}"
        ax_f.text(hi_v + 0.04, yy, txt, va="center", fontsize=7.9 if not is_pool else 8.2,
                  fontweight="bold" if is_pool else "normal", color=col)
    ax_f.axvline(1.0, color="black", linestyle="--", lw=1.0)
    ax_f.set_yticks(yy_list)
    ax_f.set_yticklabels(labels_y, fontsize=8.2)
    ax_f.set_xlim(0.45, max(forest_df["ci_high"].max() + 0.95, 2.62))
    ax_f.set_xlabel("Multivariable Adjusted Hazard Ratio (+1 SD CD20_IRS_Bpure)")
    ax_f.set_title(
        f"A. DLBCL (N = 2,257) & Pan-B-NHL (N = 2,738) Random-Effects Meta-Analysis\n"
        f"DLBCL P_int = {dl_bp['P_int']:.4f} (PFS-Only P_int = 0.0026; OS-Only P_int = 0.0078) | Pan-B-NHL P_int = {ms_bp['P_int']:.3f}"
    )

    # Panel B: DLBCL Predictive Specificity Benchmark across ALL 13 Models (including SingleSample!)
    ax_m = axes[1]
    keep_scores = [
        "GENE_MS4A1", "GENE_FCGR2B", "FCGR2B_LinBpure", "FCGR2B_Bpure", "STOICH_Bpure",
        "C2_RECYCLING_SALVAGE", "D2_ER_EXPORT_TRAP", "CD20_IRS_v0", "CD20_IRS_LinBpure",
        "CD20_IRS_Bpure", "CD20_IRS_FullMech", "CD20_IRS_SingleSample", "CD20_IntPred_ML",
    ]
    ms_plot = dlbcl_meta[dlbcl_meta["score"].isin(keep_scores)].copy()
    ms_plot["gap"] = np.log(ms_plot["HR_R"]) - np.log(ms_plot["HR_Ctrl"])
    ms_plot = ms_plot.sort_values("gap", ascending=True)
    ym = np.arange(len(ms_plot))
    h = 0.36
    ax_m.barh(ym - h / 2, np.log(ms_plot["HR_R"]), height=h, color="#c62828", alpha=0.88, label="DLBCL Type I R (k=4, n=1,595)")
    ax_m.barh(ym + h / 2, np.log(ms_plot["HR_Ctrl"]), height=h, color="#1565c0", alpha=0.88, label="DLBCL Controls (k=3, n=662)")
    ax_m.axvline(0, color="black", linestyle="--", lw=0.9)
    for idx_i, (_, r) in enumerate(ms_plot.iterrows()):
        if r["P_int"] < 0.10:
            star = "**" if r["P_int"] < 0.01 else ("*" if r["P_int"] < 0.05 else "†")
            mx = max(np.log(r["HR_R"]), np.log(r["HR_Ctrl"]), 0) + 0.012
            ax_m.text(mx, idx_i, f"P_int={r['P_int']:.4f}{star}" if r["P_int"] < 0.01 else f"P_int={r['P_int']:.3f}{star}",
                      va="center", fontsize=7.9, fontweight="bold", color="#b71c1c")
    ax_m.set_yticks(ym)
    ax_m.set_yticklabels(ms_plot["score"], fontsize=8.4)
    ax_m.set_xlim(-0.22, 0.36)
    ax_m.set_ylim(-1.1, len(ms_plot) - 0.3)
    ax_m.set_xlabel("Pooled Random-Effects log(HR) (+1 SD)")
    ax_m.set_title("B. DLBCL Head-to-Head Specificity Benchmark (Parsimony Wins)\n(Stoichiometric & Single-Sample Models Outperform Single Genes & ML)")
    ax_m.legend(loc="lower right", fontsize=8.0, frameon=True)

    plt.tight_layout()
    out5 = FIGS / "fig5_pan_bnhl_meta_analysis_and_benchmark.png"
    plt.savefig(out5, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[Updated] {out5}", flush=True)


def rebuild_fig6() -> None:
    nnt_df = pd.read_csv(TABLES / "exp6c_goya_nnt_ci_bootstrap.csv")
    qcox = pd.read_csv(TABLES / "exp6a_four_quadrant_multivariable_cox.csv")
    ct_prev = pd.read_csv(TABLES / "exp5c_pan_bnhl_quadrant_prevalence.csv", index_col=0)
    sens_meta = pd.read_csv(TABLES / "exp6d_sensitivity_meta_analysis.csv")

    sns.set_theme(style="whitegrid", font_scale=0.95)
    fig, axes = plt.subplots(2, 2, figsize=(16.0, 11.6))

    # Panel A: GOYA Precision Allocation 3-Yr PFS ARR (%) with 2,000-Bootstrap 95% CIs!
    ax0 = axes[0, 0]
    pick_strata = [
        ("All GOYA Patients", "All-Comers\n(n=553)"),
        ("SingleSample < Median", "SingleSample\n< Median"),
        ("SingleSample >= Median", "SingleSample\n>= Median"),
        ("SingleSample Top Tertile", "SingleSample\nTop Tertile"),
        ("CD20_IRS_Bpure >= Median", "CD20_IRS_Bpure\n>= Median"),
        ("CD20_IRS_Bpure Top Tertile", "CD20_IRS_Bpure\nTop Tertile"),
        ("High-FCGR2B Quadrants (Q2+Q4)", "High-FCGR2B\nQ2+Q4 (n=277)"),
    ]
    sub_nnt = nnt_df.set_index("stratum").loc[[k for k, _ in pick_strata]].reset_index()
    sub_nnt["label"] = [v for _, v in pick_strata]
    x = np.arange(len(sub_nnt))
    vals = sub_nnt["ARR_pct"].values
    err_lo = vals - sub_nnt["ARR_Boot_95CI_lo"].values
    err_hi = sub_nnt["ARR_Boot_95CI_hi"].values - vals
    colors = ["#78909c", "#90a4ae", "#1976d2", "#0d47a1", "#42a5f5", "#1e88e5", "#00897b"]
    ax0.bar(x, vals, color=colors, alpha=0.88, width=0.60, edgecolor="black", lw=0.5)
    ax0.errorbar(x, vals, yerr=[err_lo, err_hi], fmt="none", ecolor="#263238", elinewidth=1.6, capsize=4)
    ax0.axhline(0, color="black", lw=1.0, linestyle="--")
    for xi, r in sub_nnt.iterrows():
        p_s = f"adj P={r['P_adj']:.3f}" if r["P_adj"] >= 0.01 else f"adj P={r['P_adj']:.4f}**"
        nnt_s = f"NNT={r['NNT_point']:.0f}\n" if np.isfinite(r["NNT_point"]) else ""
        if r["ARR_pct"] >= 0:
            ax0.text(xi, r["ARR_Boot_95CI_hi"] + 1.2, f"{r['ARR_pct']:+.1f}%\n{nnt_s}{p_s}", ha="center", va="bottom",
                     fontsize=7.3, fontweight="bold" if r["P_adj"] < 0.05 else "normal",
                     color="#0d47a1" if r["P_adj"] < 0.05 else "#455a64")
        else:
            ax0.text(xi, r["ARR_Boot_95CI_lo"] - 1.2, f"{r['ARR_pct']:+.1f}%\n{p_s}", ha="center", va="top",
                     fontsize=7.3, fontweight="normal", color="#455a64")
    ax0.set_xticks(x)
    ax0.set_xticklabels(sub_nnt["label"], fontsize=8.0)
    ax0.set_ylim(-26, 42)
    ax0.set_ylabel("3-Year PFS Benefit: Obinutuzumab − Rituximab (%, 95% Bootstrap CI)")
    ax0.set_title("A. GOYA Precision Allocation: 3-Yr PFS ARR & Bootstrap 95% CIs\n(Cohort-Free SingleSample Top Tertile: +17.0% [3.6–30.9%], NNT=6, adj. HR=0.46, P=0.0049)")

    # Panel B: Multivariable-Adjusted Four-Quadrant Cox HRs (Q2/Q3/Q4 vs Q1, Adj. Clin+COO+B-Purity)
    ax1 = axes[0, 1]
    keep_cohorts = ["GOYA-R (PFS)", "LYSA-R (PFS)", "HMRN-R (OS)", "GOYA-G (PFS)", "HMRN-PureNonR (OS)"]
    q_sub = qcox[(qcox["model"] == "Adj_Clin_COO_Purity") & (qcox["cohort"].isin(keep_cohorts))].copy()
    qpiv = q_sub.pivot(index="contrast", columns="cohort", values="hr").reindex(
        index=["Q2_vs_Q1", "Q3_vs_Q1", "Q4_vs_Q1"], columns=keep_cohorts,
    )
    qpiv_p = q_sub.pivot(index="contrast", columns="cohort", values="p").reindex(
        index=["Q2_vs_Q1", "Q3_vs_Q1", "Q4_vs_Q1"], columns=keep_cohorts,
    )
    annot_mat = pd.DataFrame("", index=qpiv.index, columns=qpiv.columns)
    for ri in qpiv.index:
        for ci in qpiv.columns:
            hv, pv = qpiv.loc[ri, ci], qpiv_p.loc[ri, ci]
            star = "***" if pv < 0.001 else ("**" if pv < 0.01 else ("*" if pv < 0.05 else ""))
            annot_mat.loc[ri, ci] = f"{hv:.2f}{star}\n(P={pv:.3f})" if pv >= 0.001 else f"{hv:.2f}{star}\n(P={pv:.1e})"
    qpiv.index = [
        "Q2 vs Q1\n(High-FCGR2B / High-CD20)",
        "Q3 vs Q1\n(Low-FCGR2B / Low-CD20)",
        "Q4 vs Q1\n(High-FCGR2B / Low-CD20)",
    ]
    qpiv.columns = [
        "GOYA-R\n(PFS, n=272)",
        "LYSA-R\n(PFS, n=204)",
        "HMRN-R\n(OS, n=887)",
        "GOYA-G [Ctrl]\n(PFS, n=281)",
        "HMRN Non-R [Ctrl]\n(OS, n=201)",
    ]
    sns.heatmap(
        qpiv, annot=annot_mat.values, fmt="", cmap="RdBu_r", center=1.0, vmin=0.60, vmax=2.45,
        linewidths=0.8, ax=ax1, cbar_kws={"label": "Adjusted HR vs. Optimal Q1 (Clin + COO + Purity)"},
    )
    ax1.set_title("B. Multivariable Four-Quadrant Cox HRs (Adj. IPI + COO + B-Cell Purity)\n(Q2 & Q4 Fail Specifically Under Rituximab; Fully Nullified in Obinutuzumab & Non-R)")
    ax1.set_ylabel("")
    ax1.set_xlabel("")
    ax1.tick_params(axis="x", rotation=0, labelsize=8.0)
    ax1.tick_params(axis="y", rotation=0, labelsize=8.2)

    # Panel C: Pan-B-NHL 4-Quadrant Prevalence (GSE132929)
    ax2 = axes[1, 0]
    q_order = [
        "Q1: Low-FCGR2B / High-CD20",
        "Q2: High-FCGR2B / High-CD20",
        "Q3: Low-FCGR2B / Low-CD20",
        "Q4: High-FCGR2B / Low-CD20",
    ]
    ent_ord = [e for e in ["MCL", "DLBCL-ABC", "MZL", "FL", "DLBCL-GCB", "BL"] if e in ct_prev.index]
    ct_sub = ct_prev.loc[ent_ord, [q for q in q_order if q in ct_prev.columns]]
    q_colors = ["#1565c0", "#fb8c00", "#78909c", "#b71c1c"]
    ct_sub.plot(kind="bar", stacked=True, color=q_colors, ax=ax2, width=0.64, edgecolor="white")
    ax2.set_ylim(0, 128)
    ax2.set_ylabel("Patient Proportion (%)")
    ax2.set_xlabel("")
    ax2.tick_params(axis="x", rotation=0, labelsize=9.0)
    ax2.set_title("C. Pan-B-NHL Therapeutic Quadrant Landscape (GSE132929, n = 285)\n(MCL = 90.7% & MZL = 73.9% High-FCGR2B Q2/Q4 vs. FL = 27.7% Optimal Q1)")
    ax2.legend(title="", fontsize=7.6, loc="upper center", ncol=2, frameon=True)

    # Panel D: Component Ablation & Endpoint-Stratified Specificity Heatmap (including SingleSample!)
    ax3 = axes[1, 1]
    ab_scores = [
        "GENE_MS4A1", "GENE_FCGR2B", "FCGR2B_Bpure", "STOICH_Bpure",
        "C2_RECYCLING_SALVAGE", "D2_ER_EXPORT_TRAP",
        "CD20_IRS_v0", "CD20_IRS_Bpure", "CD20_IRS_SingleSample", "CD20_IRS_FullMech", "CD20_IntPred_ML",
    ]
    m_prim = sens_meta[sens_meta["analysis"] == "1_DLBCL_Primary_All4"].set_index("score").reindex(ab_scores)
    m_pfs = sens_meta[sens_meta["analysis"] == "2_DLBCL_PFS_Only"].set_index("score").reindex(ab_scores)
    m_os = sens_meta[sens_meta["analysis"] == "3_DLBCL_OS_Only"].set_index("score").reindex(ab_scores)
    m_pan = sens_meta[sens_meta["analysis"] == "4_PanBNHL_MCL_OS"].set_index("score").reindex(ab_scores)

    ab_mat = pd.DataFrame({
        "DLBCL PFS\nType I (k=2)": m_pfs["HR_R"],
        "DLBCL OS\nType I (k=4)": m_os["HR_R"],
        "DLBCL All\nType I (k=4)": m_prim["HR_R"],
        "DLBCL All\nCtrl (k=3)": m_prim["HR_Ctrl"],
        "Pan-B-NHL\nType I (k=6)": m_pan["HR_R"],
        "Pan-B-NHL\nCtrl (k=5)": m_pan["HR_Ctrl"],
    })
    sns.heatmap(
        ab_mat, annot=True, fmt=".2f", cmap="RdBu_r", center=1.0, vmin=0.76, vmax=1.38,
        linewidths=0.6, ax=ax3, cbar_kws={"label": "Pooled Adjusted Hazard Ratio (+1 SD)"},
    )
    ax3.set_title("D. Component Ablation & Endpoint-Stratified Meta-Analysis\n(Parsimonious Stoichiometry & SingleSample Maximize Type I Specificity)")
    ax3.set_ylabel("")
    ax3.tick_params(axis="x", rotation=12, labelsize=8.0)
    ax3.tick_params(axis="y", labelsize=8.2)

    plt.tight_layout()
    out6 = FIGS / "fig6_clinical_translation_and_quadrant_framework.png"
    plt.savefig(out6, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[Updated] {out6}", flush=True)


if __name__ == "__main__":
    rebuild_fig1()
    rebuild_fig4_and_fig5()
    rebuild_fig6()
