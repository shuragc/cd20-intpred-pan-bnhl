"""
Experiment 2: Pan-B-NHL CD20 Internalization Landscape & Dynamic Regulation
  2A. Unified-Platform Nodal Pan-B-NHL Atlas (GSE132929, n=290, GPL570):
      DLBCL (ABC/GCB), FL, MCL, MZL, BL — zero cross-platform batch effect!
  2B. Purified Leukemic B-Cell Malignancy Atlas (GSE79196, n=189, GPL570):
      CLL, MCL, SMZL, FL — zero TME contamination!
  2C. Microenvironmental Plasticity in Paired LN vs PB MCL (GSE70910, n=55, GPL570)
  2D. MZL Subtype Resolution (GSE146814 n=65 + GSE35348 n=27: EMZL/NMZL/SMZL)
      & In-Vivo Human Rituximab Longitudinal Response (GSE15490 CLL, n=50)
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

from cd20_gene_modules import GPL570_PREFERRED_PROBES
from cd20_modeling_utils import (
    collapse_probes_to_genes,
    compute_cd20_features,
    load_platform_map,
    parse_series_matrix,
)

WS = Path(__file__).resolve().parent.parent
RAW = WS / "data" / "raw"
PROC = WS / "data" / "processed"
TABLES = WS / "results" / "tables"
FIGS = WS / "results" / "figures"


def standardize_entity_132929(diag: str, title: str, coo_score: float) -> str:
    s = f"{diag} {title}".lower()
    if "mantle" in s or "mcl" in s:
        return "MCL"
    if "marginal" in s or "mzl" in s or "malt" in s:
        return "MZL"
    if "follicular" in s or "fl_" in s:
        return "FL"
    if "burkitt" in s or "bl_" in s:
        return "BL"
    if "dlbcl" in s or "diffuse large" in s:
        return "DLBCL-ABC" if coo_score > 0 else "DLBCL-GCB"
    if "cll" in s or "sll" in s:
        return "CLL/SLL"
    return "Other"


def standardize_entity_79196(title: str, source: str, extra: str) -> str:
    s = f"{title} {source} {extra}".lower()
    if "cll" in s or "chronic lymphocytic" in s:
        return "CLL"
    if "mcl" in s or "mantle" in s:
        return "MCL"
    if "smzl" in s or "splenic marginal" in s or "mzl" in s:
        return "SMZL"
    if "fl " in s or s.startswith("fl") or "follicular" in s:
        return "FL"
    if "hcl" in s or "hairy" in s:
        return "HCL"
    if "lpl" in s or "walden" in s:
        return "LPL"
    return "Other"


def run_gse132929_nodal_atlas(gpl570_map: pd.DataFrame) -> pd.DataFrame:
    print("\n================ Exp 2A: GSE132929 Unified-Platform Nodal Pan-B-NHL Atlas (n=290) ================", flush=True)
    meta, pexpr = parse_series_matrix(RAW / "GSE132929/GSE132929_series_matrix.txt.gz", load_expr=True)
    assert pexpr is not None
    gexpr = collapse_probes_to_genes(pexpr, gpl570_map, preferred_probes=GPL570_PREFERRED_PROBES)
    feats, betas = compute_cd20_features(gexpr, compute_ss_ranks=True)
    print(f"GSE132929 genes={gexpr.shape[0]}, samples={gexpr.shape[1]}, TME betas={betas}", flush=True)
    print("Meta cols:", list(meta.columns), flush=True)

    df = meta.join(feats)
    diag_col = [c for c in meta.columns if "diag" in c or "disease" in c or "type" in c]
    dcol = diag_col[0] if diag_col else "title"
    coo_diff = df["DLBCL_ABC"] - df["DLBCL_GCB"]
    df["entity"] = [
        standardize_entity_132929(str(df.loc[i, dcol]), str(df.loc[i, "title"]), float(coo_diff.loc[i]))
        for i in df.index
    ]
    print("Entity counts:", df["entity"].value_counts().to_dict(), flush=True)

    keep_ent = [e for e in ["MCL", "DLBCL-ABC", "MZL", "FL", "DLBCL-GCB", "BL"] if (df["entity"] == e).sum() >= 8]
    sub = df[df["entity"].isin(keep_ent)].copy()

    # Summary statistics by entity
    cols_eval = [
        "RAW_MS4A1", "RAW_FCGR2B", "RAW_FCGR2B_Bpure", "LOG_RATIO_FCGR2B_Bpure_MS4A1",
        "C2_RECYCLING_SALVAGE", "D2_ER_EXPORT_TRAP", "B1_CD20_MEMBRANE_PARTNERS",
        "CD20_IRS_Bpure", "CD20_IRS_SingleSample", "TME_MYELOID", "TME_FDC_STROMA",
    ]
    sum_df = sub.groupby("entity")[cols_eval].agg(["count", "mean", "median", "std"])
    sum_df.columns = [f"{a}_{b}" for a, b in sum_df.columns]
    sum_df.to_csv(TABLES / "exp2a_gse132929_pan_bnhl_summary.csv")

    # Kruskal-Wallis & pairwise Mann-Whitney vs GCB-DLBCL / FL
    kw_rows = []
    for metric in ["RAW_FCGR2B_Bpure", "LOG_RATIO_FCGR2B_Bpure_MS4A1", "CD20_IRS_Bpure", "CD20_IRS_SingleSample", "RAW_MS4A1"]:
        groups = [sub.loc[sub["entity"] == e, metric].dropna().values for e in keep_ent]
        h_stat, p_kw = stats.kruskal(*groups)
        kw_rows.append({"dataset": "GSE132929_Nodal", "metric": metric, "kw_H": h_stat, "kw_P": p_kw})
        print(f"  Kruskal-Wallis {metric:30s}: H = {h_stat:6.2f}, P = {p_kw:.3e}", flush=True)

    # Report median CD20_IRS_Bpure and % High-Risk (top quartile across pan-B-NHL & >0 median)
    thr_q75 = float(sub["CD20_IRS_Bpure"].quantile(0.75))
    thr_med = float(sub["CD20_IRS_Bpure"].median())
    prev_rows = []
    for e in keep_ent:
        es = sub[sub["entity"] == e]
        prev_rows.append({
            "entity": e,
            "n": len(es),
            "median_FCGR2B_Bpure": float(es["RAW_FCGR2B_Bpure"].median()),
            "median_MS4A1": float(es["RAW_MS4A1"].median()),
            "median_Stoich_log2": float(es["LOG_RATIO_FCGR2B_Bpure_MS4A1"].median()),
            "median_CD20_IRS_Bpure": float(es["CD20_IRS_Bpure"].median()),
            "pct_above_panBNHL_median": float(100.0 * (es["CD20_IRS_Bpure"] >= thr_med).mean()),
            "pct_top_quartile_HighRisk": float(100.0 * (es["CD20_IRS_Bpure"] >= thr_q75).mean()),
        })
    prev_df = pd.DataFrame(prev_rows).sort_values("median_CD20_IRS_Bpure", ascending=False)
    prev_df.to_csv(TABLES / "exp2a_gse132929_highrisk_prevalence.csv", index=False)
    print("\n--- GSE132929 Pan-B-NHL CD20 Internalization Hierarchy ---", flush=True)
    print(prev_df.to_string(index=False), flush=True)
    sub.to_csv(PROC / "clean_GSE132929_features.csv")
    return sub


def run_gse79196_leukemic_atlas(gpl570_map: pd.DataFrame) -> pd.DataFrame:
    print("\n================ Exp 2B: GSE79196 Purified Leukemic Pan-B-NHL Atlas (n=189) ================", flush=True)
    meta, pexpr = parse_series_matrix(RAW / "GSE79196/GSE79196_series_matrix.txt.gz", load_expr=True)
    assert pexpr is not None
    gexpr = collapse_probes_to_genes(pexpr, gpl570_map, preferred_probes=GPL570_PREFERRED_PROBES)
    feats, betas = compute_cd20_features(gexpr, compute_ss_ranks=True)
    print(f"GSE79196 genes={gexpr.shape[0]}, samples={gexpr.shape[1]}, TME betas={betas}", flush=True)

    df = meta.join(feats)
    extra_cols = [c for c in meta.columns if c not in {"title", "source"}]
    df["entity"] = [
        standardize_entity_79196(
            str(df.loc[i, "title"]),
            str(df.loc[i, "source"]),
            " ".join(str(df.loc[i, c]) for c in extra_cols),
        )
        for i in df.index
    ]
    print("Entity counts:", df["entity"].value_counts().to_dict(), flush=True)
    keep_ent = [e for e in ["CLL", "MCL", "SMZL", "FL", "LPL", "HCL"] if (df["entity"] == e).sum() >= 5]
    sub = df[df["entity"].isin(keep_ent)].copy()

    rows = []
    for e in keep_ent:
        es = sub[sub["entity"] == e]
        rows.append({
            "entity": e,
            "n": len(es),
            "median_RAW_FCGR2B": float(es["RAW_FCGR2B"].median()),
            "median_RAW_MS4A1": float(es["RAW_MS4A1"].median()),
            "median_LOG_RATIO_FCGR2B_MS4A1": float(es["LOG_RATIO_FCGR2B_MS4A1"].median()),
            "median_CD20_IRS_Bpure": float(es["CD20_IRS_Bpure"].median()),
            "median_CD20_IRS_SingleSample": float(es["CD20_IRS_SingleSample"].median()),
        })
    res_df = pd.DataFrame(rows).sort_values("median_CD20_IRS_Bpure", ascending=False)
    res_df.to_csv(TABLES / "exp2b_gse79196_leukemic_hierarchy.csv", index=False)
    groups = [sub.loc[sub["entity"] == e, "CD20_IRS_Bpure"].dropna().values for e in keep_ent]
    h_stat, p_kw = stats.kruskal(*groups)
    print(f"Kruskal-Wallis CD20_IRS_Bpure across leukemic B-NHL: H = {h_stat:.2f}, P = {p_kw:.3e}", flush=True)
    print(res_df.to_string(index=False), flush=True)
    sub.to_csv(PROC / "clean_GSE79196_features.csv")
    return sub


def run_gse70910_mcl_ln_vs_pb(gpl570_map: pd.DataFrame) -> pd.DataFrame:
    print("\n================ Exp 2C: GSE70910 Paired MCL Lymph Node vs Peripheral Blood (n=55) ================", flush=True)
    meta, pexpr = parse_series_matrix(RAW / "GSE70910/GSE70910_series_matrix.txt.gz", load_expr=True)
    assert pexpr is not None
    gexpr = collapse_probes_to_genes(pexpr, gpl570_map, preferred_probes=GPL570_PREFERRED_PROBES)
    feats, _ = compute_cd20_features(gexpr, compute_ss_ranks=True)
    df = meta.join(feats)
    print("Meta cols:", list(meta.columns), flush=True)
    # Identify LN vs PB compartment directly from tissue column (avoid matching "lymph" in "Mantle cell lymphoma"!)
    t_str = df.get("tissue", pd.Series("", index=df.index)).astype(str).str.lower()
    df["compartment"] = np.where(
        t_str.str.contains("peripheral|blood"), "Peripheral Blood (CD19+)",
        np.where(t_str.str.contains("purified lymph"), "Purified Lymph Node (CD19+)",
                 np.where(t_str.str.contains("lymph node"), "Unpurified Lymph Node", "Other")),
    )
    df["comp_simple"] = np.where(t_str.str.contains("peripheral|blood"), "Peripheral Blood", np.where(t_str.str.contains("lymph node"), "Lymph Node", "Other"))
    print("Compartments (detailed):", df["compartment"].value_counts().to_dict(), flush=True)
    print("Compartments (simple):", df["comp_simple"].value_counts().to_dict(), flush=True)

    sub = df[df["comp_simple"].isin(["Lymph Node", "Peripheral Blood"])].copy()
    rows = []
    for feat in ["RAW_FCGR2B", "RAW_FCGR2B_LinBpure", "RAW_FCGR2B_Bpure", "RAW_MS4A1", "LOG_RATIO_FCGR2B_Bpure_MS4A1", "C2_RECYCLING_SALVAGE", "D2_ER_EXPORT_TRAP", "CD20_IRS_Bpure", "RAW_CD37", "TME_MYELOID"]:
        a = sub.loc[sub["comp_simple"] == "Lymph Node", feat].dropna()
        b = sub.loc[sub["comp_simple"] == "Peripheral Blood", feat].dropna()
        if len(a) >= 4 and len(b) >= 4:
            _, p_val = stats.mannwhitneyu(a, b)
            rows.append({
                "feature": feat,
                "n_LN": len(a), "mean_LN": float(a.mean()),
                "n_PB": len(b), "mean_PB": float(b.mean()),
                "diff_LN_minus_PB": float(a.mean() - b.mean()),
                "mw_p": float(p_val),
            })
    res_df = pd.DataFrame(rows)
    res_df.to_csv(TABLES / "exp2c_gse70910_mcl_ln_vs_pb.csv", index=False)
    print(res_df.to_string(index=False), flush=True)
    return sub


def run_mzl_and_cll_ritux_dynamics(gpl570_map: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    print("\n================ Exp 2D: MZL Subtypes (GSE146814) & In-Vivo Rituximab Perturbation (GSE15490 CLL) ================", flush=True)
    # 1) GSE146814 MZL subtypes
    meta_m, pexpr_m = parse_series_matrix(RAW / "GSE146814/GSE146814_series_matrix.txt.gz", load_expr=True)
    assert pexpr_m is not None
    gexpr_m = collapse_probes_to_genes(pexpr_m, gpl570_map, preferred_probes=GPL570_PREFERRED_PROBES)
    feats_m, betas_m = compute_cd20_features(gexpr_m, compute_ss_ranks=True)
    mzl_df = meta_m.join(feats_m)
    lcol = [c for c in meta_m.columns if "type" in c or "sub" in c or "diag" in c]
    mzl_col = lcol[0] if lcol else "title"
    mzl_df["mzl_subtype"] = mzl_df[mzl_col].astype(str)
    print("GSE146814 MZL subtypes:", mzl_df["mzl_subtype"].value_counts().to_dict(), "TME betas:", betas_m, flush=True)
    mzl_sum = mzl_df.groupby("mzl_subtype")[["RAW_MS4A1", "RAW_FCGR2B", "RAW_FCGR2B_Bpure", "LOG_RATIO_FCGR2B_Bpure_MS4A1", "CD20_IRS_Bpure", "TME_MYELOID"]].agg(["count", "median", "mean"])
    mzl_sum.columns = [f"{a}_{b}" for a, b in mzl_sum.columns]
    mzl_sum.to_csv(TABLES / "exp2d_gse146814_mzl_subtypes.csv")
    print(mzl_sum.to_string(), flush=True)

    # 1b) GSE35348 SMZL (n=27, GPL570)
    p35 = RAW / "GSE35348/GSE35348_series_matrix.txt.gz"
    if p35.exists():
        meta_s, pexpr_s = parse_series_matrix(p35, load_expr=True)
        assert pexpr_s is not None
        gexpr_s = collapse_probes_to_genes(pexpr_s, gpl570_map, preferred_probes=GPL570_PREFERRED_PROBES)
        feats_s, betas_s = compute_cd20_features(gexpr_s, compute_ss_ranks=True)
        smzl_df = meta_s.join(feats_s)
        print(
            f"GSE35348 SMZL (n={len(smzl_df)}): median RAW_MS4A1={smzl_df['RAW_MS4A1'].median():.2f}, "
            f"RAW_FCGR2B={smzl_df['RAW_FCGR2B'].median():.2f}, FCGR2B_Bpure={smzl_df['RAW_FCGR2B_Bpure'].median():.2f}, "
            f"Stoich={smzl_df['LOG_RATIO_FCGR2B_Bpure_MS4A1'].median():.2f}, SS-Rank={smzl_df['CD20_IRS_SingleSample'].median():.3f} | betas={betas_s}",
            flush=True,
        )
        smzl_df.to_csv(PROC / "clean_SMZL_GSE35348_features.csv")

    # 2) GSE15490 In-vivo CLL longitudinal Rituximab perturbation (MATCHED PAIRED n=10 Rituximab/RFC vs n=10 FC chemo-only control!)
    meta_c, pexpr_c = parse_series_matrix(RAW / "GSE15490/GSE15490_series_matrix.txt.gz", load_expr=True)
    assert pexpr_c is not None
    gexpr_c = collapse_probes_to_genes(pexpr_c, gpl570_map, preferred_probes=GPL570_PREFERRED_PROBES)
    feats_c, _ = compute_cd20_features(gexpr_c, compute_ss_ranks=True)
    cll_df = meta_c.join(feats_c)
    tcol = [c for c in meta_c.columns if "treat" in c]
    tname = tcol[0] if tcol else "title"
    cll_df["tx_group"] = cll_df[tname].astype(str)
    cll_df["rep"] = cll_df["title"].astype(str).str.extract(r"rep(\d+)")[0].astype(float)
    print("GSE15490 treatment groups:", cll_df["tx_group"].value_counts().to_dict(), flush=True)

    paired_rows = []
    for contrast, g_pre, g_post in [
        ("After_Rituximab_vs_Before_R", "before Rituximab (control)", "after Rituximab"),
        ("After_RFC_vs_Before_R", "before Rituximab (control)", "after RFC"),
        ("After_FC_vs_Before_FC_Control", "before FC (control)", "after FC"),
    ]:
        a = cll_df[cll_df["tx_group"] == g_pre].sort_values("rep")
        b = cll_df[cll_df["tx_group"] == g_post].sort_values("rep")
        if len(a) == len(b) and len(a) >= 5:
            for feat in ["RAW_MS4A1", "RAW_FCGR2B", "LOG_RATIO_FCGR2B_MS4A1", "RAW_CD37", "C2_RECYCLING_SALVAGE", "D2_ER_EXPORT_TRAP", "COMPLEMENT_INHIB"]:
                delta = b[feat].values - a[feat].values
                _, pt = stats.ttest_rel(b[feat].values, a[feat].values)
                _, pw = stats.wilcoxon(b[feat].values, a[feat].values)
                paired_rows.append({
                    "contrast": contrast, "feature": feat, "n_pairs": len(a),
                    "mean_pre": float(a[feat].mean()), "mean_post": float(b[feat].mean()),
                    "delta_post_minus_pre": float(delta.mean()),
                    "paired_t_p": float(pt), "wilcoxon_p": float(pw),
                })
    cll_paired = pd.DataFrame(paired_rows)
    cll_paired.to_csv(TABLES / "exp2d_gse15490_cll_ritux_dynamics.csv", index=False)
    print("\n--- GSE15490 In-Vivo Paired CLL Perturbation (Rituximab vs FC Control) ---", flush=True)
    print(cll_paired.to_string(index=False), flush=True)
    return mzl_df, cll_df


def plot_fig2(
    nodal_df: pd.DataFrame,
    leuk_df: pd.DataFrame,
    mcl_comp_df: pd.DataFrame,
    cll_pert_df: pd.DataFrame,
) -> None:
    sns.set_theme(style="whitegrid", font_scale=0.98)
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 11.5))

    # Panel A: GSE132929 Nodal Pan-B-NHL CD20_IRS_Bpure Hierarchy
    ax0 = axes[0, 0]
    order_a = nodal_df.groupby("entity")["CD20_IRS_Bpure"].median().sort_values(ascending=False).index.tolist()
    pal_a = {"MCL": "#c62828", "DLBCL-ABC": "#ef6c00", "MZL": "#fbc02d", "FL": "#42a5f5", "DLBCL-GCB": "#1565c0", "BL": "#546e7a"}
    sns.violinplot(data=nodal_df, x="entity", y="CD20_IRS_Bpure", hue="entity", order=order_a, hue_order=order_a,
                   palette=[pal_a.get(e, "#90a4ae") for e in order_a], legend=False, inner="box", cut=0, alpha=0.85, ax=ax0)
    ax0.axhline(0, color="black", linestyle="--", lw=0.9)
    kw_a = stats.kruskal(*[nodal_df.loc[nodal_df["entity"] == e, "CD20_IRS_Bpure"].dropna() for e in order_a])
    ax0.set_xlabel("")
    ax0.set_ylabel("TME-Deconvolved CD20 Internalization Risk (CD20-IRS_Bpure)")
    ax0.set_title(f"A. Unified-Platform Nodal Pan-B-NHL Atlas (GSE132929, n={len(nodal_df)})\nKruskal-Wallis H = {kw_a.statistic:.1f}, P = {kw_a.pvalue:.2e}")
    for idx_i, e in enumerate(order_a):
        n_e = int((nodal_df["entity"] == e).sum())
        ax0.text(idx_i, nodal_df["CD20_IRS_Bpure"].min() - 0.35, f"n={n_e}", ha="center", fontsize=8.5, fontweight="bold")

    # Panel B: GSE79196 Purified Leukemic Pan-B-NHL Stoichiometry (Zero TME!)
    ax1 = axes[0, 1]
    order_b = leuk_df.groupby("entity")["LOG_RATIO_FCGR2B_MS4A1"].median().sort_values(ascending=False).index.tolist()
    pal_b = {"CLL": "#880e4f", "MCL": "#c62828", "SMZL": "#fbc02d", "FL": "#42a5f5", "LPL": "#7b1fa2", "HCL": "#00897b"}
    sns.boxplot(data=leuk_df, x="entity", y="LOG_RATIO_FCGR2B_MS4A1", hue="entity", order=order_b, hue_order=order_b,
                palette=[pal_b.get(e, "#90a4ae") for e in order_b], legend=False, width=0.55, showfliers=False, ax=ax1)
    sns.stripplot(data=leuk_df, x="entity", y="LOG_RATIO_FCGR2B_MS4A1", order=order_b,
                  color="black", alpha=0.35, size=3.5, jitter=0.18, ax=ax1)
    kw_b = stats.kruskal(*[leuk_df.loc[leuk_df["entity"] == e, "LOG_RATIO_FCGR2B_MS4A1"].dropna() for e in order_b])
    ax1.set_xlabel("")
    ax1.set_ylabel("Pure Tumor B-Cell log2(FCGR2B / MS4A1) Ratio")
    ax1.set_title(f"B. Purified Leukemic B-NHL (GSE79196, n={len(leuk_df)}, Zero TME)\nKruskal-Wallis H = {kw_b.statistic:.1f}, P = {kw_b.pvalue:.2e}")

    # Panel C: Pan-B-NHL High-Risk Internalization Prevalence (Clinical Stratification Estimate)
    ax2 = axes[1, 0]
    thr75 = float(nodal_df["CD20_IRS_Bpure"].quantile(0.75))
    thr50 = float(nodal_df["CD20_IRS_Bpure"].median())
    prev_plot = []
    for e in order_a:
        es = nodal_df[nodal_df["entity"] == e]["CD20_IRS_Bpure"]
        prev_plot.append({
            "Entity": e,
            "High Risk (>Pan-B-NHL Median)": 100.0 * (es >= thr50).mean(),
            "Very High Risk (Top Quartile)": 100.0 * (es >= thr75).mean(),
        })
    pdf = pd.DataFrame(prev_plot).melt(id_vars="Entity", var_name="Threshold", value_name="Pct")
    sns.barplot(data=pdf, x="Entity", y="Pct", hue="Threshold", palette=["#ef9a9a", "#b71c1c"], ax=ax2)
    ax2.set_ylim(0, 105)
    ax2.set_ylabel("% Patients Classified as High CD20 Internalization Risk")
    ax2.set_xlabel("")
    ax2.set_title("C. Predicted Fraction of High-Internalization Patients Across B-NHL\n(Candidates for Type II Obinutuzumab or Anti-FCGR2B BI-1206)")
    ax2.legend(title="", loc="upper right", fontsize=8.5)

    # Panel D: GSE15490 In-Vivo Paired Human CLL Perturbation (Rituximab vs Non-Rituximab FC Control)
    ax3 = axes[1, 1]
    c_pre_r = cll_pert_df[cll_pert_df["tx_group"] == "before Rituximab (control)"].sort_values("rep")
    c_post_r = cll_pert_df[cll_pert_df["tx_group"] == "after Rituximab"].sort_values("rep")
    c_pre_fc = cll_pert_df[cll_pert_df["tx_group"] == "before FC (control)"].sort_values("rep")
    c_post_fc = cll_pert_df[cll_pert_df["tx_group"] == "after FC"].sort_values("rep")
    if len(c_pre_r) == len(c_post_r) and len(c_pre_fc) == len(c_post_fc) and len(c_pre_r) >= 5:
        d_ms_r = c_post_r["RAW_MS4A1"].values - c_pre_r["RAW_MS4A1"].values
        d_st_r = c_post_r["LOG_RATIO_FCGR2B_MS4A1"].values - c_pre_r["LOG_RATIO_FCGR2B_MS4A1"].values
        d_ms_fc = c_post_fc["RAW_MS4A1"].values - c_pre_fc["RAW_MS4A1"].values
        d_st_fc = c_post_fc["LOG_RATIO_FCGR2B_MS4A1"].values - c_pre_fc["LOG_RATIO_FCGR2B_MS4A1"].values
        _, p_ms_r = stats.wilcoxon(c_post_r["RAW_MS4A1"].values, c_pre_r["RAW_MS4A1"].values)
        _, p_st_r = stats.ttest_rel(c_post_r["LOG_RATIO_FCGR2B_MS4A1"].values, c_pre_r["LOG_RATIO_FCGR2B_MS4A1"].values)
        _, p_ms_fc = stats.wilcoxon(c_post_fc["RAW_MS4A1"].values, c_pre_fc["RAW_MS4A1"].values)
        _, p_st_fc = stats.ttest_rel(c_post_fc["LOG_RATIO_FCGR2B_MS4A1"].values, c_pre_fc["LOG_RATIO_FCGR2B_MS4A1"].values)
        dp_df = pd.DataFrame({
            "Metric": (["Δ MS4A1 (CD20)"] * len(d_ms_r) + ["Δ log2(FCGR2B/MS4A1)"] * len(d_st_r)) * 2,
            "Regimen": ["In-Vivo Rituximab (n=10 pairs)"] * (len(d_ms_r) + len(d_st_r)) + ["FC Chemo Control (n=10 pairs)"] * (len(d_ms_fc) + len(d_st_fc)),
            "Delta": np.concatenate([d_ms_r, d_st_r, d_ms_fc, d_st_fc]),
        })
        sns.boxplot(data=dp_df, x="Metric", y="Delta", hue="Regimen", palette=["#c62828", "#1565c0"], width=0.55, showfliers=False, ax=ax3)
        sns.stripplot(data=dp_df, x="Metric", y="Delta", hue="Regimen", dodge=True, palette=["#4a0000", "#002171"], alpha=0.65, size=4.5, legend=False, ax=ax3)
        ax3.axhline(0, color="black", linestyle="--", lw=1.0)
        ax3.set_ylabel("Paired Post − Pre Change (log2 Expression)")
        ax3.set_xlabel("")
        ax3.set_title(
            f"D. In-Vivo Human Perturbation (GSE15490 Paired CLL B Cells)\n"
            f"Rituximab: MS4A1 P={p_ms_r:.3f}, Ratio P={p_st_r:.3f} | FC Control: MS4A1 P={p_ms_fc:.2f}, Ratio P={p_st_fc:.2f}"
        )
        ax3.legend(title="", loc="lower right", fontsize=8.2)

    plt.tight_layout()
    out_png = FIGS / "fig2_pan_bnhl_cd20_internalization_atlas.png"
    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"\n[Saved] {out_png}", flush=True)


def main() -> None:
    gpl570_map = load_platform_map(RAW / "GPL570.annot.gz")
    nodal_df = run_gse132929_nodal_atlas(gpl570_map)
    leuk_df = run_gse79196_leukemic_atlas(gpl570_map)
    mcl_comp_df = run_gse70910_mcl_ln_vs_pb(gpl570_map)
    mzl_df, cll_pert_df = run_mzl_and_cll_ritux_dynamics(gpl570_map)
    plot_fig2(nodal_df, leuk_df, mcl_comp_df, cll_pert_df)


if __name__ == "__main__":
    main()
