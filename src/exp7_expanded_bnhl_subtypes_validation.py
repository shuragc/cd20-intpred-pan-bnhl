"""
Experiment 7: Expanded Pan-B-NHL Zero-Shot Validation Across All 8 B-Cell Lymphoma Entities
(DLBCL, FL, MCL, MZL [EMZL/NMZL/SMZL], WM/LPL [CD19+ B & CD138+ PC], Burkitt Lymphoma [BL], CLL,
plus Healthy Donor B-Cell & Plasma-Cell Anchors).

Strictly ZERO clinical refitting / ZERO data leakage: applies ONLY the locked white-box formulas
and the frozen GOYA-Rituximab ML weights (data/processed/locked_cd20_intpred_ml_weights.json).

Modules:
  7A. Waldenstrom Macroglobulinemia (WM/LPL) — 4 independent cohorts (N=226):
      * GSE171739 (GPL570, n=105): CTRL -> IgM MGUS -> WM across 49 INTRA-PATIENT PAIRED CD19+ B vs CD138+ PC
      * GSE6691 (GPL96, n=56): 10 INTRA-PATIENT PAIRED WM-BL vs WM-PC + CLL + MM + Healthy B & PC
      * GSE9656 (GPL570, n=37): WM/SMM/MGUS/MM plasma cells
      * GSE232994 (RNA-seq, n=28): WM/IgM-MGUS/CTRL sorted plasma cells & C1/C2/C3 molecular clusters
  7B. Burkitt Lymphoma (BL) — 3 independent multi-platform cohorts (N=416 unique + 75 FFPE replicates):
      * GSE4475 (GPL96, n=221): mBL vs intermediate vs non-mBL DLBCL, IHC CD20 check, Non-R OS control
      * GSE69051 (Illumina FFPE GPL14951, n=159 unique primary + technical replicates): BL vs MYC+ DLBCL vs DLBCL, BL OS, FFPE replicate concordance
      * GSE132929 + cBioPortal MDACC BL OS (GPL570, n=36, 18 deaths)
  7C. Follicular Lymphoma (FL) Expansion — PRIMA Phase III RCT (GSE93261, GPL570, n=149, FLIPI 0-5)
  7D. Mantle Cell Lymphoma (MCL) Expansion — GSE21452 dedup audit (63/64 overlap w/ GSE93291) +
      GSE271503 (RNA-seq, n=32) TP53/MDM2 perturbation mechanistic check + 5-cohort MCL summary
  7E. Marginal Zone Lymphoma (MZL) Synthesis — GSE216340 (Ocular Adnexal MALT/EMZL RNA-seq vs RLH/IOI, n=30) +
      unified EMZL / NMZL / SMZL comparison across 5 cohorts
  7F. Chronic Lymphocytic Leukemia (CLL) Replication — GSE22762-GPL96 (n=44, 0 overlap w/ GPL570) OS & TTT +
      pooled CLL meta-analysis (N=151) + GSE50006 (n=220: 188 CLL vs 32 Normal CD19+ B cells)
  7G. Unified 8-Entity Pan-B-NHL Atlas + Expanded Random-Effects Meta-Analysis
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from cd20_gene_modules import GPL570_PREFERRED_PROBES, ILLUMINA_PREFERRED_PROBES
from cd20_modeling_utils import (
    collapse_probes_to_genes,
    compute_cd20_features,
    fit_cox_single,
    load_platform_map,
    meta_analysis_dl,
    parse_series_matrix,
    zscore_series,
)

WS = Path(__file__).resolve().parent.parent
RAW = WS / "data" / "raw"
PROC = WS / "data" / "processed"
TABLES = WS / "results" / "tables"
TABLES.mkdir(parents=True, exist_ok=True)
PROC.mkdir(parents=True, exist_ok=True)

SCORES_EVAL = [
    "GENE_MS4A1",
    "GENE_FCGR2B",
    "FCGR2B_LinBpure",
    "FCGR2B_Bpure",
    "STOICH_Bpure",
    "C2_RECYCLING_SALVAGE",
    "D2_ER_EXPORT_TRAP",
    "COMPLEMENT_INHIB",
    "GENE_CD37",
    "TME_FDC_STROMA",
    "CD20_IRS_v0",
    "CD20_IRS_LinBpure",
    "CD20_IRS_Bpure",
    "CD20_IRS_FullMech",
    "CD20_IRS_SingleSample",
    "CD20_IntPred_ML",
]


def apply_locked_ml(df: pd.DataFrame, weights: dict[str, float]) -> pd.Series:
    acc = pd.Series(0.0, index=df.index)
    for feat, w in weights.items():
        if feat in df.columns:
            acc = acc + w * df[feat].fillna(0.0)
    return zscore_series(acc)


def assign_quadrants(df: pd.DataFrame, fc_col: str = "FCGR2B_Bpure", ms_col: str = "GENE_MS4A1",
                     fc_thr: float | None = None, ms_thr: float | None = None) -> pd.Series:
    """Assign 4-Quadrant biological state (Q1-Q4) using cohort medians or pan-B-NHL reference thresholds."""
    fc = df[fc_col]
    ms = df[ms_col]
    f_cut = float(fc.median()) if fc_thr is None else fc_thr
    m_cut = float(ms.median()) if ms_thr is None else ms_thr
    out = pd.Series("NA", index=df.index)
    valid = fc.notna() & ms.notna()
    out[valid & (fc < f_cut) & (ms >= m_cut)] = "Q1_LowFCGR2B_HighCD20"
    out[valid & (fc >= f_cut) & (ms >= m_cut)] = "Q2_HighFCGR2B_HighCD20"
    out[valid & (fc < f_cut) & (ms < m_cut)] = "Q3_LowFCGR2B_LowCD20"
    out[valid & (fc >= f_cut) & (ms < m_cut)] = "Q4_HighFCGR2B_LowCD20"
    return out


# ==============================================================================
# MODULE 7A: WALDENSTROM MACROGLOBULINEMIA (WM / LPL) — 4 INDEPENDENT COHORTS
# ==============================================================================
def run_7a_wm_cohorts(
    gpl570_map: pd.DataFrame,
    gpl96_map: pd.DataFrame,
    locked_w: dict[str, float],
) -> dict[str, pd.DataFrame]:
    print("\n================ Exp 7A: Waldenstrom Macroglobulinemia (WM/LPL) — 4 Cohorts ================", flush=True)

    # 1. GSE171739 (GPL570, n=105): CTRL / IgMMGUS / WM x CD19+ B & CD138+ PC (49 intra-patient pairs!)
    m171, p171 = parse_series_matrix(RAW / "GSE171739/GSE171739_series_matrix.txt.gz", load_expr=True)
    assert p171 is not None
    g171 = collapse_probes_to_genes(p171, gpl570_map, preferred_probes=GPL570_PREFERRED_PROBES)
    f171, b171 = compute_cd20_features(g171, compute_ss_ranks=True)
    df171 = m171.join(f171)
    df171["CD20_IntPred_ML"] = apply_locked_ml(df171, locked_w)
    df171["pat_num"] = df171["title"].str.extract(r"_(\d+)$")[0]
    df171["pat_key"] = df171["diagnosis"] + "_" + df171["pat_num"].fillna("")
    df171["group"] = df171["diagnosis"] + "_" + df171["cell_type"]
    df171["RAW_CD19_ref"] = g171.loc["CD19", df171.index].values if "CD19" in g171.index else np.nan
    df171["RAW_SDC1_CD138"] = g171.loc["SDC1", df171.index].values if "SDC1" in g171.index else np.nan
    df171["RAW_PRDM1"] = g171.loc["PRDM1", df171.index].values if "PRDM1" in g171.index else np.nan
    print(f"WM GSE171739: {g171.shape[0]} genes x {g171.shape[1]} samples | groups={df171['group'].value_counts().to_dict()}", flush=True)
    df171.to_csv(PROC / "clean_WM_GSE171739_features.csv")

    # Group summaries
    metrics_wm = [
        "RAW_MS4A1", "RAW_FCGR2B", "LOG_RATIO_FCGR2B_MS4A1",
        "SSRANK_MS4A1", "SSRANK_FCGR2B", "CD20_IRS_SingleSample",
        "CD20_IRS_Bpure", "COMPLEMENT_INHIB", "C2_RECYCLING_SALVAGE",
        "D2_ER_EXPORT_TRAP", "GENE_CD37", "RAW_SDC1_CD138",
    ]
    gsum_rows = []
    for grp in ["CTRL_CD19", "IgMMGUS_CD19", "WM_CD19", "CTRL_CD138", "IgMMGUS_CD138", "WM_CD138"]:
        sub = df171[df171["group"] == grp]
        row = {"cohort": "GSE171739_GPL570", "group": grp, "n": len(sub)}
        for m in metrics_wm:
            if m in sub.columns:
                row[f"{m}_median"] = float(sub[m].median())
                row[f"{m}_mean"] = float(sub[m].mean())
                row[f"{m}_iqr"] = float(sub[m].quantile(0.75) - sub[m].quantile(0.25))
        gsum_rows.append(row)

    # Progression tests within CD19+ and within CD138+
    prog_tests = []
    for ctype in ["CD19", "CD138"]:
        sub_c = df171[df171["cell_type"] == ctype]
        for m in ["RAW_MS4A1", "RAW_FCGR2B", "LOG_RATIO_FCGR2B_MS4A1", "SSRANK_MS4A1", "SSRANK_FCGR2B",
                  "CD20_IRS_SingleSample", "COMPLEMENT_INHIB", "C2_RECYCLING_SALVAGE", "GENE_CD37"]:
            g_ctrl = sub_c.loc[sub_c["diagnosis"] == "CTRL", m].dropna()
            g_mgus = sub_c.loc[sub_c["diagnosis"] == "IgMMGUS", m].dropna()
            g_wm = sub_c.loc[sub_c["diagnosis"] == "WM", m].dropna()
            h_kw, p_kw = stats.kruskal(g_ctrl, g_mgus, g_wm)
            _, p_wm_ctrl = stats.mannwhitneyu(g_wm, g_ctrl)
            _, p_wm_mgus = stats.mannwhitneyu(g_wm, g_mgus)
            prog_tests.append({
                "cohort": "GSE171739_GPL570",
                "compartment": ctype,
                "metric": m,
                "med_CTRL": float(g_ctrl.median()),
                "med_IgMMGUS": float(g_mgus.median()),
                "med_WM": float(g_wm.median()),
                "diff_WM_vs_CTRL": float(g_wm.median() - g_ctrl.median()),
                "kw_H": float(h_kw),
                "kw_P": float(p_kw),
                "mw_P_WM_vs_CTRL": float(p_wm_ctrl),
                "mw_P_WM_vs_IgMMGUS": float(p_wm_mgus),
            })

    # Intra-patient paired CD138+ vs CD19+ differentiation shift!
    paired_tests = []
    for diag in ["WM", "IgMMGUS", "CTRL"]:
        sub_d = df171[df171["diagnosis"] == diag]
        piv_keys = sub_d.groupby("pat_key")["cell_type"].nunique()
        pkeys = sorted(piv_keys[piv_keys == 2].index.tolist())
        sub_b = sub_d[(sub_d["pat_key"].isin(pkeys)) & (sub_d["cell_type"] == "CD19")].set_index("pat_key").loc[pkeys]
        sub_p = sub_d[(sub_d["pat_key"].isin(pkeys)) & (sub_d["cell_type"] == "CD138")].set_index("pat_key").loc[pkeys]
        for m in ["RAW_MS4A1", "RAW_FCGR2B", "LOG_RATIO_FCGR2B_MS4A1", "SSRANK_MS4A1", "SSRANK_FCGR2B",
                  "CD20_IRS_SingleSample", "COMPLEMENT_INHIB", "C2_RECYCLING_SALVAGE", "GENE_CD37", "RAW_SDC1_CD138"]:
            vb = sub_b[m].values.astype(float)
            vp = sub_p[m].values.astype(float)
            diff = vp - vb
            _, p_wilc = stats.wilcoxon(vp, vb)
            paired_tests.append({
                "cohort": "GSE171739_GPL570",
                "diagnosis": diag,
                "n_pairs": len(pkeys),
                "metric": m,
                "mean_CD19": float(np.mean(vb)),
                "mean_CD138": float(np.mean(vp)),
                "median_delta_CD138_minus_CD19": float(np.median(diff)),
                "mean_delta_CD138_minus_CD19": float(np.mean(diff)),
                "pct_pairs_up": float(100.0 * np.mean(diff > 0)),
                "wilcoxon_p": float(p_wilc),
            })

    # 2. GSE6691 (GPL96, n=56): Normal B, WM-BL (paired), CLL-BL, WM-PC (paired), MM-PC, Normal PC
    m66, p66 = parse_series_matrix(RAW / "GSE6691/GSE6691_series_matrix.txt.gz", load_expr=True)
    assert p66 is not None
    g66 = collapse_probes_to_genes(p66, gpl96_map, preferred_probes=GPL570_PREFERRED_PROBES)
    f66, _ = compute_cd20_features(g66, compute_ss_ranks=True)
    df66 = m66.join(f66)
    df66["CD20_IntPred_ML"] = apply_locked_ml(df66, locked_w)

    def map_6691_group(title: str, ch: str) -> str:
        t = f"{title} {ch}".lower()
        if "wm-bl" in t:
            return "WM_Bcell"
        if "wm-pc" in t:
            return "WM_Plasma"
        if "cll" in t:
            return "CLL_Bcell"
        if "myeloma" in t or "mm " in t or "mm patient" in t:
            return "MM_Plasma"
        if "bl from healthy" in t or "normal b" in t:
            return "Normal_Bcell"
        if "pc from healthy" in t or "normal plasma" in t:
            return "Normal_Plasma"
        return "Other"

    df66["group"] = [map_6691_group(str(df66.loc[i, "title"]), str(df66.loc[i, "char_0"])) for i in df66.index]
    df66["wm_pat_id"] = df66["title"].str.extract(r"WM-(?:BL|PC)\s+(\d+)")[0]
    print(f"WM GSE6691 (GPL96): {g66.shape[0]} genes x {g66.shape[1]} samples | groups={df66['group'].value_counts().to_dict()}", flush=True)
    df66.to_csv(PROC / "clean_WM_GSE6691_features.csv")

    for grp in ["Normal_Bcell", "WM_Bcell", "CLL_Bcell", "Normal_Plasma", "WM_Plasma", "MM_Plasma"]:
        sub = df66[df66["group"] == grp]
        if sub.empty:
            continue
        row = {"cohort": "GSE6691_GPL96", "group": grp, "n": len(sub)}
        for m in ["RAW_MS4A1", "RAW_FCGR2B", "LOG_RATIO_FCGR2B_MS4A1", "SSRANK_MS4A1", "SSRANK_FCGR2B",
                  "CD20_IRS_SingleSample", "CD20_IRS_Bpure", "COMPLEMENT_INHIB", "C2_RECYCLING_SALVAGE", "GENE_CD37"]:
            if m in sub.columns:
                row[f"{m}_median"] = float(sub[m].median())
                row[f"{m}_mean"] = float(sub[m].mean())
                row[f"{m}_iqr"] = float(sub[m].quantile(0.75) - sub[m].quantile(0.25))
        gsum_rows.append(row)

    # GSE6691 paired 10 WM-PC vs WM-BL!
    wm_b66 = df66[df66["group"] == "WM_Bcell"].dropna(subset=["wm_pat_id"]).set_index("wm_pat_id")
    wm_p66 = df66[df66["group"] == "WM_Plasma"].dropna(subset=["wm_pat_id"]).set_index("wm_pat_id")
    common66 = sorted(set(wm_b66.index) & set(wm_p66.index))
    for m in ["RAW_MS4A1", "RAW_FCGR2B", "LOG_RATIO_FCGR2B_MS4A1", "SSRANK_MS4A1", "SSRANK_FCGR2B",
              "CD20_IRS_SingleSample", "COMPLEMENT_INHIB", "C2_RECYCLING_SALVAGE", "GENE_CD37"]:
        vb = wm_b66.loc[common66, m].values.astype(float)
        vp = wm_p66.loc[common66, m].values.astype(float)
        diff = vp - vb
        _, p_wilc = stats.wilcoxon(vp, vb)
        paired_tests.append({
            "cohort": "GSE6691_GPL96",
            "diagnosis": "WM",
            "n_pairs": len(common66),
            "metric": m,
            "mean_CD19": float(np.mean(vb)),
            "mean_CD138": float(np.mean(vp)),
            "median_delta_CD138_minus_CD19": float(np.median(diff)),
            "mean_delta_CD138_minus_CD19": float(np.mean(diff)),
            "pct_pairs_up": float(100.0 * np.mean(diff > 0)),
            "wilcoxon_p": float(p_wilc),
        })

    # 3. GSE9656 (GPL570, n=37): WM PC vs MM PC vs MGUS/SMM PC
    m96, p96 = parse_series_matrix(RAW / "GSE9656/GSE9656-GPL570_series_matrix.txt.gz", load_expr=True)
    assert p96 is not None
    g96 = collapse_probes_to_genes(p96, gpl570_map, preferred_probes=GPL570_PREFERRED_PROBES)
    f96, _ = compute_cd20_features(g96, compute_ss_ranks=True)
    df96 = m96.join(f96)
    df96["CD20_IntPred_ML"] = apply_locked_ml(df96, locked_w)
    df96["group"] = np.where(
        df96["title"].str.contains("WM plasma", case=False), "WM_Plasma",
        np.where(df96["title"].str.contains("MM plasma", case=False), "MM_Plasma",
                 np.where(df96["title"].str.contains("SMM plasma", case=False), "SMM_Plasma", "MGUS_Plasma")),
    )
    print(f"WM GSE9656 (GPL570): {g96.shape[0]} genes x {g96.shape[1]} samples | groups={df96['group'].value_counts().to_dict()}", flush=True)
    df96.to_csv(PROC / "clean_WM_GSE9656_features.csv")
    for grp in ["WM_Plasma", "MM_Plasma", "MGUS_Plasma", "SMM_Plasma"]:
        sub = df96[df96["group"] == grp]
        if sub.empty:
            continue
        row = {"cohort": "GSE9656_GPL570", "group": grp, "n": len(sub)}
        for m in ["RAW_MS4A1", "RAW_FCGR2B", "LOG_RATIO_FCGR2B_MS4A1", "SSRANK_MS4A1", "SSRANK_FCGR2B", "CD20_IRS_SingleSample"]:
            row[f"{m}_median"] = float(sub[m].median())
            row[f"{m}_mean"] = float(sub[m].mean())
            row[f"{m}_iqr"] = float(sub[m].quantile(0.75) - sub[m].quantile(0.25))
        gsum_rows.append(row)

    # 4. GSE232994 (RNA-seq, n=28): WM/MGUS/CTRL sorted plasma cells + C1/C2/C3 molecular clusters
    m232, _ = parse_series_matrix(RAW / "GSE232994/GSE232994_series_matrix.txt.gz", load_expr=False)
    c232 = pd.read_csv(RAW / "GSE232994/GSE232994_Processed-Counts.txt.gz", sep="\t")
    c232["symbol"] = c232["Gene_Index"].astype(str).str.split("@").str[2].str.upper().str.strip()
    samp_cols = [c for c in c232.columns if c not in ("Gene_Index", "symbol")]
    c232_mat = c232.groupby("symbol")[samp_cols].sum()
    logcpm232 = np.log2(c232_mat.div(c232_mat.sum(axis=0).replace(0, 1.0), axis=1) * 1e6 + 1.0)
    f232, _ = compute_cd20_features(logcpm232, compute_ss_ranks=True)
    m232["bm_id"] = m232["title"].str.replace("RNA-Seq ", "", regex=False).str.strip()
    df232 = m232.reset_index().merge(f232, left_on="bm_id", right_index=True, how="inner").set_index("gsm")
    df232["CD20_IntPred_ML"] = apply_locked_ml(df232, locked_w)
    print(f"WM GSE232994 (RNA-seq): {logcpm232.shape[0]} genes x {len(df232)} matched samples | genotype={df232['genotype'].value_counts().to_dict()} | cluster={df232['treatment'].value_counts().to_dict()}", flush=True)
    df232.to_csv(PROC / "clean_WM_GSE232994_rnaseq_features.csv")
    for grp in ["control", "MGUS", "WM"]:
        sub = df232[df232["genotype"] == grp]
        row = {"cohort": "GSE232994_RNAseq", "group": f"{grp}_Plasma", "n": len(sub)}
        for m in ["RAW_MS4A1", "RAW_FCGR2B", "LOG_RATIO_FCGR2B_MS4A1", "SSRANK_MS4A1", "SSRANK_FCGR2B", "CD20_IRS_SingleSample"]:
            row[f"{m}_median"] = float(sub[m].median())
            row[f"{m}_mean"] = float(sub[m].mean())
            row[f"{m}_iqr"] = float(sub[m].quantile(0.75) - sub[m].quantile(0.25))
        gsum_rows.append(row)

    # Also test C1 vs C2 vs C3 WM RNA-seq clusters!
    for cl in ["C1", "C2", "C3"]:
        sub = df232[df232["treatment"] == cl]
        row = {"cohort": "GSE232994_RNAseq_Cluster", "group": cl, "n": len(sub)}
        for m in ["RAW_MS4A1", "RAW_FCGR2B", "LOG_RATIO_FCGR2B_MS4A1", "SSRANK_MS4A1", "SSRANK_FCGR2B", "CD20_IRS_SingleSample"]:
            row[f"{m}_median"] = float(sub[m].median())
            row[f"{m}_mean"] = float(sub[m].mean())
        gsum_rows.append(row)

    gsum_df = pd.DataFrame(gsum_rows)
    prog_df = pd.DataFrame(prog_tests)
    paired_df = pd.DataFrame(paired_tests)
    gsum_df.to_csv(TABLES / "exp7a_wm_4cohort_summary.csv", index=False)
    prog_df.to_csv(TABLES / "exp7a_wm_progression_tests.csv", index=False)
    paired_df.to_csv(TABLES / "exp7a_wm_paired_cd138_vs_cd19.csv", index=False)

    print("\n--- WM 4-Cohort Summary (Key Metrics) ---", flush=True)
    print(gsum_df[["cohort", "group", "n", "RAW_MS4A1_median", "RAW_FCGR2B_median", "LOG_RATIO_FCGR2B_MS4A1_median", "CD20_IRS_SingleSample_median"]].to_string(index=False), flush=True)
    print("\n--- WM Intra-Patient Paired CD138+ Plasma vs CD19+ B-Cell Differentiation Shift ---", flush=True)
    print(paired_df[paired_df["diagnosis"] == "WM"][["cohort", "n_pairs", "metric", "mean_CD19", "mean_CD138", "median_delta_CD138_minus_CD19", "pct_pairs_up", "wilcoxon_p"]].to_string(index=False), flush=True)
    print("\n--- WM Progression Tests (CTRL -> IgM MGUS -> WM) ---", flush=True)
    print(prog_df[prog_df["metric"].isin(["RAW_MS4A1", "RAW_FCGR2B", "LOG_RATIO_FCGR2B_MS4A1", "CD20_IRS_SingleSample", "COMPLEMENT_INHIB"])].to_string(index=False), flush=True)
    return {"GSE171739": df171, "GSE6691": df66, "GSE9656": df96, "GSE232994": df232}


# ==============================================================================
# MODULE 7B: BURKITT LYMPHOMA (BL) — 3 MULTI-PLATFORM COHORTS + OS + FFPE REP
# ==============================================================================
def run_7b_burkitt_cohorts(
    gpl96_map: pd.DataFrame,
    gpl10558_map: pd.DataFrame,
    locked_w: dict[str, float],
) -> dict[str, pd.DataFrame]:
    print("\n================ Exp 7B: Burkitt Lymphoma (BL) — 3 Independent Cohorts ================", flush=True)
    bl_prof_rows = []
    bl_surv_rows = []

    # 1. GSE4475 (GPL96, n=221): mBL (n=44) vs intermediate (n=48) vs non-mBL DLBCL (n=129)
    m44, p44 = parse_series_matrix(RAW / "GSE4475/GSE4475_series_matrix.txt.gz", load_expr=True)
    assert p44 is not None
    g44 = collapse_probes_to_genes(p44, gpl96_map, preferred_probes=GPL570_PREFERRED_PROBES)
    f44, b44 = compute_cd20_features(g44, compute_ss_ranks=True)
    c44 = pd.read_csv(RAW / "GSE4475/GSE4475_Clinical.csv").set_index("GEO.ID")
    df44 = c44.join(f44, how="inner")
    df44["CD20_IntPred_ML"] = apply_locked_ml(df44, locked_w)
    df44["os_time"] = pd.to_numeric(df44["FollowupTime..months."], errors="coerce") / 12.0
    df44["os_event"] = np.where(df44["Survival.Status"] == "dead", 1.0,
                                np.where(df44["Survival.Status"] == "alive", 0.0, np.nan))
    df44["age_num"] = pd.to_numeric(df44["Age"], errors="coerce")
    df44["entity"] = np.where(
        df44["Molecular.Diagnosis"] == "mBL", "BL (mBL)",
        np.where(df44["Molecular.Diagnosis"] == "intermediate", "Intermediate (HGBL)",
                 np.where(df44["GCB.ABC.signature"] == "ABC", "DLBCL-ABC",
                          np.where(df44["GCB.ABC.signature"] == "GCB", "DLBCL-GCB", "DLBCL-Uncl"))),
    )
    df44["quadrant"] = assign_quadrants(df44)
    print(f"BL GSE4475 (GPL96): {g44.shape[0]} genes x {len(df44)} samples | TME betas={b44} | entities={df44['entity'].value_counts().to_dict()}", flush=True)
    df44.to_csv(PROC / "clean_BL_GSE4475_features.csv")

    # IHC CD20 protein vs RAW_MS4A1 validation!
    cd20_pos = df44.loc[df44["CD20.expr."] == "present", "RAW_MS4A1"].dropna()
    cd20_neg = df44.loc[df44["CD20.expr."] == "absent", "RAW_MS4A1"].dropna()
    _, p_ihc = stats.mannwhitneyu(cd20_pos, cd20_neg)
    print(f"  [IHC CD20 Check GSE4475] Present (n={len(cd20_pos)}) med={cd20_pos.median():.2f} vs Absent (n={len(cd20_neg)}) med={cd20_neg.median():.2f}, MW P={p_ihc:.4e}", flush=True)

    # Positive control Age check on OS
    age_chk44 = fit_cox_single(df44, "os_time", "os_event", "age_num", covariates=[])
    print(f"  [OS Positive Control GSE4475] Age HR={age_chk44['hr']:.2f} (P={age_chk44['p']:.2e}, n={age_chk44['n']}, events={age_chk44['events']})", flush=True)

    # Profiling across mBL vs Intermediate vs DLBCL-GCB vs DLBCL-ABC
    for ent in ["BL (mBL)", "Intermediate (HGBL)", "DLBCL-GCB", "DLBCL-ABC"]:
        sub = df44[df44["entity"] == ent]
        bl_prof_rows.append({
            "cohort": "GSE4475_GPL96",
            "entity": ent,
            "n": len(sub),
            "med_RAW_MS4A1": float(sub["RAW_MS4A1"].median()),
            "med_RAW_FCGR2B_Bpure": float(sub["RAW_FCGR2B_Bpure"].median()),
            "med_STOICH_log2": float(sub["LOG_RATIO_FCGR2B_Bpure_MS4A1"].median()),
            "med_CD20_IRS_Bpure": float(sub["CD20_IRS_Bpure"].median()),
            "med_CD20_IRS_SingleSample": float(sub["CD20_IRS_SingleSample"].median()),
            "pct_Q1": float(100.0 * (sub["quadrant"] == "Q1_LowFCGR2B_HighCD20").mean()),
            "pct_Q2": float(100.0 * (sub["quadrant"] == "Q2_HighFCGR2B_HighCD20").mean()),
            "pct_Q3": float(100.0 * (sub["quadrant"] == "Q3_LowFCGR2B_LowCD20").mean()),
            "pct_Q4": float(100.0 * (sub["quadrant"] == "Q4_HighFCGR2B_LowCD20").mean()),
        })
    g_mbl = df44.loc[df44["entity"] == "BL (mBL)", "FCGR2B_Bpure"].dropna()
    g_abc = df44.loc[df44["entity"] == "DLBCL-ABC", "FCGR2B_Bpure"].dropna()
    g_gcb = df44.loc[df44["entity"] == "DLBCL-GCB", "FCGR2B_Bpure"].dropna()
    print(f"  [GSE4475 BL vs DLBCL FCGR2B_Bpure] mBL vs ABC MW P={stats.mannwhitneyu(g_mbl, g_abc)[1]:.3e} | mBL vs GCB MW P={stats.mannwhitneyu(g_mbl, g_gcb)[1]:.3e}", flush=True)

    # GSE4475 OS analyses: (a) mBL OS (underpowered n=31, 7 events), (b) mBL+Intermediate MYC-spectrum OS,
    # (c) non-mBL DLBCL confirmed Non-Rituximab OS (4th independent DLBCL negative control!), (d) All non-mBL OS
    sub_mbl_os = df44[df44["Molecular.Diagnosis"] == "mBL"].copy()
    sub_mbl_int_os = df44[df44["Molecular.Diagnosis"].isin(["mBL", "intermediate"])].copy()
    sub_nonmbl_nonr = df44[(df44["Molecular.Diagnosis"] == "non-mBL") & (df44["RITUXIMAB"] == "no")].copy()
    sub_all_nonmbl = df44[df44["Molecular.Diagnosis"] == "non-mBL"].copy()
    for cid, sub_os, stype, arm in [
        ("BL_GSE4475_mBL_OS", sub_mbl_os, "BL", "Chemo_MostlyNonR"),
        ("BL_HGBL_GSE4475_mBL_plus_Int_OS", sub_mbl_int_os, "BL/HGBL", "Chemo_MostlyNonR"),
        ("DLBCL_GSE4475_NonR_Control_OS", sub_nonmbl_nonr, "DLBCL", "Control_TypeII_or_NonR"),
        ("DLBCL_GSE4475_AllNonMBL_OS", sub_all_nonmbl, "DLBCL", "Mixed_MostlyNonR"),
    ]:
        covs = ["age_num"] if sub_os["age_num"].notna().sum() >= 25 else []
        for sc in SCORES_EVAL:
            r_uni = fit_cox_single(sub_os, "os_time", "os_event", sc, covariates=[])
            r_adj = fit_cox_single(sub_os, "os_time", "os_event", sc, covariates=covs)
            if np.isnan(r_adj.get("hr", np.nan)) and not np.isnan(r_uni.get("hr", np.nan)):
                r_adj = dict(r_uni)
            r_adj.update({
                "cohort": cid, "subtype": stype, "arm_class": arm, "endpoint": "OS", "score": sc,
                "uni_hr": r_uni.get("hr", np.nan), "uni_p": r_uni.get("p", np.nan),
            })
            bl_surv_rows.append(r_adj)

    # 2. GSE69051 (Illumina FFPE GPL14951, n=250 total -> 159 unique primary + technical replicates!)
    m69, p69 = parse_series_matrix(RAW / "GSE69051/GSE69051_series_matrix.txt.gz", load_expr=True)
    assert p69 is not None
    g69 = collapse_probes_to_genes(p69, gpl10558_map, preferred_probes=ILLUMINA_PREFERRED_PROBES)
    f69_all, b69 = compute_cd20_features(g69, compute_ss_ranks=True)
    df69_all = m69.join(f69_all)
    df69_all["CD20_IntPred_ML"] = apply_locked_ml(df69_all, locked_w)

    # Technical FFPE replicate concordance check (using base sample ID before _v4 / _rep / _old / _new)
    df69_all["base_id"] = df69_all["title"].str.replace(r"(_v\d+.*|_rep.*)$", "", regex=True)
    rep_pairs = []
    for bid, grp in df69_all.groupby("base_id"):
        if len(grp) >= 2:
            vals = grp.iloc[:2]
            rep_pairs.append({
                "base_id": bid,
                "fc1": vals["FCGR2B_Bpure"].iloc[0], "fc2": vals["FCGR2B_Bpure"].iloc[1],
                "st1": vals["STOICH_Bpure"].iloc[0], "st2": vals["STOICH_Bpure"].iloc[1],
                "irs1": vals["CD20_IRS_Bpure"].iloc[0], "irs2": vals["CD20_IRS_Bpure"].iloc[1],
                "ss1": vals["CD20_IRS_SingleSample"].iloc[0], "ss2": vals["CD20_IRS_SingleSample"].iloc[1],
                "ms1": vals["GENE_MS4A1"].iloc[0], "ms2": vals["GENE_MS4A1"].iloc[1],
            })
    rep_df = pd.DataFrame(rep_pairs).dropna()
    rep_summary = []
    for label, c1, c2 in [
        ("GENE_MS4A1", "ms1", "ms2"),
        ("FCGR2B_Bpure", "fc1", "fc2"),
        ("STOICH_Bpure", "st1", "st2"),
        ("CD20_IRS_Bpure", "irs1", "irs2"),
        ("CD20_IRS_SingleSample", "ss1", "ss2"),
    ]:
        if len(rep_df) >= 5:
            rp, pp = stats.pearsonr(rep_df[c1], rep_df[c2])
            rs, ps = stats.spearmanr(rep_df[c1], rep_df[c2])
            rep_summary.append({"cohort": "GSE69051_FFPE_Replicates", "metric": label, "n_pairs": len(rep_df), "pearson_r": float(rp), "pearson_p": float(pp), "spearman_rho": float(rs)})
    rep_sum_df = pd.DataFrame(rep_summary)
    rep_sum_df.to_csv(TABLES / "exp7b_gse69051_ffpe_replicate_concordance.csv", index=False)
    print(f"  [FFPE Technical Replicate Concordance GSE69051 (n={len(rep_df)} pairs)]:", flush=True)
    print(rep_sum_df.to_string(index=False), flush=True)

    # Deduplicate to unique primary patients (recompute features strictly on unique primary set!)
    is_rep = m69["desc_0"].fillna("").str.contains("replicate|relapse", case=False)
    uniq_gsms = m69.index[~is_rep]
    f69, b69u = compute_cd20_features(g69[uniq_gsms], compute_ss_ranks=True)
    df69 = m69.loc[uniq_gsms].join(f69)
    df69["CD20_IntPred_ML"] = apply_locked_ml(df69, locked_w)
    df69["os_time"] = pd.to_numeric(df69["follow.up.years"], errors="coerce")
    df69["os_event"] = pd.to_numeric(df69["follow.up.status"], errors="coerce")
    df69["age_num"] = pd.to_numeric(df69["age"], errors="coerce")
    df69["entity"] = np.where(
        df69["bdc.class"] == "BL", "BL (FFPE mBL)",
        np.where(df69["myc.rearrangement"] == "yes", "DLBCL (MYC-rearr)", "DLBCL (MYC-neg)"),
    )
    df69["quadrant"] = assign_quadrants(df69)
    print(f"BL GSE69051 (FFPE unique): {g69.shape[0]} genes x {len(df69)} patients | TME betas={b69u} | entities={df69['entity'].value_counts().to_dict()}", flush=True)
    df69.to_csv(PROC / "clean_BL_GSE69051_unique_features.csv")

    for ent in ["BL (FFPE mBL)", "DLBCL (MYC-rearr)", "DLBCL (MYC-neg)"]:
        sub = df69[df69["entity"] == ent]
        bl_prof_rows.append({
            "cohort": "GSE69051_IlluminaFFPE",
            "entity": ent,
            "n": len(sub),
            "med_RAW_MS4A1": float(sub["RAW_MS4A1"].median()),
            "med_RAW_FCGR2B_Bpure": float(sub["RAW_FCGR2B_Bpure"].median()),
            "med_STOICH_log2": float(sub["LOG_RATIO_FCGR2B_Bpure_MS4A1"].median()),
            "med_CD20_IRS_Bpure": float(sub["CD20_IRS_Bpure"].median()),
            "med_CD20_IRS_SingleSample": float(sub["CD20_IRS_SingleSample"].median()),
            "pct_Q1": float(100.0 * (sub["quadrant"] == "Q1_LowFCGR2B_HighCD20").mean()),
            "pct_Q2": float(100.0 * (sub["quadrant"] == "Q2_HighFCGR2B_HighCD20").mean()),
            "pct_Q3": float(100.0 * (sub["quadrant"] == "Q3_LowFCGR2B_LowCD20").mean()),
            "pct_Q4": float(100.0 * (sub["quadrant"] == "Q4_HighFCGR2B_LowCD20").mean()),
        })
    g69_bl = df69.loc[df69["bdc.class"] == "BL", "FCGR2B_Bpure"].dropna()
    g69_dl = df69.loc[df69["bdc.class"] == "DLBCL", "FCGR2B_Bpure"].dropna()
    print(f"  [GSE69051 FFPE BL vs DLBCL FCGR2B_Bpure] BL med={g69_bl.median():.2f} vs DLBCL med={g69_dl.median():.2f}, MW P={stats.mannwhitneyu(g69_bl, g69_dl)[1]:.3e}", flush=True)

    # GSE69051 BL OS (n=32, 10 deaths — use univariable on full 32 since 4 deaths lack age!)
    sub_bl69 = df69[df69["bdc.class"] == "BL"].copy()
    sub_bl69["age_fill"] = sub_bl69["age_num"].fillna(sub_bl69["age_num"].median())
    age_chk69 = fit_cox_single(sub_bl69, "os_time", "os_event", "age_fill", covariates=[])
    print(f"  [OS Positive Control GSE69051 BL] Age HR={age_chk69['hr']:.2f} (P={age_chk69['p']:.2e}, n={age_chk69['n']}, events={age_chk69['events']})", flush=True)
    for sc in SCORES_EVAL:
        r_uni = fit_cox_single(sub_bl69, "os_time", "os_event", sc, covariates=[])
        r_adj = fit_cox_single(sub_bl69, "os_time", "os_event", sc, covariates=["age_fill"])
        r_adj.update({
            "cohort": "BL_GSE69051_FFPE_OS", "subtype": "BL", "arm_class": "Intensive_CODOXM_R", "endpoint": "OS", "score": sc,
            "uni_hr": r_uni.get("hr", np.nan), "uni_p": r_uni.get("p", np.nan),
        })
        bl_surv_rows.append(r_adj)

    # 3. Local GSE132929 + cBioPortal MDACC BL OS (n=36, 18 deaths)
    p132 = PROC / "clean_GSE132929_features.csv"
    cb_p = RAW / "GSE132929/cbioportal_mbn_mdacc_patient_clinical.csv"
    if p132.exists() and cb_p.exists():
        df132 = pd.read_csv(p132, index_col=0)
        cb_pat = pd.read_csv(cb_p, index_col=0)
        df132["pat_id"] = df132["title"].astype(str).str.extract(r"([A-Z]+_\d+)")[0]
        df132 = df132.merge(cb_pat[["OS_MONTHS", "OS_STATUS"]], left_on="pat_id", right_index=True, how="left")
        df132["os_time"] = pd.to_numeric(df132["OS_MONTHS"], errors="coerce") / 12.0
        df132["os_event"] = df132["OS_STATUS"].astype(str).str.startswith("1").astype(float)
        df132.loc[df132["OS_STATUS"].isna(), "os_event"] = np.nan
        df132["CD20_IntPred_ML"] = apply_locked_ml(df132, locked_w)
        sub_bl132 = df132[df132["entity"] == "BL"].dropna(subset=["os_time", "os_event"]).copy()
        sub_bl132 = sub_bl132[sub_bl132["os_time"] > 0]
        print(f"BL MDACC GSE132929 OS: n={len(sub_bl132)}, events={int(sub_bl132['os_event'].sum())}", flush=True)
        for sc in SCORES_EVAL:
            if sc in sub_bl132.columns:
                r = fit_cox_single(sub_bl132, "os_time", "os_event", sc, covariates=[])
                r.update({
                    "cohort": "BL_MDACC_GSE132929_OS", "subtype": "BL", "arm_class": "Unannotated_BL", "endpoint": "OS", "score": sc,
                    "uni_hr": r.get("hr", np.nan), "uni_p": r.get("p", np.nan),
                })
                bl_surv_rows.append(r)

    bl_prof_df = pd.DataFrame(bl_prof_rows)
    bl_surv_df = pd.DataFrame(bl_surv_rows)
    bl_prof_df.to_csv(TABLES / "exp7b_burkitt_multicohort_profile.csv", index=False)
    bl_surv_df.to_csv(TABLES / "exp7b_burkitt_and_gse4475_survival.csv", index=False)
    print("\n--- Burkitt Multi-Platform Profile ---", flush=True)
    print(bl_prof_df.to_string(index=False), flush=True)
    print("\n--- Burkitt (3 Cohorts) & GSE4475 Non-R DLBCL Control OS Summary ---", flush=True)
    key_sc = ["FCGR2B_Bpure", "STOICH_Bpure", "CD20_IRS_Bpure", "CD20_IRS_SingleSample", "CD20_IntPred_ML", "D2_ER_EXPORT_TRAP", "COMPLEMENT_INHIB", "GENE_MS4A1"]
    print(bl_surv_df[bl_surv_df["score"].isin(key_sc)][["cohort", "score", "n", "events", "hr", "p", "uni_hr", "uni_p"]].to_string(index=False), flush=True)
    return {"GSE4475": df44, "GSE69051": df69}


# ==============================================================================
# MODULE 7C: FOLLICULAR LYMPHOMA (PRIMA PHASE III RCT GSE93261, n=149, GPL570)
# ==============================================================================
def run_7c_fl_prima(gpl570_map: pd.DataFrame, locked_w: dict[str, float]) -> pd.DataFrame:
    print("\n================ Exp 7C: FL PRIMA Phase III RCT Expansion (GSE93261, n=149, GPL570) ================", flush=True)
    m93, p93 = parse_series_matrix(RAW / "GSE93261/GSE93261_series_matrix.txt.gz", load_expr=True)
    assert p93 is not None
    g93 = collapse_probes_to_genes(p93, gpl570_map, preferred_probes=GPL570_PREFERRED_PROBES)
    f93, b93 = compute_cd20_features(g93, compute_ss_ranks=True)
    df93 = m93.join(f93)
    df93["CD20_IntPred_ML"] = apply_locked_ml(df93, locked_w)
    df93["flipi_num"] = pd.to_numeric(df93["flipi_score"], errors="coerce")
    df93["flipi_high"] = (df93["flipi_num"] >= 3).astype(int)
    df93["quadrant"] = assign_quadrants(df93)
    print(f"FL PRIMA GSE93261: {g93.shape[0]} genes x {len(df93)} samples | TME betas={b93} | FLIPI High (3-5) n={int(df93['flipi_high'].sum())} vs Low/Int (0-2) n={int((df93['flipi_high']==0).sum())}", flush=True)
    df93.to_csv(PROC / "clean_FL_PRIMA_GSE93261_features.csv")

    rows = []
    for feat in ["COMPLEMENT_INHIB", "TME_FDC_STROMA", "GENE_CD37", "GENE_MS4A1", "FCGR2B_Bpure",
                 "STOICH_Bpure", "CD20_IRS_Bpure", "CD20_IRS_SingleSample", "CD20_IntPred_ML",
                 "C2_RECYCLING_SALVAGE", "D2_ER_EXPORT_TRAP", "TME_MYELOID", "TME_T_CELL", "TME_NK_ADCC"]:
        sub = df93[["flipi_num", "flipi_high", feat]].dropna()
        rho, p_sp = stats.spearmanr(sub["flipi_num"], sub[feat])
        hi = sub.loc[sub["flipi_high"] == 1, feat]
        lo = sub.loc[sub["flipi_high"] == 0, feat]
        _, p_mw = stats.mannwhitneyu(hi, lo)
        rows.append({
            "cohort": "FL_PRIMA_GSE93261",
            "feature": feat,
            "n_low_int": len(lo), "mean_low_int": float(lo.mean()),
            "n_high": len(hi), "mean_high": float(hi.mean()),
            "diff_high_minus_low": float(hi.mean() - lo.mean()),
            "mw_p": float(p_mw),
            "spearman_rho_flipi": float(rho),
            "spearman_p": float(p_sp),
        })
    fl_prima_df = pd.DataFrame(rows)
    fl_prima_df.to_csv(TABLES / "exp7c_fl_prima_flipi_associations.csv", index=False)
    print(fl_prima_df[["feature", "mean_low_int", "mean_high", "diff_high_minus_low", "mw_p", "spearman_rho_flipi", "spearman_p"]].to_string(index=False), flush=True)
    return df93


# ==============================================================================
# MODULE 7D: MCL DEDUP AUDIT + TP53/MDM2 PERTURBATION (GSE271503 RNA-SEQ)
# ==============================================================================
def run_7d_mcl_expansion(locked_w: dict[str, float]) -> pd.DataFrame:
    print("\n================ Exp 7D: MCL Audit (GSE21452 Dedup) & TP53/MDM2 Perturbation (GSE271503) ================", flush=True)
    # 1. Formal deduplication audit of GSE21452 vs GSE93291
    m214, _ = parse_series_matrix(RAW / "GSE21452/GSE21452_series_matrix.txt.gz", load_expr=False)
    m932, _ = parse_series_matrix(RAW / "GSE93291/GSE93291_series_matrix.txt.gz", load_expr=False)
    id214 = set(m214["title"].str.extract(r"mAdbID:\s*(\d+)")[0].dropna())
    id932 = set(m932["title"].str.extract(r"mAdbID:\s*(\d+)")[0].dropna())
    print(f"  [Dedup Audit] GSE21452 n={len(m214)} shares {len(id214 & id932)}/{len(id214)} mAdbIDs with GSE93291 (n={len(m932)}) -> EXCLUDED to prevent duplication!", flush=True)

    # 2. GSE271503 MCL cell-line TP53 & MDM2-inhibitor (AMG-232) RNA-seq perturbation
    m2715, _ = parse_series_matrix(RAW / "GSE271503/GSE271503_series_matrix.txt.gz", load_expr=False)
    c2715 = pd.read_csv(RAW / "GSE271503/GSE271503_HTseq_counts.csv.gz", index_col=0).apply(pd.to_numeric, errors="coerce").fillna(0.0)
    logcpm2715 = np.log2(c2715.div(c2715.sum(axis=0).replace(0, 1.0), axis=1) * 1e6 + 1.0)
    f2715, _ = compute_cd20_features(logcpm2715, compute_ss_ranks=True)
    df2715 = m2715.reset_index().merge(f2715, left_on="title", right_index=True, how="inner").set_index("gsm")
    df2715["CD20_IntPred_ML"] = apply_locked_ml(df2715, locked_w)
    df2715["RAW_TP53"] = logcpm2715.loc["TP53", df2715["title"]].values if "TP53" in logcpm2715.index else np.nan
    df2715["RAW_CDKN1A"] = logcpm2715.loc["CDKN1A", df2715["title"]].values if "CDKN1A" in logcpm2715.index else np.nan
    df2715.to_csv(PROC / "clean_MCL_GSE271503_tp53_perturbation.csv")

    # Summarize Z138 TP53 WT vs KO vs R248Q vs R27C & AMG-232 effect + MINO/MAVER TP53 shRNA/OE effect
    z138 = df2715[df2715["cell_line"] == "Z138"].copy()
    z138["tp53_state"] = np.where(z138["genotype"].str.contains("WT"), "TP53_WT",
                                  np.where(z138["genotype"].str.contains("KO"), "TP53_KO", "TP53_Mut"))
    z138["drug"] = np.where(z138["treatment"].str.contains("AMG"), "AMG232_MDM2i", "Vehicle")
    summary_z = z138.groupby(["tp53_state", "drug"])[["RAW_MS4A1", "RAW_FCGR2B", "LOG_RATIO_FCGR2B_MS4A1", "CD20_IRS_SingleSample", "RAW_CDKN1A"]].mean().reset_index()
    summary_z.to_csv(TABLES / "exp7d_mcl_gse271503_tp53_perturbation.csv", index=False)
    print("  [MCL GSE271503 Z138 TP53/MDM2i RNA-seq Summary]:", flush=True)
    print(summary_z.to_string(index=False), flush=True)
    return df2715


# ==============================================================================
# MODULE 7E: MARGINAL ZONE LYMPHOMA (MZL) — OCULAR EMZL RNA-SEQ + 5-COHORT ATLAS
# ==============================================================================
def run_7e_mzl_expansion(locked_w: dict[str, float]) -> pd.DataFrame:
    print("\n================ Exp 7E: Marginal Zone Lymphoma (MZL/MALT) Expansion (GSE216340 RNA-seq) ================", flush=True)
    m216, _ = parse_series_matrix(RAW / "GSE216340/GSE216340_series_matrix.txt.gz", load_expr=False)
    x216 = pd.read_excel(RAW / "GSE216340/GSE216340_genes.rawcount.anno.xlsx")
    samp_cols = [c for c in x216.columns if c in set(m216["title"])]
    x216["Symbol"] = x216["Symbol"].astype(str).str.upper().str.strip()
    x216 = x216[x216["Symbol"].notna() & (~x216["Symbol"].isin(["", "NAN", "---"]))].copy()
    mat216 = x216.groupby("Symbol")[samp_cols].sum()
    logcpm216 = np.log2(mat216.div(mat216.sum(axis=0).replace(0, 1.0), axis=1) * 1e6 + 1.0)
    f216, b216 = compute_cd20_features(logcpm216, compute_ss_ranks=True)
    df216 = m216.reset_index().merge(f216, left_on="title", right_index=True, how="inner").set_index("gsm")
    df216["CD20_IntPred_ML"] = apply_locked_ml(df216, locked_w)
    df216["entity"] = df216["desc_0"].astype(str)
    print(f"MZL GSE216340 (Ocular Adnexal RNA-seq): {logcpm216.shape[0]} genes x {len(df216)} samples | TME betas={b216} | entities={df216['entity'].value_counts().to_dict()}", flush=True)
    df216.to_csv(PROC / "clean_MZL_GSE216340_rnaseq_features.csv")

    rows = []
    for ent in ["EMZL", "DLBCL", "RLH", "IOI"]:
        sub = df216[df216["entity"] == ent]
        if sub.empty:
            continue
        rows.append({
            "cohort": "GSE216340_Ocular_RNAseq",
            "entity": ent,
            "n": len(sub),
            "med_RAW_MS4A1": float(sub["RAW_MS4A1"].median()),
            "med_RAW_FCGR2B": float(sub["RAW_FCGR2B"].median()),
            "med_RAW_FCGR2B_Bpure": float(sub["RAW_FCGR2B_Bpure"].median()),
            "med_STOICH_log2": float(sub["LOG_RATIO_FCGR2B_Bpure_MS4A1"].median()),
            "med_CD20_IRS_Bpure": float(sub["CD20_IRS_Bpure"].median()),
            "med_CD20_IRS_SingleSample": float(sub["CD20_IRS_SingleSample"].median()),
            "med_TME_B_LINEAGE": float(sub["TME_B_LINEAGE"].median()),
            "med_TME_MYELOID": float(sub["TME_MYELOID"].median()),
        })
    emzl = df216[df216["entity"] == "EMZL"]
    rlh = df216[df216["entity"] == "RLH"]
    test_rows = []
    for m in ["RAW_MS4A1", "RAW_FCGR2B", "RAW_FCGR2B_Bpure", "LOG_RATIO_FCGR2B_Bpure_MS4A1", "CD20_IRS_Bpure", "CD20_IRS_SingleSample", "COMPLEMENT_INHIB", "TME_MYELOID"]:
        _, p_mw = stats.mannwhitneyu(emzl[m].dropna(), rlh[m].dropna())
        test_rows.append({"metric": m, "med_EMZL": float(emzl[m].median()), "med_RLH": float(rlh[m].median()), "diff": float(emzl[m].median() - rlh[m].median()), "mw_p": float(p_mw)})
    res216 = pd.DataFrame(rows)
    tst216 = pd.DataFrame(test_rows)
    res216.to_csv(TABLES / "exp7e_mzl_gse216340_ocular_summary.csv", index=False)
    tst216.to_csv(TABLES / "exp7e_mzl_emzl_vs_rlh_tests.csv", index=False)
    print(res216.to_string(index=False), flush=True)
    print("\n--- Ocular EMZL (n=17) vs Benign Reactive Lymphoid Hyperplasia (RLH, n=6) ---", flush=True)
    print(tst216.to_string(index=False), flush=True)
    return df216


# ==============================================================================
# MODULE 7F: CLL REPLICATION (GSE22762-GPL96 n=44 + META n=151 + GSE50006 n=220)
# ==============================================================================
def run_7f_cll_expansion(
    gpl570_map: pd.DataFrame,
    gpl96_map: pd.DataFrame,
    locked_w: dict[str, float],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    print("\n================ Exp 7F: CLL Independent Replication (GSE22762-GPL96 & GSE50006 Normal B) ================", flush=True)

    # 1. GSE22762-GPL96 (n=44, 0 overlap with GPL570 n=107)
    m96, p96 = parse_series_matrix(RAW / "GSE22762/GSE22762-GPL96_series_matrix.txt.gz", load_expr=True)
    assert p96 is not None
    g96 = collapse_probes_to_genes(p96, gpl96_map, preferred_probes=GPL570_PREFERRED_PROBES)
    f96, _ = compute_cd20_features(g96, compute_ss_ranks=True)
    df_c96 = m96.join(f96)
    df_c96["CD20_IntPred_ML"] = apply_locked_ml(df_c96, locked_w)
    os_t = [c for c in m96.columns if "overall_survival" in c][0]
    os_e = [c for c in m96.columns if "life_status" in c][0]
    ttt_t = [c for c in m96.columns if "time_to_treatment" in c][0]
    ttt_e = [c for c in m96.columns if "treatment_status" in c][0]
    df_c96["os_time"] = pd.to_numeric(df_c96[os_t], errors="coerce") / 365.25
    df_c96["os_event"] = pd.to_numeric(df_c96[os_e], errors="coerce")
    df_c96["ttt_time"] = pd.to_numeric(df_c96[ttt_t], errors="coerce") / 365.25
    df_c96["ttt_event"] = pd.to_numeric(df_c96[ttt_e], errors="coerce")
    # Positive control LPL check in CLL (established high-risk unmutated IGHV marker!)
    if "LPL" in g96.index:
        df_c96["GENE_LPL"] = zscore_series(g96.loc["LPL", df_c96.index].astype(float))
        lpl_chk = fit_cox_single(df_c96, "os_time", "os_event", "GENE_LPL", covariates=[])
        print(f"  [CLL Positive Control GSE22762-GPL96] LPL OS HR={lpl_chk['hr']:.2f} (P={lpl_chk['p']:.2e}, n={lpl_chk['n']}, events={lpl_chk['events']})", flush=True)
    df_c96.to_csv(PROC / "clean_CLL_GSE22762_GPL96_features.csv")

    cll_rep_rows = []
    for ep, tc, ec in [("OS", "os_time", "os_event"), ("TTT", "ttt_time", "ttt_event")]:
        for sc in SCORES_EVAL:
            r = fit_cox_single(df_c96, tc, ec, sc, covariates=[])
            r.update({"cohort": "CLL_GSE22762_GPL96", "subtype": "CLL", "endpoint": ep, "score": sc})
            cll_rep_rows.append(r)
    cll_rep_df = pd.DataFrame(cll_rep_rows)
    cll_rep_df.to_csv(TABLES / "exp7f_cll_gse22762_gpl96_replication.csv", index=False)

    # Pooled DerSimonian-Laird CLL Meta-Analysis (GSE22762-GPL570 n=107 + GSE22762-GPL96 n=44 = N=151!)
    cll_prev = pd.read_csv(TABLES / "exp4c_cll_validation.csv")
    cll_meta_rows = []
    for ep in ["OS", "TTT"]:
        for sc in ["GENE_MS4A1", "FCGR2B_Bpure", "STOICH_Bpure", "CD20_IRS_Bpure", "CD20_IRS_FullMech", "CD20_IRS_SingleSample", "CD20_IntPred_ML", "C2_RECYCLING_SALVAGE", "COMPLEMENT_INHIB"]:
            r1 = cll_prev[(cll_prev["cohort"] == "CLL_GSE22762_GPL570") & (cll_prev["endpoint"] == ep) & (cll_prev["score"] == sc)]
            r2 = cll_rep_df[(cll_rep_df["endpoint"] == ep) & (cll_rep_df["score"] == sc)]
            if not r1.empty and not r2.empty:
                m = meta_analysis_dl(
                    np.array([r1.iloc[0]["log_hr"], r2.iloc[0]["log_hr"]]),
                    np.array([r1.iloc[0]["se"], r2.iloc[0]["se"]]),
                )
                m.update({
                    "endpoint": ep, "score": sc,
                    "n_total": int(r1.iloc[0]["n"] + r2.iloc[0]["n"]),
                    "events_total": int(r1.iloc[0]["events"] + r2.iloc[0]["events"]),
                    "hr_gpl570": float(r1.iloc[0]["hr"]), "p_gpl570": float(r1.iloc[0]["p"]),
                    "hr_gpl96": float(r2.iloc[0]["hr"]), "p_gpl96": float(r2.iloc[0]["p"]),
                })
                cll_meta_rows.append(m)
    cll_meta_df = pd.DataFrame(cll_meta_rows)
    cll_meta_df.to_csv(TABLES / "exp7f_cll_pooled_meta_n151.csv", index=False)
    print("\n--- Pooled CLL Independent Replication Meta-Analysis (GSE22762 GPL570 n=107 + GPL96 n=44, Total N=151) ---", flush=True)
    print(cll_meta_df[["endpoint", "score", "n_total", "events_total", "hr_gpl570", "p_gpl570", "hr_gpl96", "p_gpl96", "hr", "ci_low", "ci_high", "p", "I2"]].to_string(index=False), flush=True)

    # 2. GSE50006 (GPL570, n=220: 188 CLL vs 32 sorted healthy donor CD19+ B cells)
    m50, p50 = parse_series_matrix(RAW / "GSE50006/GSE50006_series_matrix.txt.gz", load_expr=True)
    assert p50 is not None
    g50 = collapse_probes_to_genes(p50, gpl570_map, preferred_probes=GPL570_PREFERRED_PROBES)
    f50, _ = compute_cd20_features(g50, compute_ss_ranks=True)
    df50 = m50.join(f50)
    df50["CD20_IntPred_ML"] = apply_locked_ml(df50, locked_w)
    df50["group"] = np.where(df50["phenotype"].str.contains("healthy", case=False), "Normal_Bcell", "CLL")
    print(f"\nCLL vs Normal B GSE50006 (GPL570): {g50.shape[0]} genes x {len(df50)} samples | groups={df50['group'].value_counts().to_dict()}", flush=True)
    df50.to_csv(PROC / "clean_CLL_GSE50006_vs_NormalB_features.csv")

    norm_rows = []
    cll_s = df50[df50["group"] == "CLL"]
    nb_s = df50[df50["group"] == "Normal_Bcell"]
    for m in ["RAW_MS4A1", "RAW_FCGR2B", "LOG_RATIO_FCGR2B_MS4A1", "SSRANK_MS4A1", "SSRANK_FCGR2B",
              "CD20_IRS_SingleSample", "CD20_IRS_Bpure", "C2_RECYCLING_SALVAGE", "D2_ER_EXPORT_TRAP", "COMPLEMENT_INHIB", "GENE_CD37"]:
        a = cll_s[m].dropna()
        b = nb_s[m].dropna()
        _, p_mw = stats.mannwhitneyu(a, b)
        norm_rows.append({
            "cohort": "GSE50006_GPL570",
            "metric": m,
            "n_CLL": len(a), "med_CLL": float(a.median()), "mean_CLL": float(a.mean()),
            "n_NormalB": len(b), "med_NormalB": float(b.median()), "mean_NormalB": float(b.mean()),
            "diff_CLL_minus_NormalB": float(a.median() - b.median()),
            "mw_p": float(p_mw),
        })
    norm_df = pd.DataFrame(norm_rows)
    norm_df.to_csv(TABLES / "exp7f_cll_vs_normalB_gse50006.csv", index=False)
    print("--- Malignant CLL (n=188) vs Sorted Healthy CD19+ Normal B Cells (n=32) [GSE50006] ---", flush=True)
    print(norm_df[["metric", "med_NormalB", "med_CLL", "diff_CLL_minus_NormalB", "mw_p"]].to_string(index=False), flush=True)
    return df_c96, df50, cll_meta_df


# ==============================================================================
# MODULE 7G: UNIFIED 8-ENTITY PAN-B-NHL ATLAS & EXPANDED META-ANALYSIS
# ==============================================================================
def run_7g_unified_8entity_atlas_and_meta(
    wm_dfs: dict[str, pd.DataFrame],
    bl_dfs: dict[str, pd.DataFrame],
    fl_prima: pd.DataFrame,
    mzl_216: pd.DataFrame,
    cll_50006: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    print("\n================ Exp 7G: Unified 8-Entity Pan-B-NHL Atlas & Expanded Meta-Analysis ================", flush=True)
    # Build cohort-independent single-sample atlas across ALL 8 B-NHL entities + Healthy B & Plasma references
    # Primary unified GPL570 comparison (zero platform shift!) + multi-platform replication summary
    df132 = pd.read_csv(PROC / "clean_GSE132929_features.csv", index_col=0)
    df79 = pd.read_csv(PROC / "clean_GSE79196_features.csv", index_col=0)
    df35 = pd.read_csv(PROC / "clean_SMZL_GSE35348_features.csv", index_col=0)
    df119 = pd.read_csv(PROC / "clean_FL_GSE119214_features.csv", index_col=0)
    df932 = pd.read_csv(PROC / "clean_MCL_GSE93291_features.csv", index_col=0)
    df2716 = pd.read_csv(PROC / "clean_MCL_GSE271664_rnaseq_features.csv", index_col=0)

    # Compute pan-B-NHL GPL570 reference medians from GSE132929 for standardized 4-quadrant projection on GPL570!
    # Wait: even better, compute within-sample cohort-free rank thresholds from Healthy Normal B (GSE50006 + GSE171739)
    # and report exact medians of SSRANK_MS4A1, SSRANK_FCGR2B, LOG_RATIO_FCGR2B_MS4A1, CD20_IRS_SingleSample!
    atlas_entries: list[tuple[str, str, str, pd.DataFrame]] = [
        # Physiological Anchors (GPL570)
        ("Healthy CD19+ B (PB)", "GSE50006", "GPL570", cll_50006[cll_50006["group"] == "Normal_Bcell"]),
        ("Healthy CD19+ B (BM)", "GSE171739", "GPL570", wm_dfs["GSE171739"][wm_dfs["GSE171739"]["group"] == "CTRL_CD19"]),
        # 1. Burkitt Lymphoma (BL) — 3 platforms
        ("Burkitt (BL)", "GSE132929", "GPL570", df132[df132["entity"] == "BL"]),
        ("Burkitt (mBL)", "GSE4475", "GPL96", bl_dfs["GSE4475"][bl_dfs["GSE4475"]["entity"] == "BL (mBL)"]),
        ("Burkitt (FFPE BL)", "GSE69051", "Illumina_FFPE", bl_dfs["GSE69051"][bl_dfs["GSE69051"]["bdc.class"] == "BL"]),
        # 2. Follicular Lymphoma (FL) — 3 cohorts
        ("FL (Nodal)", "GSE132929", "GPL570", df132[df132["entity"] == "FL"]),
        ("FL (PRIMA RCT)", "GSE93261", "GPL570", fl_prima),
        ("FL (BCCA FFPE)", "GSE119214", "Illumina_FFPE", df119),
        # 3. DLBCL (GCB & ABC)
        ("DLBCL-GCB", "GSE132929", "GPL570", df132[df132["entity"] == "DLBCL-GCB"]),
        ("DLBCL-ABC", "GSE132929", "GPL570", df132[df132["entity"] == "DLBCL-ABC"]),
        ("DLBCL-GCB (GPL96)", "GSE4475", "GPL96", bl_dfs["GSE4475"][bl_dfs["GSE4475"]["entity"] == "DLBCL-GCB"]),
        ("DLBCL-ABC (GPL96)", "GSE4475", "GPL96", bl_dfs["GSE4475"][bl_dfs["GSE4475"]["entity"] == "DLBCL-ABC"]),
        # 4. Marginal Zone Lymphoma (MZL: Nodal, Splenic, Extranodal Ocular MALT)
        ("MZL (Nodal)", "GSE132929", "GPL570", df132[df132["entity"] == "MZL"]),
        ("SMZL (Splenic)", "GSE35348", "GPL570", df35),
        ("SMZL (Purified)", "GSE79196", "GPL570", df79[df79["entity"] == "SMZL"]),
        ("EMZL (Ocular MALT)", "GSE216340", "RNA-seq", mzl_216[mzl_216["entity"] == "EMZL"]),
        # 5. Mantle Cell Lymphoma (MCL) — 4 cohorts
        ("MCL (Nodal)", "GSE132929", "GPL570", df132[df132["entity"] == "MCL"]),
        ("MCL (LLMPP)", "GSE93291", "GPL570", df932),
        ("MCL (Purified)", "GSE79196", "GPL570", df79[df79["entity"] == "MCL"]),
        ("MCL (RNA-seq)", "GSE271664", "RNA-seq", df2716),
        # 6. Waldenstrom Macroglobulinemia (WM/LPL) — B-cell & Plasma-cell compartments!
        ("IgM MGUS (CD19+ B)", "GSE171739", "GPL570", wm_dfs["GSE171739"][wm_dfs["GSE171739"]["group"] == "IgMMGUS_CD19"]),
        ("WM (CD19+ B-clone)", "GSE171739", "GPL570", wm_dfs["GSE171739"][wm_dfs["GSE171739"]["group"] == "WM_CD19"]),
        ("WM (CD19+ B-clone)", "GSE6691", "GPL96", wm_dfs["GSE6691"][wm_dfs["GSE6691"]["group"] == "WM_Bcell"]),
        ("WM (CD138+ PC-clone)", "GSE171739", "GPL570", wm_dfs["GSE171739"][wm_dfs["GSE171739"]["group"] == "WM_CD138"]),
        ("WM (CD138+ PC-clone)", "GSE6691", "GPL96", wm_dfs["GSE6691"][wm_dfs["GSE6691"]["group"] == "WM_Plasma"]),
        ("WM (CD138+ PC-clone)", "GSE9656", "GPL570", wm_dfs["GSE9656"][wm_dfs["GSE9656"]["group"] == "WM_Plasma"]),
        ("WM (CD138+ PC-clone)", "GSE232994", "RNA-seq", wm_dfs["GSE232994"][wm_dfs["GSE232994"]["genotype"] == "WM"]),
        # 7. Chronic Lymphocytic Leukemia (CLL) — 3 cohorts
        ("CLL (PBMC)", "GSE50006", "GPL570", cll_50006[cll_50006["group"] == "CLL"]),
        ("CLL (Purified)", "GSE79196", "GPL570", df79[df79["entity"] == "CLL"]),
        ("CLL (BM Sorted)", "GSE6691", "GPL96", wm_dfs["GSE6691"][wm_dfs["GSE6691"]["group"] == "CLL_Bcell"]),
        # Plasma Cell Anchors
        ("Healthy CD138+ PC", "GSE171739", "GPL570", wm_dfs["GSE171739"][wm_dfs["GSE171739"]["group"] == "CTRL_CD138"]),
        ("MM (CD138+ PC)", "GSE6691", "GPL96", wm_dfs["GSE6691"][wm_dfs["GSE6691"]["group"] == "MM_Plasma"]),
    ]

    atlas_rows = []
    for ent_lbl, cid, plat, sdf in atlas_entries:
        if sdf.empty:
            continue
        atlas_rows.append({
            "entity_label": ent_lbl,
            "cohort": cid,
            "platform": plat,
            "n": len(sdf),
            "med_SSRANK_MS4A1": float(sdf["SSRANK_MS4A1"].median()),
            "iqr_SSRANK_MS4A1": float(sdf["SSRANK_MS4A1"].quantile(0.75) - sdf["SSRANK_MS4A1"].quantile(0.25)),
            "med_SSRANK_FCGR2B": float(sdf["SSRANK_FCGR2B"].median()),
            "iqr_SSRANK_FCGR2B": float(sdf["SSRANK_FCGR2B"].quantile(0.75) - sdf["SSRANK_FCGR2B"].quantile(0.25)),
            "med_CD20_IRS_SingleSample": float(sdf["CD20_IRS_SingleSample"].median()),
            "iqr_CD20_IRS_SingleSample": float(sdf["CD20_IRS_SingleSample"].quantile(0.75) - sdf["CD20_IRS_SingleSample"].quantile(0.25)),
            "med_LOG_RATIO_FCGR2B_MS4A1": float(sdf["LOG_RATIO_FCGR2B_MS4A1"].median()),
            "med_SSRANK_C2_RECYCLING": float(sdf["SSRANK_C2_RECYCLING_SALVAGE"].median()) if "SSRANK_C2_RECYCLING_SALVAGE" in sdf.columns else np.nan,
            "med_SSRANK_CD37": float(sdf["SSRANK_CD37"].median()) if "SSRANK_CD37" in sdf.columns else np.nan,
        })
    atlas_df = pd.DataFrame(atlas_rows)
    atlas_df.to_csv(TABLES / "exp7g_unified_8entity_pan_bnhl_atlas.csv", index=False)
    print("\n--- Unified 8-Entity Pan-B-NHL Cohort-Free Single-Sample Atlas (Sorted by CD20_IRS_SingleSample) ---", flush=True)
    print(atlas_df.sort_values("med_CD20_IRS_SingleSample", ascending=False)[
        ["entity_label", "cohort", "platform", "n", "med_SSRANK_MS4A1", "med_SSRANK_FCGR2B", "med_CD20_IRS_SingleSample", "med_LOG_RATIO_FCGR2B_MS4A1"]
    ].to_string(index=False), flush=True)

    # Expanded Random-Effects Meta-Analysis directly from exp3/exp4 + GSE4475 confirmed Non-R DLBCL Control (4th DLBCL control!)
    goya = pd.read_csv(TABLES / "exp3a_goya_deconv_interactions.csv")
    lysa = pd.read_csv(TABLES / "exp3b_lysa_gse87371_interactions.csv")
    llmpp = pd.read_csv(TABLES / "exp3c_llmpp_gse10846_upgraded.csv")
    hmrn = pd.read_csv(TABLES / "exp3d_hmrn_gse181063_rchop.csv")
    fl_res = pd.read_csv(TABLES / "exp4a_fl_validation.csv")
    mcl_res = pd.read_csv(TABLES / "exp4b_mcl_validation.csv")
    bl_surv = pd.read_csv(TABLES / "exp7b_burkitt_and_gse4475_survival.csv")

    exp_meta_rows = []
    expanded_forest_rows = []
    for sc in ["GENE_MS4A1", "FCGR2B_Bpure", "STOICH_Bpure", "CD20_IRS_Bpure", "CD20_IRS_LinBpure", "CD20_IRS_SingleSample", "CD20_IRS_FullMech", "CD20_IntPred_ML"]:
        t1_dl, ct_dl, t1_pan, ct_pan = [], [], [], []

        def _add(bucket_list: list, label: str, subtype: str, arm: str, n: float, ev: float, lhr: float, se: float, hr: float, cl: float, ch: float, p: float) -> None:
            if np.isfinite(lhr) and np.isfinite(se) and se > 0:
                bucket_list.append((n, ev, lhr, se))
                if sc == "CD20_IRS_Bpure":
                    expanded_forest_rows.append({
                        "score": sc, "label": label, "subtype": subtype, "arm_class": arm,
                        "n": int(n), "events": int(ev), "log_hr": float(lhr), "se": float(se),
                        "hr": float(hr), "ci_low": float(cl), "ci_high": float(ch), "p": float(p),
                    })

        # 1. GOYA PFS
        sg = goya[(goya["endpoint"] == "PFS") & (goya["score"] == sc)]
        if not sg.empty:
            r = sg.iloc[0]
            _add(t1_dl, "DLBCL | GOYA RCT (Rituximab, PFS)", "DLBCL", "TypeI_AntiCD20", r["n_arm0"], r["events_arm0"], r["log_hr_arm0"], r["se_arm0"], r["hr_arm0"], r["ci_low_arm0"], r["ci_high_arm0"], r["p_arm0"])
            _add(ct_dl, "DLBCL | GOYA RCT (Obinutuzumab, PFS)", "DLBCL", "Control_TypeII_or_NonR", r["n_arm1"], r["events_arm1"], r["log_hr_arm1"], r["se_arm1"], r["hr_arm1"], r["ci_low_arm1"], r["ci_high_arm1"], r["p_arm1"])
        # 2. LYSA PFS (R-chemo arm)
        sl = lysa[(lysa["endpoint"] == "PFS") & (lysa["score"] == sc)]
        if not sl.empty:
            r = sl.iloc[0]
            _add(t1_dl, "DLBCL | LYSA GSE87371 (R-chemo, PFS)", "DLBCL", "TypeI_AntiCD20", r["n_arm1"], r["events_arm1"], r["log_hr_arm1"], r["se_arm1"], r["hr_arm1"], r["ci_low_arm1"], r["ci_high_arm1"], r["p_arm1"])
        # 3. LLMPP GSE10846 OS
        sll = llmpp[llmpp["score"] == sc]
        if not sll.empty:
            r = sll.iloc[0]
            _add(t1_dl, "DLBCL | LLMPP GSE10846 (R-CHOP, OS)", "DLBCL", "TypeI_AntiCD20", r["n_arm1"], r["events_arm1"], r["log_hr_arm1"], r["se_arm1"], r["hr_arm1"], r["ci_low_arm1"], r["ci_high_arm1"], r["p_arm1"])
            _add(ct_dl, "DLBCL | LLMPP GSE10846 (CHOP Only, OS)", "DLBCL", "Control_TypeII_or_NonR", r["n_arm0"], r["events_arm0"], r["log_hr_arm0"], r["se_arm0"], r["hr_arm0"], r["ci_low_arm0"], r["ci_high_arm0"], r["p_arm0"])
        # 4. HMRN GSE181063 OS
        sh1 = hmrn[(hmrn["cohort"] == "HMRN_GSE181063_RCHOP") & (hmrn["score"] == sc)]
        if not sh1.empty:
            r = sh1.iloc[0]
            _add(t1_dl, "DLBCL | HMRN GSE181063 (R-CHOP, OS)", "DLBCL", "TypeI_AntiCD20", r["n"], r["events"], r["log_hr"], r["se"], r["hr"], r["ci_low"], r["ci_high"], r["p"])
        sh0 = hmrn[(hmrn["cohort"] == "HMRN_GSE181063_PureNonR") & (hmrn["score"] == sc)]
        if not sh0.empty:
            r = sh0.iloc[0]
            _add(ct_dl, "DLBCL | HMRN GSE181063 (Pure Non-R, OS)", "DLBCL", "Control_TypeII_or_NonR", r["n"], r["events"], r["log_hr"], r["se"], r["hr"], r["ci_low"], r["ci_high"], r["p"])
        # 5. NEW 4th DLBCL Negative Control: GSE4475 Confirmed Non-Rituximab DLBCL OS!
        s44 = bl_surv[(bl_surv["cohort"] == "DLBCL_GSE4475_NonR_Control_OS") & (bl_surv["score"] == sc)]
        if not s44.empty:
            r = s44.iloc[0]
            _add(ct_dl, "DLBCL | MMML GSE4475 (Non-R Control, OS)", "DLBCL", "Control_TypeII_or_NonR", r["n"], r["events"], r["log_hr"], r["se"], r["hr"], r["ci_low"], r["ci_high"], r["p"])

        # Copy DLBCL into Pan-B-NHL then add FL & MCL
        t1_pan.extend(t1_dl)
        ct_pan.extend(ct_dl)
        sfl1 = fl_res[(fl_res["cohort"] == "FL_BCCA_GSE119214_Rchemo") & (fl_res["endpoint"] == "FFS") & (fl_res["score"] == sc)]
        if not sfl1.empty:
            r = sfl1.iloc[0]
            _add(t1_pan, "FL | BCCA GSE119214 (R-CVP+Maint, FFS)", "FL", "TypeI_AntiCD20", r["n"], r["events"], r["log_hr"], r["se"], r["hr"], r["ci_low"], r["ci_high"], r["p"])
        sfl0 = fl_res[(fl_res["cohort"] == "FL_LLMPP_GSE16131_PreRitux") & (fl_res["score"] == sc)]
        if not sfl0.empty:
            r = sfl0.iloc[0]
            _add(ct_pan, "FL | LLMPP GSE16131 (Pre-Ritux, OS)", "FL", "Control_TypeII_or_NonR", r["n"], r["events"], r["log_hr"], r["se"], r["hr"], r["ci_low"], r["ci_high"], r["p"])
        sm1 = mcl_res[(mcl_res["cohort"] == "MCL_NatComm2025_GSE271664_Ritux") & (mcl_res["endpoint"] == "OS") & (mcl_res["score"] == sc)]
        if not sm1.empty:
            r = sm1.iloc[0]
            _add(t1_pan, "MCL | NatComm2025 GSE271664 (R-chemo, OS)", "MCL", "TypeI_AntiCD20", r["n"], r["events"], r["log_hr"], r["se"], r["hr"], r["ci_low"], r["ci_high"], r["p"])
        sm0 = mcl_res[(mcl_res["cohort"] == "MCL_LLMPP_GSE93291_HistChemo") & (mcl_res["score"] == sc)]
        if not sm0.empty:
            r = sm0.iloc[0]
            _add(ct_pan, "MCL | LLMPP GSE93291 (Hist Chemo, OS)", "MCL", "Control_TypeII_or_NonR", r["n"], r["events"], r["log_hr"], r["se"], r["hr"], r["ci_low"], r["ci_high"], r["p"])

        if not t1_dl or not ct_dl:
            continue
        m_t1_dl = meta_analysis_dl(np.array([x[2] for x in t1_dl]), np.array([x[3] for x in t1_dl]))
        m_ct_dl = meta_analysis_dl(np.array([x[2] for x in ct_dl]), np.array([x[3] for x in ct_dl]))
        z_dl = (m_t1_dl["log_hr"] - m_ct_dl["log_hr"]) / np.sqrt(m_t1_dl["se"] ** 2 + m_ct_dl["se"] ** 2)
        p_int_dl = float(2.0 * stats.norm.sf(abs(z_dl)))

        m_t1_all = meta_analysis_dl(np.array([x[2] for x in t1_pan]), np.array([x[3] for x in t1_pan]))
        m_ct_all = meta_analysis_dl(np.array([x[2] for x in ct_pan]), np.array([x[3] for x in ct_pan]))
        z_all = (m_t1_all["log_hr"] - m_ct_all["log_hr"]) / np.sqrt(m_t1_all["se"] ** 2 + m_ct_all["se"] ** 2)
        p_int_all = float(2.0 * stats.norm.sf(abs(z_all)))

        exp_meta_rows.append({
            "score": sc,
            "dlbcl_t1_k": m_t1_dl["k"], "dlbcl_t1_n": int(sum(x[0] for x in t1_dl)), "dlbcl_t1_hr": m_t1_dl["hr"], "dlbcl_t1_p": m_t1_dl["p"],
            "dlbcl_ct_k": m_ct_dl["k"], "dlbcl_ct_n": int(sum(x[0] for x in ct_dl)), "dlbcl_ct_hr": m_ct_dl["hr"], "dlbcl_ct_p": m_ct_dl["p"],
            "dlbcl_p_interaction": p_int_dl,
            "pan_t1_k": m_t1_all["k"], "pan_t1_n": int(sum(x[0] for x in t1_pan)), "pan_t1_hr": m_t1_all["hr"], "pan_t1_p": m_t1_all["p"],
            "pan_ct_k": m_ct_all["k"], "pan_ct_n": int(sum(x[0] for x in ct_pan)), "pan_ct_hr": m_ct_all["hr"], "pan_ct_p": m_ct_all["p"],
            "pan_p_interaction": p_int_all,
        })

    exp_meta_df = pd.DataFrame(exp_meta_rows)
    exp_meta_df.to_csv(TABLES / "exp7g_expanded_meta_analysis.csv", index=False)
    pd.DataFrame(expanded_forest_rows).to_csv(TABLES / "exp7g_expanded_forest_cd20_irs_bpure.csv", index=False)
    print("\n--- Expanded Random-Effects Meta-Analysis (Including GSE4475 Non-R DLBCL Control) ---", flush=True)
    print(exp_meta_df.to_string(index=False), flush=True)
    return atlas_df, exp_meta_df


def main() -> None:
    print("Loading platform annotations & frozen GOYA-Rituximab ML weights...", flush=True)
    gpl570_map = load_platform_map(RAW / "GPL570.annot.gz")
    gpl96_map = load_platform_map(RAW / "platforms/GPL96.annot.gz")
    gpl10558_map = load_platform_map(RAW / "platforms/GPL10558.annot.gz")
    locked_w = json.loads((PROC / "locked_cd20_intpred_ml_weights.json").read_text(encoding="utf-8"))
    print("Locked ML weights:", locked_w, flush=True)

    wm_dfs = run_7a_wm_cohorts(gpl570_map, gpl96_map, locked_w)
    bl_dfs = run_7b_burkitt_cohorts(gpl96_map, gpl10558_map, locked_w)
    fl_prima = run_7c_fl_prima(gpl570_map, locked_w)
    _ = run_7d_mcl_expansion(locked_w)
    mzl_216 = run_7e_mzl_expansion(locked_w)
    _, cll_50006, _ = run_7f_cll_expansion(gpl570_map, gpl96_map, locked_w)
    run_7g_unified_8entity_atlas_and_meta(wm_dfs, bl_dfs, fl_prima, mzl_216, cll_50006)
    print("\n================ Experiment 7 COMPLETE! ================", flush=True)


if __name__ == "__main__":
    main()
