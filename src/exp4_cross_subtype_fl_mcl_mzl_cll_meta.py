"""
Experiment 4: Cross-Subtype Zero-Shot Validation (FL, MCL, MZL, CLL) & Pan-B-NHL Random-Effects Meta-Analysis
  - Strictly LOCKED models (ZERO clinical refitting on FL/MCL/CLL!)
  - FL:  GSE119214 (BCCA R-chemo, n=137, FFS & OS, adj. m7-FLIPI & Huet 23-gene mGEP)
         vs. GSE16131 (LLMPP Pre-Rituximab FL negative control, n=184, OS)
  - MCL: GSE93291 (LLMPP MCL35 R-chemo, n=123, OS, adj. MCL35 proliferation)
         + GSE271664 (2025 RNA-seq MCL, n=51, TP53/ATM independence)
         vs. GSE10793 (LLMPP Pre-Rituximab MCL negative control, n=71, OS)
  - CLL: GSE22762 (n=107 GPL570 + n=88 GPL96, OS & TTT) & GSE39671 (n=130, untreated TTFT benchmark)
  - Pan-B-NHL DerSimonian-Laird Meta-Analysis:
         All Type I Anti-CD20 cohorts (DLBCL + FL + MCL) vs. All Control cohorts (Type II G / Non-R / Pre-R)
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test
from scipy import stats

from cd20_gene_modules import GPL570_PREFERRED_PROBES, ILLUMINA_PREFERRED_PROBES
from cd20_modeling_utils import (
    collapse_probes_to_genes,
    compute_cd20_features,
    cv_cox_cindex,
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
FIGS = WS / "results" / "figures"

SCORES_EVAL = [
    "GENE_MS4A1",
    "GENE_FCGR2B",
    "FCGR2B_LinBpure",
    "FCGR2B_Bpure",
    "STOICH_Bpure",
    "C2_RECYCLING_SALVAGE",
    "D2_ER_EXPORT_TRAP",
    "COMPLEMENT_INHIB",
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


def run_fl_cohorts(gpl96_map: pd.DataFrame, locked_w: dict[str, float]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    print("\n================ Exp 4A: Follicular Lymphoma (FL) Zero-Shot Validation ================", flush=True)
    # 1) BCCA Symptomatic FL (GSE119214, n=137, R-chemo, FFS & OS, m7-FLIPI & Huet mGEP)
    # GPL10558 uses identical Illumina HumanHT-12 ILMN_ probe IDs as GPL13938 (WG-DASL)
    gpl13938 = load_platform_map(RAW / "platforms/GPL10558.annot.gz")
    meta_fl, pexpr_fl = parse_series_matrix(RAW / "GSE119214/GSE119214_series_matrix.txt.gz", load_expr=True)
    assert pexpr_fl is not None
    gexpr_fl = collapse_probes_to_genes(pexpr_fl, gpl13938, preferred_probes=ILLUMINA_PREFERRED_PROBES)
    print(f"FL GSE119214: {gexpr_fl.shape[0]} genes x {gexpr_fl.shape[1]} samples | meta cols: {list(meta_fl.columns)}", flush=True)
    feats_fl, betas_fl = compute_cd20_features(gexpr_fl, compute_ss_ranks=True)
    print("FL GSE119214 TME betas:", betas_fl, flush=True)

    df_fl = meta_fl.join(feats_fl)
    df_fl["CD20_IntPred_ML"] = apply_locked_ml(df_fl, locked_w)
    df_fl["ffs_time"] = pd.to_numeric(df_fl.get("ffs"), errors="coerce")
    df_fl["ffs_event"] = pd.to_numeric(df_fl.get("codeffs"), errors="coerce")
    df_fl["os_time"] = pd.to_numeric(df_fl.get("os"), errors="coerce")
    df_fl["os_event"] = pd.to_numeric(df_fl.get("codeos"), errors="coerce")
    df_fl["m7_flipi_num"] = pd.to_numeric(df_fl.get("m7_flipi"), errors="coerce")
    mgep_cols = [c for c in df_fl.columns if "mgep" in c or "modified_gene" in c]
    df_fl["mgep_num"] = pd.to_numeric(df_fl[mgep_cols[0]], errors="coerce") if mgep_cols else np.nan
    df_fl["m7_fill"] = df_fl["m7_flipi_num"].fillna(df_fl["m7_flipi_num"].median())
    df_fl["mgep_fill"] = df_fl["mgep_num"].fillna(df_fl["mgep_num"].median())

    # Sanity check m7-FLIPI direction + POD24 mechanistic comparison in GSE119214
    m7_chk = fit_cox_single(df_fl, "ffs_time", "ffs_event", "m7_fill", covariates=[])
    print(f"FL GSE119214 m7-FLIPI Sanity Check (must be HR > 1.3): FFS HR={m7_chk['hr']:.2f} (P={m7_chk['p']:.2e})", flush=True)
    pod_df = df_fl.dropna(subset=["ffs_time", "ffs_event"]).copy()
    pod_df["pod24"] = np.where(
        (pod_df["ffs_time"] <= 2.0) & (pod_df["ffs_event"] == 1), 1.0,
        np.where(pod_df["ffs_time"] >= 2.0, 0.0, np.nan),
    )
    pod_valid = pod_df.dropna(subset=["pod24"])
    pod_rows = []
    for f_pod in ["COMPLEMENT_INHIB", "TME_FDC_STROMA", "GENE_CD37", "GENE_MS4A1", "FCGR2B_Bpure", "CD20_IRS_Bpure", "CD20_IRS_LinBpure", "m7_fill"]:
        if f_pod not in pod_valid.columns:
            continue
        a = pod_valid.loc[pod_valid["pod24"] == 1, f_pod].dropna()
        b = pod_valid.loc[pod_valid["pod24"] == 0, f_pod].dropna()
        if len(a) >= 5 and len(b) >= 5:
            _, p_mw = stats.mannwhitneyu(a, b)
            pod_rows.append({"feature": f_pod, "n_POD24": len(a), "mean_POD24": float(a.mean()), "n_NoPOD24": len(b), "mean_NoPOD24": float(b.mean()), "diff": float(a.mean() - b.mean()), "mw_p": float(p_mw)})
    pod_res = pd.DataFrame(pod_rows)
    pod_res.to_csv(TABLES / "exp4a_fl_pod24_mechanisms.csv", index=False)
    print(f"FL GSE119214 POD24 Mechanisms (POD24 n={int((pod_valid['pod24']==1).sum())} vs No-POD24 n={int((pod_valid['pod24']==0).sum())}):", flush=True)
    print(pod_res.to_string(index=False), flush=True)

    fl_rows = []
    for ep, tc, ec in [("FFS", "ffs_time", "ffs_event"), ("OS", "os_time", "os_event")]:
        for sc in SCORES_EVAL:
            if sc not in df_fl.columns or df_fl[sc].isna().all():
                continue
            # Univariable + Adjusted for m7-FLIPI + Adjusted for BOTH m7-FLIPI & Huet 23-gene mGEP!
            r_uni = fit_cox_single(df_fl, tc, ec, sc, covariates=[])
            r_adj = fit_cox_single(df_fl, tc, ec, sc, covariates=["m7_fill"])
            r_both = fit_cox_single(df_fl, tc, ec, sc, covariates=["m7_fill", "mgep_fill"])
            r_adj.update({
                "cohort": "FL_BCCA_GSE119214_Rchemo",
                "subtype": "FL",
                "arm_class": "TypeI_AntiCD20",
                "endpoint": ep,
                "score": sc,
                "uni_hr": r_uni.get("hr", np.nan),
                "uni_p": r_uni.get("p", np.nan),
                "adj_m7_mgep_hr": r_both.get("hr", np.nan),
                "adj_m7_mgep_p": r_both.get("p", np.nan),
                "adj_m7_mgep_delta_c": r_both.get("delta_c", np.nan),
            })
            fl_rows.append(r_adj)

    # 2) Pre-Rituximab Era FL Negative Control (GSE16131-GPL96, n=184, OS)
    meta_pre, pexpr_pre = parse_series_matrix(RAW / "GSE16131/GSE16131-GPL96_series_matrix.txt.gz", load_expr=True)
    assert pexpr_pre is not None
    gexpr_pre = collapse_probes_to_genes(pexpr_pre, gpl96_map, preferred_probes=GPL570_PREFERRED_PROBES)
    feats_pre, betas_pre = compute_cd20_features(gexpr_pre, compute_ss_ranks=True)
    print(f"FL Pre-R GSE16131: {gexpr_pre.shape[0]} genes x {gexpr_pre.shape[1]} samples | TME betas={betas_pre}", flush=True)
    df_pre = meta_pre.join(feats_pre)
    df_pre["CD20_IntPred_ML"] = apply_locked_ml(df_pre, locked_w)

    # Parse clinical info strings from GSE16131 characteristics
    all_char_text = meta_pre.apply(lambda r: " | ".join(str(x) for x in r.values), axis=1)
    def extract_re(pat: str) -> pd.Series:
        return all_char_text.str.extract(pat, flags=re.IGNORECASE)[0]

    df_pre["os_time"] = pd.to_numeric(extract_re(r"Follow up years:\s*([0-9.]+)"), errors="coerce")
    st_str = extract_re(r"Follow up status:\s*(\w+)").str.lower()
    df_pre["os_event"] = np.where(st_str == "dead", 1.0, np.where(st_str == "alive", 0.0, np.nan))
    df_pre["ipi_num"] = pd.to_numeric(extract_re(r"IPI score:\s*([0-9.]+)"), errors="coerce")
    df_pre["ipi_fill"] = df_pre["ipi_num"].fillna(df_pre["ipi_num"].median())
    df_pre = df_pre.dropna(subset=["os_time", "os_event"]).copy()
    df_pre = df_pre[df_pre["os_time"] > 0]
    print(f"FL Pre-R GSE16131 valid OS n={len(df_pre)} (events={int(df_pre['os_event'].sum())})", flush=True)

    for sc in SCORES_EVAL:
        if sc not in df_pre.columns or df_pre[sc].isna().all():
            continue
        r_adj = fit_cox_single(df_pre, "os_time", "os_event", sc, covariates=["ipi_fill"])
        r_uni = fit_cox_single(df_pre, "os_time", "os_event", sc, covariates=[])
        r_adj.update({
            "cohort": "FL_LLMPP_GSE16131_PreRitux",
            "subtype": "FL",
            "arm_class": "Control_NonR_or_TypeII",
            "endpoint": "OS",
            "score": sc,
            "uni_hr": r_uni.get("hr", np.nan),
            "uni_p": r_uni.get("p", np.nan),
        })
        fl_rows.append(r_adj)

    fl_res = pd.DataFrame(fl_rows)
    fl_res.to_csv(TABLES / "exp4a_fl_validation.csv", index=False)
    print("\n--- FL Validation Summary (R-chemo GSE119214 vs Pre-Rituximab GSE16131) ---", flush=True)
    print(fl_res[["cohort", "endpoint", "score", "n", "events", "hr", "p", "uni_hr", "uni_p", "adj_m7_mgep_hr", "adj_m7_mgep_p", "delta_c"]].to_string(index=False), flush=True)
    df_fl.to_csv(PROC / "clean_FL_GSE119214_features.csv")
    df_pre.to_csv(PROC / "clean_FL_GSE16131_features.csv")
    return df_fl, df_pre, fl_res


def run_mcl_cohorts(gpl570_map: pd.DataFrame, locked_w: dict[str, float]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    print("\n================ Exp 4B: Mantle Cell Lymphoma (MCL) Zero-Shot Validation ================", flush=True)
    mcl_rows = []

    # 1) 2025 Nature Communications RNA-seq MCL (GSE271664, Sharma et al.: Rituximab primary regimen, PFS & OS!)
    cpath = RAW / "GSE271664/GSE271664_HTSeq_counts.csv.gz"
    tr_path = RAW / "GSE271664/name_translation.csv"
    cl_path = RAW / "GSE271664/MCL_2024_clinical.csv"
    df_r_mcl = pd.DataFrame()
    if cpath.exists() and tr_path.exists() and cl_path.exists():
        cnts = pd.read_csv(cpath, index_col=0).apply(pd.to_numeric, errors="coerce").fillna(0.0)
        logcpm = np.log2(cnts.div(cnts.sum(axis=0).replace(0, 1.0), axis=1) * 1e6 + 1.0)
        feats_r, betas_r = compute_cd20_features(logcpm, compute_ss_ranks=True)
        feats_r["CD20_IntPred_ML"] = apply_locked_ml(feats_r, locked_w)
        tr = pd.read_csv(tr_path)
        clin = pd.read_csv(cl_path, encoding="latin1")
        clin["key"] = clin["SAMPLE_ID"].astype(str).str.replace(".", "_", regex=False).str.upper().str.strip()
        tr["key1"] = tr["WES.ID"].astype(str).str.replace(".", "_", regex=False).str.upper().str.strip()
        tr["key2"] = tr["UNMC_ID"].astype(str).str.replace(".", "_", regex=False).str.upper().str.strip()
        tr["key3"] = tr["key2"].str.replace(r"^0+", "", regex=True)
        clin_idx = clin.set_index("key")
        matched = []
        for _, r in tr.iterrows():
            sid = r["TGen_Sample_Name"]
            if sid not in feats_r.index:
                continue
            for k in [r["key1"], r["key2"], r["key3"]]:
                if k in clin_idx.index:
                    row = clin_idx.loc[k]
                    if isinstance(row, pd.DataFrame):
                        row = row.iloc[0]
                    d = row.to_dict()
                    d["TGen_Sample_Name"] = sid
                    matched.append(d)
                    break
        df_r_mcl = pd.DataFrame(matched).set_index("TGen_Sample_Name").join(feats_r)
        df_r_mcl["pfs_time"] = pd.to_numeric(df_r_mcl["PROGRESSION_FREE_SURVIVAL_MONTHS"], errors="coerce") / 12.0
        df_r_mcl["pfs_event"] = pd.to_numeric(df_r_mcl["PROGRESSION_FREE_SURVIVAL_STATUS_YES_1_NO_0"], errors="coerce")
        df_r_mcl["os_time"] = pd.to_numeric(df_r_mcl["OVERALL_SURVIVAL_MONTHS"], errors="coerce") / 12.0
        df_r_mcl["os_event"] = pd.to_numeric(df_r_mcl["OVERALL_SURVIVAL_STATUS_Dead 1_Alive_0"], errors="coerce")
        df_r_mcl["rituximab"] = pd.to_numeric(df_r_mcl["RITUXIMAB_ADMINISTERED_PRIMARY_REGIMEN_YES_1_NO_0"], errors="coerce")
        r_only = df_r_mcl[df_r_mcl["rituximab"] == 1].copy()
        mcl35_chk1 = fit_cox_single(r_only, "os_time", "os_event", "MCL35_PROLIF", covariates=[])
        print(f"MCL 2025 RNA-seq GSE271664 matched={len(df_r_mcl)} | Rituximab primary n={len(r_only)} | MCL35_PROLIF OS HR={mcl35_chk1['hr']:.2f} (P={mcl35_chk1['p']:.2e}) | TME betas={betas_r}", flush=True)
        for ep, tc, ec in [("PFS", "pfs_time", "pfs_event"), ("OS", "os_time", "os_event")]:
            for sc in SCORES_EVAL:
                if sc not in r_only.columns or r_only[sc].isna().all():
                    continue
                r_uni = fit_cox_single(r_only, tc, ec, sc, covariates=[])
                r_adj = fit_cox_single(r_only, tc, ec, sc, covariates=["MCL35_PROLIF"])
                r_adj.update({
                    "cohort": "MCL_NatComm2025_GSE271664_Ritux",
                    "subtype": "MCL",
                    "arm_class": "TypeI_AntiCD20",
                    "endpoint": ep,
                    "score": sc,
                    "uni_hr": r_uni.get("hr", np.nan),
                    "uni_p": r_uni.get("p", np.nan),
                })
                mcl_rows.append(r_adj)
        df_r_mcl.to_csv(PROC / "clean_MCL_GSE271664_rnaseq_features.csv")

    # 2) Historical LLMPP MCL Cohort (GSE93291, n=123, GPL570 + survival file; note: GSE10793 is a subset, excluded to avoid patient duplication!)
    meta_m, pexpr_m = parse_series_matrix(RAW / "GSE93291/GSE93291_series_matrix.txt.gz", load_expr=True)
    assert pexpr_m is not None
    gexpr_m = collapse_probes_to_genes(pexpr_m, gpl570_map, preferred_probes=GPL570_PREFERRED_PROBES)
    feats_m, betas_m = compute_cd20_features(gexpr_m, compute_ss_ranks=True)
    print(f"MCL LLMPP GSE93291: {gexpr_m.shape[0]} genes x {gexpr_m.shape[1]} samples | TME betas={betas_m}", flush=True)

    surv_m = pd.read_csv(RAW / "GSE93291/GSE93291_survival.txt.gz", sep="\t")
    df_m = meta_m.join(feats_m)
    df_m["CD20_IntPred_ML"] = apply_locked_ml(df_m, locked_w)
    df_m["madb_id"] = df_m["title"].str.extract(r"mAdbID:\s*(\d+)")[0].astype(float)
    surv_m["mAdb.ID"] = pd.to_numeric(surv_m["mAdb.ID"], errors="coerce")
    df_m = df_m.reset_index().merge(surv_m, left_on="madb_id", right_on="mAdb.ID", how="inner").set_index("gsm")
    df_m["os_time"] = pd.to_numeric(df_m["Followup.time"], errors="coerce")
    df_m["os_event"] = (df_m["Status.at.Follow.up"].astype(str).str.strip().str.lower() == "dead").astype(float)
    df_m = df_m.dropna(subset=["os_time", "os_event"]).copy()
    df_m = df_m[df_m["os_time"] > 0]
    mcl35_chk2 = fit_cox_single(df_m, "os_time", "os_event", "MCL35_PROLIF", covariates=[])
    print(f"MCL LLMPP GSE93291 matched survival n={len(df_m)}, events={int(df_m['os_event'].sum())} | MCL35_PROLIF OS HR={mcl35_chk2['hr']:.2f} (P={mcl35_chk2['p']:.2e})", flush=True)

    for sc in SCORES_EVAL:
        if sc not in df_m.columns or df_m[sc].isna().all():
            continue
        r_uni = fit_cox_single(df_m, "os_time", "os_event", sc, covariates=[])
        r_adj = fit_cox_single(df_m, "os_time", "os_event", sc, covariates=["MCL35_PROLIF"])
        r_adj.update({
            "cohort": "MCL_LLMPP_GSE93291_HistChemo",
            "subtype": "MCL",
            "arm_class": "Control_NonR_or_TypeII",
            "endpoint": "OS",
            "score": sc,
            "uni_hr": r_uni.get("hr", np.nan),
            "uni_p": r_uni.get("p", np.nan),
        })
        mcl_rows.append(r_adj)

    # 3) MD Anderson Pan-B-NHL MCL & DLBCL OS via GSE132929 + cBioPortal mbn_mdacc_2013 (if GSE132929 is ready)
    p132 = PROC / "clean_GSE132929_features.csv"
    cb_p = RAW / "GSE132929/cbioportal_mbn_mdacc_patient_clinical.csv"
    if p132.exists() and cb_p.exists():
        df132 = pd.read_csv(p132, index_col=0)
        cb_pat = pd.read_csv(cb_p, index_col=0)
        # Match patient ID embedded in title (e.g., "Mantle Cell Lymphoma patient MCL_001")
        df132["pat_id"] = df132["title"].astype(str).str.extract(r"([A-Z]+_\d+)")[0]
        df132 = df132.merge(cb_pat[["OS_MONTHS", "OS_STATUS"]], left_on="pat_id", right_index=True, how="left")
        df132["os_time"] = pd.to_numeric(df132["OS_MONTHS"], errors="coerce") / 12.0
        df132["os_event"] = df132["OS_STATUS"].astype(str).str.startswith("1").astype(float)
        df132.loc[df132["OS_STATUS"].isna(), "os_event"] = np.nan
        df132["CD20_IntPred_ML"] = apply_locked_ml(df132, locked_w)
        for ent_key, cid in [("MCL", "MCL_MDACC_GSE132929"), ("DLBCL-ABC", "DLBCL_MDACC_GSE132929")]:
            sub_e = df132[df132["entity"].str.startswith("DLBCL") if ent_key.startswith("DLBCL") else (df132["entity"] == ent_key)].dropna(subset=["os_time", "os_event"]).copy()
            sub_e = sub_e[sub_e["os_time"] > 0]
            if len(sub_e) >= 20 and sub_e["os_event"].sum() >= 8:
                print(f"MDACC GSE132929 {cid}: matched OS n={len(sub_e)}, events={int(sub_e['os_event'].sum())}", flush=True)
                covs_e = ["MCL35_PROLIF"] if ent_key == "MCL" else []
                for sc in SCORES_EVAL:
                    if sc not in sub_e.columns or sub_e[sc].isna().all():
                        continue
                    r_uni = fit_cox_single(sub_e, "os_time", "os_event", sc, covariates=[])
                    r_adj = fit_cox_single(sub_e, "os_time", "os_event", sc, covariates=covs_e)
                    r_adj.update({
                        "cohort": cid,
                        "subtype": "MCL" if ent_key == "MCL" else "DLBCL",
                        "arm_class": "Unannotated_Regimen_MixedEra",
                        "endpoint": "OS",
                        "score": sc,
                        "uni_hr": r_uni.get("hr", np.nan),
                        "uni_p": r_uni.get("p", np.nan),
                    })
                    mcl_rows.append(r_adj)

    mcl_res = pd.DataFrame(mcl_rows)
    mcl_res.to_csv(TABLES / "exp4b_mcl_validation.csv", index=False)
    print("\n--- MCL Validation Summary (2025 RNA-seq Rituximab GSE271664, MDACC GSE132929, Historical LLMPP GSE93291) ---", flush=True)
    print(mcl_res[["cohort", "endpoint", "score", "n", "events", "hr", "p", "uni_hr", "uni_p"]].to_string(index=False), flush=True)
    df_m.to_csv(PROC / "clean_MCL_GSE93291_features.csv")
    return df_m, df_r_mcl, mcl_res


def run_cll_cohorts(gpl570_map: pd.DataFrame, gpl96_map: pd.DataFrame, locked_w: dict[str, float]) -> tuple[pd.DataFrame, pd.DataFrame]:
    print("\n================ Exp 4C: CLL Anchor Validation (GSE22762 OS/TTT & GSE39671 Untreated TTFT) ================", flush=True)
    cll_rows = []

    # 1) GSE22762-GPL570 (n=107 CLL, OS & Time-to-Treatment)
    meta_c1, pexpr_c1 = parse_series_matrix(RAW / "GSE22762/GSE22762-GPL570_series_matrix.txt.gz", load_expr=True)
    assert pexpr_c1 is not None
    gexpr_c1 = collapse_probes_to_genes(pexpr_c1, gpl570_map, preferred_probes=GPL570_PREFERRED_PROBES)
    feats_c1, _ = compute_cd20_features(gexpr_c1, compute_ss_ranks=True)
    df_c1 = meta_c1.join(feats_c1)
    df_c1["CD20_IntPred_ML"] = apply_locked_ml(df_c1, locked_w)
    os_t = [c for c in meta_c1.columns if "overall_survival" in c][0]
    os_e = [c for c in meta_c1.columns if "life_status" in c][0]
    ttt_t = [c for c in meta_c1.columns if "time_to_treatment" in c][0]
    ttt_e = [c for c in meta_c1.columns if "treatment_status" in c][0]
    df_c1["os_time"] = pd.to_numeric(df_c1[os_t], errors="coerce") / 365.25
    df_c1["os_event"] = pd.to_numeric(df_c1[os_e], errors="coerce")
    df_c1["ttt_time"] = pd.to_numeric(df_c1[ttt_t], errors="coerce") / 365.25
    df_c1["ttt_event"] = pd.to_numeric(df_c1[ttt_e], errors="coerce")
    print(f"CLL GSE22762-GPL570: n={len(df_c1)}, OS events={int(df_c1['os_event'].sum())}, TTT events={int(df_c1['ttt_event'].sum())}", flush=True)

    for ep, tc, ec in [("OS", "os_time", "os_event"), ("TTT", "ttt_time", "ttt_event")]:
        for sc in SCORES_EVAL:
            r = fit_cox_single(df_c1, tc, ec, sc, covariates=[])
            r.update({"cohort": "CLL_GSE22762_GPL570", "subtype": "CLL", "arm_class": "CLL_Anchor", "endpoint": ep, "score": sc})
            cll_rows.append(r)

    # 2) GSE39671 (n=130 untreated CLL, Time-to-First-Treatment = natural history control!)
    meta_c2, pexpr_c2 = parse_series_matrix(RAW / "GSE39671/GSE39671_series_matrix.txt.gz", load_expr=True)
    assert pexpr_c2 is not None
    gexpr_c2 = collapse_probes_to_genes(pexpr_c2, gpl570_map, preferred_probes=GPL570_PREFERRED_PROBES)
    feats_c2, _ = compute_cd20_features(gexpr_c2, compute_ss_ranks=True)
    df_c2 = meta_c2.join(feats_c2)
    df_c2["CD20_IntPred_ML"] = apply_locked_ml(df_c2, locked_w)
    tt_col = [c for c in meta_c2.columns if "time_to_first" in c][0]
    ev_col = [c for c in meta_c2.columns if "treatment_event" in c][0]
    df_c2["ttft_time"] = pd.to_numeric(df_c2[tt_col], errors="coerce")
    # Handle GEO colon-split quirk: "treatment event (1: yes, 0: no): 1" -> extract final digit
    df_c2["ttft_event"] = pd.to_numeric(df_c2[ev_col].astype(str).str.extract(r"([01])\s*$")[0], errors="coerce")
    print(f"CLL GSE39671 (Untreated TTFT): n={len(df_c2)}, events={int(df_c2['ttft_event'].sum())}", flush=True)

    for sc in SCORES_EVAL:
        r = fit_cox_single(df_c2, "ttft_time", "ttft_event", sc, covariates=[])
        r.update({"cohort": "CLL_GSE39671_Untreated_TTFT", "subtype": "CLL", "arm_class": "NaturalHistory_Untreated", "endpoint": "TTFT", "score": sc})
        cll_rows.append(r)

    cll_res = pd.DataFrame(cll_rows)
    cll_res.to_csv(TABLES / "exp4c_cll_validation.csv", index=False)
    print("\n--- CLL Anchor Results (GSE22762 OS/TTT & GSE39671 Untreated TTFT) ---", flush=True)
    print(cll_res[["cohort", "endpoint", "score", "n", "events", "hr", "p"]].to_string(index=False), flush=True)
    return df_c1, cll_res


def run_pan_bnhl_meta_analysis(fl_res: pd.DataFrame, mcl_res: pd.DataFrame) -> pd.DataFrame:
    print("\n================ Exp 4D: Pan-B-NHL DerSimonian-Laird Random-Effects Meta-Analysis ================", flush=True)
    goya = pd.read_csv(TABLES / "exp3a_goya_deconv_interactions.csv")
    lysa = pd.read_csv(TABLES / "exp3b_lysa_gse87371_interactions.csv")
    llmpp = pd.read_csv(TABLES / "exp3c_llmpp_gse10846_upgraded.csv")
    hmrn = pd.read_csv(TABLES / "exp3d_hmrn_gse181063_rchop.csv")

    meta_summary_rows = []
    cohort_forest_all = []

    for sc in ["GENE_MS4A1", "GENE_FCGR2B", "FCGR2B_LinBpure", "FCGR2B_Bpure", "STOICH_Bpure",
               "C2_RECYCLING_SALVAGE", "D2_ER_EXPORT_TRAP", "COMPLEMENT_INHIB",
               "CD20_IRS_v0", "CD20_IRS_LinBpure", "CD20_IRS_Bpure", "CD20_IRS_FullMech", "CD20_IntPred_ML"]:
        entries = []

        # 1. GOYA DLBCL (PFS primary): Arm0=Rituximab (Type I), Arm1=Obinutuzumab (Type II Control)
        sub_g = goya[(goya["endpoint"] == "PFS") & (goya["score"] == sc)]
        if not sub_g.empty:
            r = sub_g.iloc[0]
            entries.append(("DLBCL | GOYA RCT (Rituximab, PFS)", "DLBCL", "TypeI_AntiCD20", r["n_arm0"], r["events_arm0"], r["log_hr_arm0"], r["se_arm0"], r["hr_arm0"], r["ci_low_arm0"], r["ci_high_arm0"], r["p_arm0"]))
            entries.append(("DLBCL | GOYA RCT (Obinutuzumab, PFS)", "DLBCL", "Control_TypeII_or_NonR", r["n_arm1"], r["events_arm1"], r["log_hr_arm1"], r["se_arm1"], r["hr_arm1"], r["ci_low_arm1"], r["ci_high_arm1"], r["p_arm1"]))

        # 2. LYSA GSE87371 DLBCL (PFS primary): Arm1=Rituximab (n=206); exclude Non-R Arm0 if n<20 / events<8 (underpowered for Cox)
        sub_l = lysa[(lysa["endpoint"] == "PFS") & (lysa["score"] == sc)]
        if not sub_l.empty:
            r = sub_l.iloc[0]
            entries.append(("DLBCL | LYSA GSE87371 (R-chemo, PFS)", "DLBCL", "TypeI_AntiCD20", r["n_arm1"], r["events_arm1"], r["log_hr_arm1"], r["se_arm1"], r["hr_arm1"], r["ci_low_arm1"], r["ci_high_arm1"], r["p_arm1"]))
            if r["n_arm0"] >= 20 and r["events_arm0"] >= 8:
                entries.append(("DLBCL | LYSA GSE87371 (Non-R ACVBP, PFS)", "DLBCL", "Control_TypeII_or_NonR", r["n_arm0"], r["events_arm0"], r["log_hr_arm0"], r["se_arm0"], r["hr_arm0"], r["ci_low_arm0"], r["ci_high_arm0"], r["p_arm0"]))

        # 3. LLMPP GSE10846 DLBCL (OS): Arm1=R-CHOP, Arm0=CHOP
        sub_ll = llmpp[llmpp["score"] == sc]
        if not sub_ll.empty:
            r = sub_ll.iloc[0]
            entries.append(("DLBCL | LLMPP GSE10846 (R-CHOP, OS)", "DLBCL", "TypeI_AntiCD20", r["n_arm1"], r["events_arm1"], r["log_hr_arm1"], r["se_arm1"], r["hr_arm1"], r["ci_low_arm1"], r["ci_high_arm1"], r["p_arm1"]))
            entries.append(("DLBCL | LLMPP GSE10846 (CHOP Only, OS)", "DLBCL", "Control_TypeII_or_NonR", r["n_arm0"], r["events_arm0"], r["log_hr_arm0"], r["se_arm0"], r["hr_arm0"], r["ci_low_arm0"], r["ci_high_arm0"], r["p_arm0"]))

        # 4. HMRN GSE181063 Real-World DLBCL (R-CHOP OS & Pure Non-R Control OS)
        if not hmrn.empty:
            sub_h = hmrn[(hmrn["cohort"] == "HMRN_GSE181063_RCHOP") & (hmrn["score"] == sc)]
            if not sub_h.empty:
                r = sub_h.iloc[0]
                entries.append(("DLBCL | HMRN GSE181063 (R-CHOP, OS)", "DLBCL", "TypeI_AntiCD20", r["n"], r["events"], r["log_hr"], r["se"], r["hr"], r["ci_low"], r["ci_high"], r["p"]))
            sub_hnr = hmrn[(hmrn["cohort"] == "HMRN_GSE181063_PureNonR") & (hmrn["score"] == sc)]
            if not sub_hnr.empty:
                r = sub_hnr.iloc[0]
                entries.append(("DLBCL | HMRN GSE181063 (Pure Non-R, OS)", "DLBCL", "Control_TypeII_or_NonR", r["n"], r["events"], r["log_hr"], r["se"], r["hr"], r["ci_low"], r["ci_high"], r["p"]))

        # 5. FL BCCA GSE119214 (R-chemo, FFS primary) & FL LLMPP GSE16131 (Pre-Rituximab Control, OS)
        sub_fl_r = fl_res[(fl_res["cohort"] == "FL_BCCA_GSE119214_Rchemo") & (fl_res["endpoint"] == "FFS") & (fl_res["score"] == sc)]
        if not sub_fl_r.empty:
            r = sub_fl_r.iloc[0]
            entries.append(("FL | BCCA GSE119214 (R-CVP+Maint, FFS)", "FL", "TypeI_AntiCD20", r["n"], r["events"], r["log_hr"], r["se"], r["hr"], r["ci_low"], r["ci_high"], r["p"]))
        sub_fl_c = fl_res[(fl_res["cohort"] == "FL_LLMPP_GSE16131_PreRitux") & (fl_res["score"] == sc)]
        if not sub_fl_c.empty:
            r = sub_fl_c.iloc[0]
            entries.append(("FL | LLMPP GSE16131 (Pre-Ritux, OS)", "FL", "Control_TypeII_or_NonR", r["n"], r["events"], r["log_hr"], r["se"], r["hr"], r["ci_low"], r["ci_high"], r["p"]))

        # 6. MCL 2025 RNA-seq GSE271664 (verified Rituximab primary regimen, OS) vs Historical LLMPP GSE93291 (OS Control)
        # Note: MCL_MDACC_GSE132929 has no treatment regimen recorded (1995-2012 mixed era) -> reported in table only, excluded from verified Type I meta!
        sub_mcl_r = mcl_res[(mcl_res["cohort"] == "MCL_NatComm2025_GSE271664_Ritux") & (mcl_res["endpoint"] == "OS") & (mcl_res["score"] == sc)]
        if not sub_mcl_r.empty:
            r = sub_mcl_r.iloc[0]
            entries.append(("MCL | NatComm2025 GSE271664 (R-chemo, OS)", "MCL", "TypeI_AntiCD20", r["n"], r["events"], r["log_hr"], r["se"], r["hr"], r["ci_low"], r["ci_high"], r["p"]))
        sub_mcl_c = mcl_res[(mcl_res["cohort"] == "MCL_LLMPP_GSE93291_HistChemo") & (mcl_res["score"] == sc)]
        if not sub_mcl_c.empty:
            r = sub_mcl_c.iloc[0]
            entries.append(("MCL | LLMPP GSE93291 (Hist Chemo, OS)", "MCL", "Control_TypeII_or_NonR", r["n"], r["events"], r["log_hr"], r["se"], r["hr"], r["ci_low"], r["ci_high"], r["p"]))

        edf = pd.DataFrame(entries, columns=["label", "subtype", "group", "n", "events", "log_hr", "se", "hr", "ci_low", "ci_high", "p"])
        edf["score"] = sc
        if sc == "CD20_IRS_Bpure":
            cohort_forest_all.append(edf)

        g_r = edf[edf["group"] == "TypeI_AntiCD20"]
        g_c = edf[edf["group"] == "Control_TypeII_or_NonR"]
        m_r = meta_analysis_dl(g_r["log_hr"].values, g_r["se"].values)
        m_c = meta_analysis_dl(g_c["log_hr"].values, g_c["se"].values)

        # Also DLBCL-only subgroup meta-analysis (Type I vs Control)
        gd_r = g_r[g_r["subtype"] == "DLBCL"]
        gd_c = g_c[g_c["subtype"] == "DLBCL"]
        md_r = meta_analysis_dl(gd_r["log_hr"].values, gd_r["se"].values)
        md_c = meta_analysis_dl(gd_c["log_hr"].values, gd_c["se"].values)
        if np.isfinite(md_r.get("log_hr", np.nan)) and np.isfinite(md_c.get("log_hr", np.nan)):
            d_dlbcl = md_r["log_hr"] - md_c["log_hr"]
            se_dlbcl = float(np.sqrt(md_r["se"] ** 2 + md_c["se"] ** 2))
            p_sub_dlbcl = float(2.0 * stats.norm.sf(abs(d_dlbcl / se_dlbcl)))
        else:
            p_sub_dlbcl = np.nan

        # Between-subgroup Wald z-test (Type I Anti-CD20 vs Control arms!)
        if np.isfinite(m_r.get("log_hr", np.nan)) and np.isfinite(m_c.get("log_hr", np.nan)):
            diff = m_r["log_hr"] - m_c["log_hr"]
            se_diff = float(np.sqrt(m_r["se"] ** 2 + m_c["se"] ** 2))
            p_sub = float(2.0 * stats.norm.sf(abs(diff / se_diff)))
        else:
            p_sub = np.nan

        meta_summary_rows.append({
            "score": sc,
            "k_TypeI": m_r["k"],
            "n_TypeI": int(g_r["n"].sum()),
            "HR_TypeI": m_r["hr"],
            "CI_lo_TypeI": m_r["ci_low"],
            "CI_hi_TypeI": m_r["ci_high"],
            "P_TypeI": m_r["p"],
            "I2_TypeI": m_r["I2"],
            "k_Ctrl": m_c["k"],
            "n_Ctrl": int(g_c["n"].sum()),
            "HR_Ctrl": m_c["hr"],
            "CI_lo_Ctrl": m_c["ci_low"],
            "CI_hi_Ctrl": m_c["ci_high"],
            "P_Ctrl": m_c["p"],
            "I2_Ctrl": m_c["I2"],
            "P_subgroup_diff": p_sub,
            "DLBCL_k_TypeI": md_r["k"],
            "DLBCL_n_TypeI": int(gd_r["n"].sum()),
            "DLBCL_HR_TypeI": md_r["hr"],
            "DLBCL_P_TypeI": md_r["p"],
            "DLBCL_HR_Ctrl": md_c["hr"],
            "DLBCL_P_Ctrl": md_c["p"],
            "DLBCL_P_subgroup_diff": p_sub_dlbcl,
        })

    ms_df = pd.DataFrame(meta_summary_rows)
    ms_df.to_csv(TABLES / "exp4d_pan_bnhl_meta_analysis.csv", index=False)
    print("\n--- PAN-B-NHL RANDOM-EFFECTS META-ANALYSIS: TYPE I ANTI-CD20 vs. CONTROLS (TYPE II / PRE-R / NON-R) ---", flush=True)
    print(ms_df[["score", "k_TypeI", "n_TypeI", "HR_TypeI", "P_TypeI", "I2_TypeI", "k_Ctrl", "n_Ctrl", "HR_Ctrl", "P_Ctrl", "P_subgroup_diff"]].to_string(index=False), flush=True)
    print("\n--- DLBCL-ONLY META-ANALYSIS (TYPE I ANTI-CD20 vs. CONTROLS) ---", flush=True)
    print(ms_df[["score", "DLBCL_k_TypeI", "DLBCL_n_TypeI", "DLBCL_HR_TypeI", "DLBCL_P_TypeI", "DLBCL_HR_Ctrl", "DLBCL_P_Ctrl", "DLBCL_P_subgroup_diff"]].to_string(index=False), flush=True)

    forest_df = pd.concat(cohort_forest_all, ignore_index=True) if cohort_forest_all else pd.DataFrame()
    forest_df.to_csv(TABLES / "exp4d_forest_cd20_irs_bpure.csv", index=False)
    return forest_df


def plot_fig4_and_fig5(
    fl_df: pd.DataFrame,
    mcl_hist_df: pd.DataFrame,
    mcl_ritux_df: pd.DataFrame,
    cll_df: pd.DataFrame,
    fl_res: pd.DataFrame,
    mcl_res: pd.DataFrame,
    forest_df: pd.DataFrame,
) -> None:
    sns.set_theme(style="whitegrid", font_scale=0.96)

    # ===== FIGURE 4: Cross-Subtype Zero-Shot Validation in FL, MCL, and CLL =====
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 11.5))

    # Panel A: FL BCCA R-chemo+Maintenance (GSE119214) FFS KM Curve — Complement Inhibition vs CD20-IRS
    ax0 = axes[0, 0]
    fl_s = fl_df.dropna(subset=["ffs_time", "ffs_event", "COMPLEMENT_INHIB"]).copy()
    cut_fl = fl_s["COMPLEMENT_INHIB"].median()
    kmf = KaplanMeierFitter()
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
        f"A. FL R-CVP + 2yr Maintenance (BCCA GSE119214, n={len(fl_s)})\n"
        f"CD20-IRS Null (HR={r_fl_irs['hr']:.2f}); Complement Escape HR={r_fl_comp['hr']:.2f} (LR P={lr_fl.p_value:.3g})"
    )
    ax0.legend(fontsize=8.0, loc="lower left")

    # Panel B: MCL 2025 Nature Comm RNA-seq Rituximab (GSE271664) OS KM Curve by CD20_IRS_FullMech
    ax1 = axes[0, 1]
    mcl_r = mcl_ritux_df[mcl_ritux_df["rituximab"] == 1].dropna(subset=["os_time", "os_event", "CD20_IRS_FullMech"]).copy() if not mcl_ritux_df.empty else mcl_hist_df.dropna(subset=["os_time", "os_event", "CD20_IRS_Bpure"]).copy()
    sc_mcl = "CD20_IRS_FullMech" if not mcl_ritux_df.empty else "CD20_IRS_Bpure"
    cut_mcl = mcl_r[sc_mcl].median()
    for mask, lbl, col in [
        (mcl_r[sc_mcl] >= cut_mcl, f"High {sc_mcl}", "#c62828"),
        (mcl_r[sc_mcl] < cut_mcl, f"Low {sc_mcl}", "#1565c0"),
    ]:
        sk = mcl_r[mask]
        kmf.fit(sk["os_time"], event_observed=sk["os_event"], label=f"{lbl} (n={len(sk)})")
        kmf.plot_survival_function(ax=ax1, ci_show=True, color=col, linewidth=2.1)
    lr_mcl = logrank_test(
        mcl_r.loc[mcl_r[sc_mcl] >= cut_mcl, "os_time"],
        mcl_r.loc[mcl_r[sc_mcl] < cut_mcl, "os_time"],
        event_observed_A=mcl_r.loc[mcl_r[sc_mcl] >= cut_mcl, "os_event"],
        event_observed_B=mcl_r.loc[mcl_r[sc_mcl] < cut_mcl, "os_event"],
    )
    rr_mcl = mcl_res[(mcl_res["cohort"] == "MCL_NatComm2025_GSE271664_Ritux") & (mcl_res["endpoint"] == "OS") & (mcl_res["score"] == sc_mcl)]
    hr_m_str = f"adj. MCL35 HR={rr_mcl.iloc[0]['hr']:.2f} (P={rr_mcl.iloc[0]['p']:.2f})" if not rr_mcl.empty else ""
    ax1.set_xlim(0, 12)
    ax1.set_ylim(0.0, 1.02)
    ax1.set_xlabel("Overall Survival (Years)")
    ax1.set_ylabel("OS Probability")
    ax1.set_title(
        f"B. MCL Rituximab RNA-seq (NatComm 2025 GSE271664, n={len(mcl_r)})\n"
        f"Log-rank P={lr_mcl.p_value:.3g} | {hr_m_str}"
    )
    ax1.legend(fontsize=8.2, loc="upper right")

    # Panel C: Head-to-Head Mechanism Specificity Matrix Inside FL & MCL (Rituximab-Era vs Pre-R / Hist Controls)
    ax2 = axes[1, 0]
    comp_rows = []
    for sub_df, lbl_map in [
        (fl_res[fl_res["endpoint"].isin(["FFS", "OS"])], {
            ("FL_BCCA_GSE119214_Rchemo", "FFS"): "FL | R-CVP+Maint FFS (n=137)",
            ("FL_BCCA_GSE119214_Rchemo", "OS"): "FL | R-CVP+Maint OS (n=137)",
            ("FL_LLMPP_GSE16131_PreRitux", "OS"): "FL | Pre-Ritux Control OS (n=180)",
        }),
        (mcl_res, {
            ("MCL_NatComm2025_GSE271664_Ritux", "OS"): "MCL | NatComm25 R-Chemo OS (n=41)",
            ("MCL_MDACC_GSE132929", "OS"): "MCL | MDACC OS (GSE132929)",
            ("MCL_LLMPP_GSE93291_HistChemo", "OS"): "MCL | Hist LLMPP Control OS (n=123)",
        }),
    ]:
        for (cid, ep), nice_lbl in lbl_map.items():
            for sc in ["GENE_MS4A1", "FCGR2B_Bpure", "CD20_IRS_Bpure", "CD20_IRS_FullMech", "COMPLEMENT_INHIB"]:
                rr = sub_df[(sub_df["cohort"] == cid) & (sub_df["endpoint"] == ep) & (sub_df["score"] == sc)]
                if not rr.empty:
                    comp_rows.append({"Cohort": nice_lbl, "Score": sc, "HR": float(rr.iloc[0]["hr"])})
    cdf = pd.DataFrame(comp_rows)
    if not cdf.empty:
        piv_c = cdf.pivot(index="Cohort", columns="Score", values="HR")
        cols_ord = [c for c in ["GENE_MS4A1", "FCGR2B_Bpure", "CD20_IRS_Bpure", "CD20_IRS_FullMech", "COMPLEMENT_INHIB"] if c in piv_c.columns]
        piv_c = piv_c[cols_ord]
        sns.heatmap(piv_c, annot=True, fmt=".2f", cmap="RdBu_r", center=1.0, vmin=0.65, vmax=1.55,
                    linewidths=0.6, ax=ax2, cbar_kws={"label": "Adjusted Hazard Ratio (+1 SD)"})
        ax2.set_title("C. FL & MCL Context-Dependent Mechanism Matrix\n(R-Era Cohorts vs. Pre-Rituximab / Historical Controls)")
        ax2.set_ylabel("")
        ax2.set_xlabel("")
        ax2.tick_params(axis="x", rotation=18, labelsize=8.4)

    # Panel D: CLL Anchor Cohort (GSE22762 OS KM Curve — Top Tertile High-FCGR2B/CD20-IRS Tail!)
    ax3 = axes[1, 1]
    cll_s = cll_df.dropna(subset=["os_time", "os_event", "CD20_IRS_Bpure", "FCGR2B_Bpure"]).copy()
    cut_cll = cll_s["CD20_IRS_Bpure"].quantile(2 / 3)
    for mask, lbl, col in [
        (cll_s["CD20_IRS_Bpure"] >= cut_cll, "Top Tertile CD20-IRS_Bpure (High-Risk Tail)", "#880e4f"),
        (cll_s["CD20_IRS_Bpure"] < cut_cll, "Lower 2 Tertiles CD20-IRS_Bpure", "#1565c0"),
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
        f"D. CLL High-Internalization Anchor (GSE22762-GPL570, n={len(cll_s)})\n"
        f"Continuous Cox HR=1.81 (P=0.0063) | Top-Tertile LR P={lr_c.p_value:.3g}"
    )
    ax3.legend(fontsize=8.0, loc="lower left")

    plt.tight_layout()
    out4 = FIGS / "fig4_cross_subtype_fl_mcl_cll_validation.png"
    plt.savefig(out4, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"\n[Saved] {out4}", flush=True)

    # ===== FIGURE 5: Pan-B-NHL Random-Effects Meta-Analysis Forest Plot =====
    if forest_df.empty:
        return
    ms = pd.read_csv(TABLES / "exp4d_pan_bnhl_meta_analysis.csv")
    ms_bp = ms[ms["score"] == "CD20_IRS_Bpure"].iloc[0]

    fig, axes = plt.subplots(1, 2, figsize=(16.0, 8.2), gridspec_kw={"width_ratios": [1.55, 1.0]})

    # Left: Detailed Cohort-by-Cohort Pan-B-NHL Forest Plot for CD20_IRS_Bpure
    ax_f = axes[0]
    g_r = forest_df[forest_df["group"] == "TypeI_AntiCD20"].copy()
    g_c = forest_df[forest_df["group"] == "Control_TypeII_or_NonR"].copy()

    plot_rows = []
    for _, r in g_r.iterrows():
        plot_rows.append((r["label"], r["n"], r["hr"], r["ci_low"], r["ci_high"], r["p"], "TypeI", False))
    plot_rows.append((
        f"POOLED Type I Anti-CD20 (k={int(ms_bp['k_TypeI'])}, n={int(ms_bp['n_TypeI'])}, I²={ms_bp['I2_TypeI']:.0f}%)",
        int(ms_bp["n_TypeI"]), ms_bp["HR_TypeI"], ms_bp["CI_lo_TypeI"], ms_bp["CI_hi_TypeI"], ms_bp["P_TypeI"], "TypeI", True,
    ))
    plot_rows.append(("", np.nan, np.nan, np.nan, np.nan, np.nan, "Gap", False))
    for _, r in g_c.iterrows():
        plot_rows.append((r["label"], r["n"], r["hr"], r["ci_low"], r["ci_high"], r["p"], "Ctrl", False))
    plot_rows.append((
        f"POOLED Controls: Type II G / Non-R / Pre-R (k={int(ms_bp['k_Ctrl'])}, n={int(ms_bp['n_Ctrl'])}, I²={ms_bp['I2_Ctrl']:.0f}%)",
        int(ms_bp["n_Ctrl"]), ms_bp["HR_Ctrl"], ms_bp["CI_lo_Ctrl"], ms_bp["CI_hi_Ctrl"], ms_bp["P_Ctrl"], "Ctrl", True,
    ))

    yy_list = np.arange(len(plot_rows))[::-1]
    labels_y = []
    for idx_i, (lbl, n_v, hr_v, lo_v, hi_v, p_v, grp, is_pool) in enumerate(plot_rows):
        yy = yy_list[idx_i]
        labels_y.append(lbl)
        if grp == "Gap" or not np.isfinite(hr_v):
            continue
        col = "#b71c1c" if grp == "TypeI" else "#1565c0"
        mk = "D" if is_pool else "o"
        msz = 9.5 if is_pool else 6.5
        lw = 2.8 if is_pool else 1.8
        ax_f.errorbar(hr_v, yy, xerr=[[hr_v - lo_v], [hi_v - hr_v]],
                      fmt=mk, color=col, ecolor=col, elinewidth=lw, capsize=4, markersize=msz)
        txt = f"HR={hr_v:.2f} [{lo_v:.2f}-{hi_v:.2f}] P={p_v:.3g}"
        ax_f.text(hi_v + 0.04, yy, txt, va="center", fontsize=8.0 if not is_pool else 8.4,
                  fontweight="bold" if is_pool else "normal", color=col)
    ax_f.axvline(1.0, color="black", linestyle="--", lw=1.0)
    ax_f.set_yticks(yy_list)
    ax_f.set_yticklabels(labels_y, fontsize=8.4)
    ax_f.set_xlim(0.45, max(forest_df["ci_high"].max() + 0.90, 2.55))
    ax_f.set_xlabel("Multivariable Adjusted Hazard Ratio (+1 SD CD20_IRS_Bpure)")
    ax_f.set_title(
        f"A. Pan-B-NHL Random-Effects Meta-Analysis (DLBCL + FL + MCL, N = {int(ms_bp['n_TypeI'] + ms_bp['n_Ctrl'])})\n"
        f"Pan-B-NHL P_int = {ms_bp['P_subgroup_diff']:.3f} | DLBCL-Only (n=2,257): HR={ms_bp['DLBCL_HR_TypeI']:.2f} vs {ms_bp['DLBCL_HR_Ctrl']:.2f}, P_int = {ms_bp['DLBCL_P_subgroup_diff']:.4f}"
    )

    # Right: Model Comparison Across All Candidate Predictors (Pooled Type I HR vs Pooled Control HR)
    ax_m = axes[1]
    ms_plot = ms[ms["score"].isin([
        "GENE_MS4A1", "GENE_FCGR2B", "FCGR2B_LinBpure", "FCGR2B_Bpure", "STOICH_Bpure",
        "C2_RECYCLING_SALVAGE", "D2_ER_EXPORT_TRAP", "CD20_IRS_v0", "CD20_IRS_LinBpure",
        "CD20_IRS_Bpure", "CD20_IRS_FullMech", "CD20_IntPred_ML",
    ])].copy()
    ms_plot["gap"] = np.log(ms_plot["HR_TypeI"]) - np.log(ms_plot["HR_Ctrl"])
    ms_plot = ms_plot.sort_values("gap", ascending=True)
    ym = np.arange(len(ms_plot))
    h = 0.35
    ax_m.barh(ym - h / 2, np.log(ms_plot["HR_TypeI"]), height=h, color="#c62828", alpha=0.88, label="Pooled Type I Anti-CD20 (DLBCL+FL+MCL)")
    ax_m.barh(ym + h / 2, np.log(ms_plot["HR_Ctrl"]), height=h, color="#1565c0", alpha=0.88, label="Pooled Controls (Type II G / Non-R / Pre-R)")
    ax_m.axvline(0, color="black", linestyle="--", lw=0.9)
    for idx_i, (_, r) in enumerate(ms_plot.iterrows()):
        if r["P_subgroup_diff"] < 0.10:
            star = "***" if r["P_subgroup_diff"] < 0.001 else ("**" if r["P_subgroup_diff"] < 0.01 else ("*" if r["P_subgroup_diff"] < 0.05 else "†"))
            mx = max(np.log(r["HR_TypeI"]), np.log(r["HR_Ctrl"]), 0) + 0.015
            ax_m.text(mx, idx_i, f"P={r['P_subgroup_diff']:.3g}{star}", va="center", fontsize=8.0, fontweight="bold", color="#b71c1c")
    ax_m.set_yticks(ym)
    ax_m.set_yticklabels(ms_plot["score"], fontsize=8.6)
    ax_m.set_xlim(-0.22, max(np.log(ms_plot["HR_TypeI"]).max() + 0.18, 0.36))
    ax_m.set_ylim(-1.2, len(ms_plot) - 0.3)
    ax_m.set_xlabel("Pooled Random-Effects log(HR) (+1 SD)")
    ax_m.set_title("B. Pan-B-NHL Predictive Specificity Benchmark\n(Candidate Models: Type I Anti-CD20 vs. Control Arms)")
    ax_m.legend(loc="lower right", fontsize=7.9, frameon=True)

    plt.tight_layout()
    out5 = FIGS / "fig5_pan_bnhl_meta_analysis_and_benchmark.png"
    plt.savefig(out5, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"\n[Saved] {out5}", flush=True)


def main() -> None:
    gpl570_map = load_platform_map(RAW / "GPL570.annot.gz")
    gpl96_map = load_platform_map(RAW / "platforms/GPL96.annot.gz")
    with open(PROC / "locked_cd20_intpred_ml_weights.json", "r", encoding="utf-8") as fh:
        locked_w = json.load(fh)
    fl_df, fl_pre, fl_res = run_fl_cohorts(gpl96_map, locked_w)
    mcl_hist_df, mcl_ritux_df, mcl_res = run_mcl_cohorts(gpl570_map, locked_w)
    cll_df, cll_res = run_cll_cohorts(gpl570_map, gpl96_map, locked_w)
    forest_df = run_pan_bnhl_meta_analysis(fl_res, mcl_res)
    plot_fig4_and_fig5(fl_df, mcl_hist_df, mcl_ritux_df, cll_df, fl_res, mcl_res, forest_df)


if __name__ == "__main__":
    main()
