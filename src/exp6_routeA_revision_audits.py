"""
Experiment 6: Route-A Peer-Review Revision Audits & Sensitivity Analyses
Addresses every statistical, methodological, and reporting check required for top hematology journals
(Blood Advances / Haematologica / Blood Cancer Journal):
  6A. Four-Quadrant Multivariable Cox (Q2/Q3/Q4 vs Q1) & Clinical/Purity Covariate Audit
      across GOYA-R, GOYA-G, LYSA-R, HMRN-R, and HMRN-PureNonR (resolves Q4 vs Q2 pattern).
  6B. GOYA Precision Allocation (ARR & NNT) with exact Greenwood 95% CIs, 2,000-bootstrap 95% CIs,
      within-stratum log-rank P, unadjusted & IPI+COO-adjusted G-vs-R HRs, and Quadrant interactions.
  6C. Complete Sensitivity Meta-Analyses (adding CD20_IRS_SingleSample & STOICH_RAW;
      DLBCL PFS-only vs OS-only; Pan-B-NHL Primary vs Strict-PFS-Preferred using MCL PFS).
  6D. Full Transparent Exp 1B Deconvolution Benchmark Summary (including NNLS FCGR2B_Bpure).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.statistics import logrank_test
from scipy import stats

WS = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WS / "src"))

from cd20_gene_modules import ILLUMINA_PREFERRED_PROBES
from cd20_modeling_utils import (
    collapse_probes_to_genes,
    compute_cd20_features,
    fit_cox_single,
    load_platform_map,
    meta_analysis_dl,
    parse_series_matrix,
    zscore_series,
)

RAW = WS / "data" / "raw"
PROC = WS / "data" / "processed"
TABLES = WS / "results" / "tables"


def assign_quads(df: pd.DataFrame, fc_col: str = "FCGR2B_Bpure", ms_col: str = "GENE_MS4A1") -> pd.Series:
    fc_hi = df[fc_col] >= df[fc_col].median()
    ms_hi = df[ms_col] >= df[ms_col].median()
    q = np.full(len(df), "Q1", dtype=object)
    q[(fc_hi) & (ms_hi)] = "Q2"
    q[(~fc_hi) & (~ms_hi)] = "Q3"
    q[(fc_hi) & (~ms_hi)] = "Q4"
    return pd.Series(q, index=df.index)


def fast_km_at_horizon(times: np.ndarray, events: np.ndarray, horizon: float) -> float:
    """Exact Kaplan-Meier S(horizon) in pure NumPy (100x faster than lifelines inside bootstrap)."""
    order = np.argsort(times, kind="mergesort")
    t = times[order]
    e = events[order]
    # Event times <= horizon
    mask_ev = (e == 1) & (t <= horizon)
    if not np.any(mask_ev):
        return 1.0
    ev_times = np.unique(t[mask_ev])
    surv = 1.0
    n = len(t)
    for et in ev_times:
        at_risk = n - int(np.searchsorted(t, et, side="left"))
        d = int(np.sum((t == et) & (e == 1)))
        if at_risk > 0:
            surv *= 1.0 - d / at_risk
    return float(surv)


def km_horizon_with_ci(df: pd.DataFrame, tcol: str, ecol: str, horizon: float, tdiv: float = 1.0) -> tuple[float, float, float, float, int]:
    """Return (S(t), se_greenwood, ci_lo, ci_hi, n) at horizon years."""
    sub = df[[tcol, ecol]].dropna().copy()
    sub = sub[sub[tcol] > 0]
    if len(sub) < 10:
        return np.nan, np.nan, np.nan, np.nan, len(sub)
    t_yr = sub[tcol].values / tdiv
    ev = sub[ecol].values
    kmf = KaplanMeierFitter()
    kmf.fit(t_yr, event_observed=ev)
    s_t = float(kmf.predict(horizon))
    ci_df = kmf.confidence_interval_survival_function_
    # Locate last timeline point <= horizon
    idx_le = ci_df.index[ci_df.index <= horizon]
    if len(idx_le) > 0:
        t_last = idx_le[-1]
        lo = float(ci_df.loc[t_last].iloc[0])
        hi = float(ci_df.loc[t_last].iloc[1])
        # Greenwood variance from event_table
        et = kmf.event_table.loc[:t_last]
        denom = et["at_risk"] * (et["at_risk"] - et["observed"])
        valid = denom > 0
        gw_sum = float((et.loc[valid, "observed"] / denom[valid]).sum())
        se = s_t * np.sqrt(gw_sum) if s_t > 0 else 0.0
    else:
        lo, hi, se = s_t, s_t, 0.0
    return s_t, se, lo, hi, len(sub)


def load_hmrn_both_arms() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load both HMRN R-CHOP and Pure Non-R DLBCL arms consistently."""
    rchop = pd.read_csv(PROC / "clean_HMRN_GSE181063_features.csv", index_col=0)
    ppath = RAW / "platforms/GPL14951.annot.gz"
    if not ppath.exists():
        ppath = RAW / "platforms/GPL10558.annot.gz"
    gpl = load_platform_map(ppath)
    meta, pexpr = parse_series_matrix(RAW / "GSE181063/GSE181063_series_matrix.txt.gz", load_expr=True)
    assert pexpr is not None
    gexpr = collapse_probes_to_genes(pexpr, gpl, preferred_probes=ILLUMINA_PREFERRED_PROBES)
    meta["os_time"] = pd.to_numeric(meta.get("os_followup_y"), errors="coerce")
    meta["os_event"] = pd.to_numeric(meta.get("os_status"), errors="coerce")
    meta["ipi_num"] = pd.to_numeric(meta.get("ipi_score"), errors="coerce")
    meta["age_num"] = pd.to_numeric(meta.get("age_at_diagnosis"), errors="coerce")
    reg = meta.get("firstline_regimen", pd.Series("", index=meta.index)).fillna("").astype(str).str.strip().str.upper()
    meta["is_rchop"] = reg.str.contains("CHOP-R|R-CHOP|RCHOP|RITUX|CVP-R|DHAP-R") & (~reg.str.contains(r"\(\+/-R\)"))
    meta["is_pure_non_r"] = (
        (~meta["is_rchop"])
        & (~reg.str.contains(r"RITUX|CHOP-R|CVP-R|DHAP-R|\(\+/-R\)|-R\b|\bR-"))
        & (~reg.isin(["", "NA", "NONE", "UNKNOWN", "NAN"]))
    )
    diag = meta.get("diagnostic_group", pd.Series("DLBCL", index=meta.index)).astype(str).str.upper()
    keep = (diag == "DLBCL") & meta["os_time"].notna() & (meta["os_time"] > 0) & meta["os_event"].notna()
    meta = meta[keep].copy()
    gexpr = gexpr[meta.index]
    feats, _ = compute_cd20_features(gexpr, compute_ss_ranks=True)
    df = meta.join(feats)
    df["ipi_fill"] = df["ipi_num"].fillna(df["ipi_num"].median())
    pred_c = df.get("pred_combine", pd.Series("", index=df.index)).astype(str).str.upper()
    df["coo_abc"] = (pred_c == "ABC").astype(float)
    df["coo_mhg"] = (pred_c == "MHG").astype(float)
    # Match exp3d exact PureNonR definition (require non-missing os_time > 0 & os_event & valid regimen)
    r_arm = df[df["is_rchop"]].copy()
    nr_arm = df[df["is_pure_non_r"]].copy()
    # Check if exp3d excluded any additional rows (e.g. non-finite FCGR2B_Bpure)
    print(f"  [Audit] HMRN is_pure_non_r={len(nr_arm)}, non-null firstline_regimen={nr_arm['firstline_regimen'].value_counts().head(8).to_dict()}", flush=True)
    return r_arm, nr_arm


def run_6a_four_quadrant_audit(goya: pd.DataFrame, lysa: pd.DataFrame, hmrn_r: pd.DataFrame, hmrn_nr: pd.DataFrame) -> None:
    print("\n================ Exp 6A: Four-Quadrant Multivariable Cox & Covariate Audit ================", flush=True)
    cohorts = [
        ("GOYA-R (PFS)", goya[goya["ga101"] == 0].copy(), "pfs_time", "pfs_event", 3.0, 365.25, ["ipi_fill", "coo_abc"]),
        ("GOYA-G (PFS)", goya[goya["ga101"] == 1].copy(), "pfs_time", "pfs_event", 3.0, 365.25, ["ipi_fill", "coo_abc"]),
        ("GOYA-R (OS)", goya[goya["ga101"] == 0].copy(), "os_time", "os_event", 3.0, 365.25, ["ipi_fill", "coo_abc"]),
        ("GOYA-G (OS)", goya[goya["ga101"] == 1].copy(), "os_time", "os_event", 3.0, 365.25, ["ipi_fill", "coo_abc"]),
        ("LYSA-R (PFS)", lysa[lysa["rituximab"] == 1].copy(), "pfs_time", "pfs_event", 3.0, 1.0, ["ipi_fill", "coo_abc"]),
        ("LYSA-R (OS)", lysa[lysa["rituximab"] == 1].copy(), "os_time", "os_event", 3.0, 1.0, ["ipi_fill", "coo_abc"]),
        ("HMRN-R (OS)", hmrn_r.copy(), "os_time", "os_event", 3.0, 1.0, ["ipi_fill", "coo_abc", "coo_mhg"]),
        ("HMRN-PureNonR (OS)", hmrn_nr.copy(), "os_time", "os_event", 3.0, 1.0, ["ipi_fill", "coo_abc", "coo_mhg"]),
    ]

    cox_rows = []
    cov_rows = []

    for cname, df_c, tcol, ecol, horizon, tdiv, covs in cohorts:
        if "LYSA" in cname and df_c[tcol].median() > 25:
            tdiv = 12.0
        sub = df_c.dropna(subset=[tcol, ecol, "FCGR2B_Bpure", "GENE_MS4A1"]).copy()
        sub = sub[sub[tcol] > 0].copy()
        sub["quad"] = assign_quads(sub)

        # Covariate audit (once per arm)
        if cname in {"GOYA-R (PFS)", "GOYA-G (PFS)", "LYSA-R (PFS)", "HMRN-R (OS)", "HMRN-PureNonR (OS)"}:
            for q in ["Q1", "Q2", "Q3", "Q4"]:
                sq = sub[sub["quad"] == q]
                s3, se3, lo3, hi3, nq = km_horizon_with_ci(sq, tcol, ecol, horizon, tdiv)
                cov_rows.append({
                    "cohort": cname,
                    "quad": q,
                    "n": nq,
                    "events": int(sq[ecol].sum()),
                    "surv_3yr_pct": round(100 * s3, 1),
                    "surv_3yr_lo": round(100 * lo3, 1),
                    "surv_3yr_hi": round(100 * hi3, 1),
                    "mean_IPI": round(float(sq["ipi_fill"].mean()), 2) if "ipi_fill" in sq else np.nan,
                    "pct_ABC": round(100 * float(sq["coo_abc"].mean()), 1) if "coo_abc" in sq else np.nan,
                    "pct_MHG": round(100 * float(sq["coo_mhg"].mean()), 1) if "coo_mhg" in sq else np.nan,
                    "mean_EST_B_PURITY": round(float(sq["EST_B_PURITY"].mean()), 3) if "EST_B_PURITY" in sq else np.nan,
                    "mean_TME_B_LINEAGE": round(float(sq["TME_B_LINEAGE"].mean()), 2) if "TME_B_LINEAGE" in sq else np.nan,
                    "mean_TME_MYELOID": round(float(sq["TME_MYELOID"].mean()), 2) if "TME_MYELOID" in sq else np.nan,
                    "mean_TME_T_CELL": round(float(sq["TME_T_CELL"].mean()), 2) if "TME_T_CELL" in sq else np.nan,
                    "mean_CD20_IRS_Bpure": round(float(sq["CD20_IRS_Bpure"].mean()), 2),
                    "mean_FCGR2B_Bpure": round(float(sq["FCGR2B_Bpure"].mean()), 2),
                    "mean_MS4A1": round(float(sq["GENE_MS4A1"].mean()), 2),
                })

        # Dummy coding with Q1 as reference
        for q in ["Q2", "Q3", "Q4"]:
            sub[f"is_{q}"] = (sub["quad"] == q).astype(float)

        # Fit 3 models: Unadjusted, Clinical+COO Adjusted, and Clinical+COO+B_purity Adjusted
        model_specs = [
            ("Unadjusted", []),
            ("Adj_Clin_COO", covs),
            ("Adj_Clin_COO_Purity", covs + ["EST_B_PURITY"]),
        ]
        for mname, mcovs in model_specs:
            use_covs = [c for c in mcovs if c in sub.columns]
            mdf = sub[[tcol, ecol, "is_Q2", "is_Q3", "is_Q4"] + use_covs].dropna().copy()
            for c in use_covs:
                if mdf[c].nunique() > 2:
                    mdf[c] = zscore_series(mdf[c])
            cph = CoxPHFitter(penalizer=0.01)
            cph.fit(mdf, duration_col=tcol, event_col=ecol)
            for q in ["Q2", "Q3", "Q4"]:
                col_q = f"is_{q}"
                b = float(cph.params_[col_q])
                se = float(cph.standard_errors_[col_q])
                p = float(cph.summary.loc[col_q, "p"])
                cox_rows.append({
                    "cohort": cname,
                    "model": mname,
                    "contrast": f"{q}_vs_Q1",
                    "n": len(mdf),
                    "events": int(mdf[ecol].sum()),
                    "hr": round(float(np.exp(b)), 3),
                    "ci_lo": round(float(np.exp(b - 1.96 * se)), 3),
                    "ci_hi": round(float(np.exp(b + 1.96 * se)), 3),
                    "p": p,
                })

    cov_df = pd.DataFrame(cov_rows)
    cox_df = pd.DataFrame(cox_rows)
    cov_df.to_csv(TABLES / "exp6b_four_quadrant_covariates.csv", index=False)
    cox_df.to_csv(TABLES / "exp6a_four_quadrant_multivariable_cox.csv", index=False)
    print("\n--- Four-Quadrant Covariate & 3-Yr Survival Audit (Solving Q2 vs Q4!) ---", flush=True)
    print(cov_df[["cohort", "quad", "n", "surv_3yr_pct", "mean_IPI", "pct_ABC", "mean_EST_B_PURITY", "mean_TME_B_LINEAGE", "mean_TME_MYELOID", "mean_TME_T_CELL"]].to_string(index=False), flush=True)
    print("\n--- Four-Quadrant Multivariable Cox (Q2/Q3/Q4 vs Q1) ---", flush=True)
    print(cox_df[cox_df["model"].isin(["Unadjusted", "Adj_Clin_COO", "Adj_Clin_COO_Purity"]) & cox_df["cohort"].isin(["GOYA-R (PFS)", "GOYA-G (PFS)", "LYSA-R (PFS)", "HMRN-R (OS)", "HMRN-PureNonR (OS)"])].to_string(index=False), flush=True)


def run_6b_goya_nnt_ci(goya: pd.DataFrame) -> None:
    print("\n================ Exp 6B: GOYA Precision Allocation ARR/NNT with Greenwood & Bootstrap 95% CIs ================", flush=True)
    goya = goya.dropna(subset=["pfs_time", "pfs_event", "ga101"]).copy()
    goya["quad"] = assign_quads(goya)

    strata_defs = [
        ("All GOYA Patients", pd.Series(True, index=goya.index)),
        ("CD20_IRS_Bpure < Median", goya["CD20_IRS_Bpure"] < goya["CD20_IRS_Bpure"].median()),
        ("CD20_IRS_Bpure >= Median", goya["CD20_IRS_Bpure"] >= goya["CD20_IRS_Bpure"].median()),
        ("CD20_IRS_Bpure Top Tertile", goya["CD20_IRS_Bpure"] >= goya["CD20_IRS_Bpure"].quantile(2 / 3)),
        ("STOICH_Bpure >= Median", goya["STOICH_Bpure"] >= goya["STOICH_Bpure"].median()),
        ("STOICH_Bpure Top Tertile", goya["STOICH_Bpure"] >= goya["STOICH_Bpure"].quantile(2 / 3)),
        ("SingleSample < Median", goya["CD20_IRS_SingleSample"] < goya["CD20_IRS_SingleSample"].median()),
        ("SingleSample >= Median", goya["CD20_IRS_SingleSample"] >= goya["CD20_IRS_SingleSample"].median()),
        ("SingleSample Top Tertile", goya["CD20_IRS_SingleSample"] >= goya["CD20_IRS_SingleSample"].quantile(2 / 3)),
        ("Q1: Low-FCGR2B / High-CD20", goya["quad"] == "Q1"),
        ("Q2: High-FCGR2B / High-CD20", goya["quad"] == "Q2"),
        ("Q3: Low-FCGR2B / Low-CD20", goya["quad"] == "Q3"),
        ("Q4: High-FCGR2B / Low-CD20", goya["quad"] == "Q4"),
        ("High-FCGR2B Quadrants (Q2+Q4)", goya["quad"].isin(["Q2", "Q4"])),
        ("Low-FCGR2B Quadrants (Q1+Q3)", goya["quad"].isin(["Q1", "Q3"])),
    ]

    rng = np.random.default_rng(2026)
    rows = []
    for name, mask in strata_defs:
        sub = goya[mask].copy()
        sr = sub[sub["ga101"] == 0]
        sg = sub[sub["ga101"] == 1]
        pr, ser, lor, hir, nr = km_horizon_with_ci(sr, "pfs_time", "pfs_event", 3.0, 365.25)
        pg, seg, log_, hig, ng = km_horizon_with_ci(sg, "pfs_time", "pfs_event", 3.0, 365.25)
        arr = pg - pr
        se_arr = float(np.sqrt(ser**2 + seg**2))
        arr_gw_lo, arr_gw_hi = arr - 1.96 * se_arr, arr + 1.96 * se_arr

        # 2,000 stratified bootstrap replicates (exact fast NumPy KM)
        tr_arr = sr["pfs_time"].values / 365.25
        er_arr = sr["pfs_event"].values
        tg_arr = sg["pfs_time"].values / 365.25
        eg_arr = sg["pfs_event"].values
        n_boot = 2000
        boot_arr = np.empty(n_boot)
        for b in range(n_boot):
            ir = rng.integers(0, nr, size=nr)
            ig = rng.integers(0, ng, size=ng)
            boot_arr[b] = fast_km_at_horizon(tg_arr[ig], eg_arr[ig], 3.0) - fast_km_at_horizon(tr_arr[ir], er_arr[ir], 3.0)
        b_lo, b_hi = float(np.percentile(boot_arr, 2.5)), float(np.percentile(boot_arr, 97.5))

        lr = logrank_test(sr["pfs_time"], sg["pfs_time"], event_observed_A=sr["pfs_event"], event_observed_B=sg["pfs_event"])
        # Unadjusted and IPI+COO-adjusted Cox HR (binary G-CHOP vs R-CHOP)
        cph_u = CoxPHFitter(penalizer=0.01)
        cph_u.fit(sub[["pfs_time", "pfs_event", "ga101"]], duration_col="pfs_time", event_col="pfs_event")
        hr_u = float(np.exp(cph_u.params_["ga101"]))
        pu = float(cph_u.summary.loc["ga101", "p"])

        sub_a = sub[["pfs_time", "pfs_event", "ga101", "ipi_fill", "coo_abc"]].dropna().copy()
        cph_a = CoxPHFitter(penalizer=0.01)
        cph_a.fit(sub_a, duration_col="pfs_time", event_col="pfs_event")
        b_a = float(cph_a.params_["ga101"])
        se_a = float(cph_a.standard_errors_["ga101"])
        hr_a = float(np.exp(b_a))
        lo_a, hi_a = float(np.exp(b_a - 1.96 * se_a)), float(np.exp(b_a + 1.96 * se_a))
        pa = float(cph_a.summary.loc["ga101", "p"])

        nnt = (1.0 / arr) if arr > 0.005 else np.nan
        rows.append({
            "stratum": name,
            "n_R": nr, "PFS3_R_pct": round(100 * pr, 1),
            "n_G": ng, "PFS3_G_pct": round(100 * pg, 1),
            "ARR_pct": round(100 * arr, 1),
            "ARR_GW_95CI_lo": round(100 * arr_gw_lo, 1),
            "ARR_GW_95CI_hi": round(100 * arr_gw_hi, 1),
            "ARR_Boot_95CI_lo": round(100 * b_lo, 1),
            "ARR_Boot_95CI_hi": round(100 * b_hi, 1),
            "NNT_point": round(nnt, 1) if np.isfinite(nnt) else np.nan,
            "logrank_P": round(float(lr.p_value), 4),
            "HR_GvsR_unadj": round(hr_u, 3),
            "P_unadj": round(pu, 4),
            "HR_GvsR_adj": round(hr_a, 3),
            "CI_lo_adj": round(lo_a, 3),
            "CI_hi_adj": round(hi_a, 3),
            "P_adj": round(pa, 4),
        })

    out_df = pd.DataFrame(rows)
    out_df.to_csv(TABLES / "exp6c_goya_nnt_ci_bootstrap.csv", index=False)
    print(out_df[["stratum", "n_R", "PFS3_R_pct", "n_G", "PFS3_G_pct", "ARR_pct", "ARR_Boot_95CI_lo", "ARR_Boot_95CI_hi", "NNT_point", "logrank_P", "HR_GvsR_adj", "P_adj"]].to_string(index=False), flush=True)

    # Also test formal GOYA binary interaction for High-FCGR2B Quadrants (Q2+Q4 vs Q1+Q3) and Q2 vs Q1
    for tag, sub_q, bin_expr in [
        ("Q2+Q4_vs_Q1+Q3", goya.copy(), goya["quad"].isin(["Q2", "Q4"]).astype(float)),
        ("Q2_vs_Q1_only", goya[goya["quad"].isin(["Q1", "Q2"])].copy(), None),
    ]:
        sq = sub_q.copy()
        sq["hi_flag"] = (sq["quad"] == "Q2").astype(float) if bin_expr is None else bin_expr.loc[sq.index]
        sq["tx_x_hi"] = sq["ga101"] * sq["hi_flag"]
        cph_i = CoxPHFitter(penalizer=0.01)
        cph_i.fit(sq[["pfs_time", "pfs_event", "ga101", "hi_flag", "tx_x_hi", "ipi_fill", "coo_abc"]].dropna(), duration_col="pfs_time", event_col="pfs_event")
        print(f"GOYA Formal Quadrant Interaction [{tag}]: HR_int={np.exp(cph_i.params_['tx_x_hi']):.3f}, Wald P={cph_i.summary.loc['tx_x_hi', 'p']:.4f}", flush=True)


def run_6c_sensitivity_meta() -> None:
    print("\n================ Exp 6C: Complete Endpoint-Stratified & MCL-PFS Sensitivity Meta-Analyses ================", flush=True)
    goya = pd.read_csv(TABLES / "exp3a_goya_deconv_interactions.csv")
    lysa = pd.read_csv(TABLES / "exp3b_lysa_gse87371_interactions.csv")
    llmpp = pd.read_csv(TABLES / "exp3c_llmpp_gse10846_upgraded.csv")
    hmrn = pd.read_csv(TABLES / "exp3d_hmrn_gse181063_rchop.csv")
    fl = pd.read_csv(TABLES / "exp4a_fl_validation.csv")
    mcl = pd.read_csv(TABLES / "exp4b_mcl_validation.csv")

    scores = [
        "GENE_MS4A1", "GENE_FCGR2B", "FCGR2B_LinBpure", "FCGR2B_Bpure",
        "STOICH_Bpure", "C2_RECYCLING_SALVAGE", "D2_ER_EXPORT_TRAP",
        "CD20_IRS_v0", "CD20_IRS_LinBpure", "CD20_IRS_Bpure",
        "CD20_IRS_FullMech", "CD20_IRS_SingleSample", "CD20_IntPred_ML",
    ]

    def pool_and_diff(r_list: list[tuple[float, float]], c_list: list[tuple[float, float]]) -> dict[str, float]:
        mr = meta_analysis_dl(np.array([x[0] for x in r_list]), np.array([x[1] for x in r_list]))
        mc = meta_analysis_dl(np.array([x[0] for x in c_list]), np.array([x[1] for x in c_list]))
        if np.isfinite(mr.get("log_hr", np.nan)) and np.isfinite(mc.get("log_hr", np.nan)):
            z = (mr["log_hr"] - mc["log_hr"]) / np.sqrt(mr["se"]**2 + mc["se"]**2)
            pdiff = float(2.0 * stats.norm.sf(abs(z)))
        else:
            pdiff = np.nan
        return {
            "k_R": mr["k"], "HR_R": mr["hr"], "CI_lo_R": mr["ci_low"], "CI_hi_R": mr["ci_high"], "P_R": mr["p"], "I2_R": mr["I2"],
            "k_Ctrl": mc["k"], "HR_Ctrl": mc["hr"], "CI_lo_Ctrl": mc["ci_low"], "CI_hi_Ctrl": mc["ci_high"], "P_Ctrl": mc["p"], "I2_Ctrl": mc["I2"],
            "P_int": pdiff,
        }

    rows = []
    for sc in scores:
        # Helpers to fetch (log_hr, se)
        g_pfs = goya[(goya["endpoint"] == "PFS") & (goya["score"] == sc)]
        g_os = goya[(goya["endpoint"] == "OS") & (goya["score"] == sc)]
        l_pfs = lysa[(lysa["endpoint"] == "PFS") & (lysa["score"] == sc)]
        l_os = lysa[(lysa["endpoint"] == "OS") & (lysa["score"] == sc)]
        ll_os = llmpp[llmpp["score"] == sc]
        h_r = hmrn[(hmrn["cohort"] == "HMRN_GSE181063_RCHOP") & (hmrn["score"] == sc)]
        h_c = hmrn[(hmrn["cohort"] == "HMRN_GSE181063_PureNonR") & (hmrn["score"] == sc)]
        fl_r = fl[(fl["cohort"] == "FL_BCCA_GSE119214_Rchemo") & (fl["endpoint"] == "FFS") & (fl["score"] == sc)]
        fl_r_os = fl[(fl["cohort"] == "FL_BCCA_GSE119214_Rchemo") & (fl["endpoint"] == "OS") & (fl["score"] == sc)]
        fl_c = fl[(fl["cohort"] == "FL_LLMPP_GSE16131_PreRitux") & (fl["score"] == sc)]
        m_r_os = mcl[(mcl["cohort"] == "MCL_NatComm2025_GSE271664_Ritux") & (mcl["endpoint"] == "OS") & (mcl["score"] == sc)]
        m_r_pfs = mcl[(mcl["cohort"] == "MCL_NatComm2025_GSE271664_Ritux") & (mcl["endpoint"] == "PFS") & (mcl["score"] == sc)]
        m_c = mcl[(mcl["cohort"] == "MCL_LLMPP_GSE93291_HistChemo") & (mcl["score"] == sc)]

        # 1) DLBCL Primary (GOYA PFS, LYSA PFS, LLMPP OS, HMRN OS)
        r_dlbcl_prim, c_dlbcl_prim = [], []
        if not g_pfs.empty and sc != "CD20_IntPred_ML":
            r_dlbcl_prim.append((g_pfs.iloc[0]["log_hr_arm0"], g_pfs.iloc[0]["se_arm0"]))
            c_dlbcl_prim.append((g_pfs.iloc[0]["log_hr_arm1"], g_pfs.iloc[0]["se_arm1"]))
        if not l_pfs.empty:
            r_dlbcl_prim.append((l_pfs.iloc[0]["log_hr_arm1"], l_pfs.iloc[0]["se_arm1"]))
        if not ll_os.empty:
            r_dlbcl_prim.append((ll_os.iloc[0]["log_hr_arm1"], ll_os.iloc[0]["se_arm1"]))
            c_dlbcl_prim.append((ll_os.iloc[0]["log_hr_arm0"], ll_os.iloc[0]["se_arm0"]))
        if not h_r.empty:
            r_dlbcl_prim.append((h_r.iloc[0]["log_hr"], h_r.iloc[0]["se"]))
        if not h_c.empty:
            c_dlbcl_prim.append((h_c.iloc[0]["log_hr"], h_c.iloc[0]["se"]))
        res = pool_and_diff(r_dlbcl_prim, c_dlbcl_prim)
        rows.append({"analysis": "1_DLBCL_Primary_All4", "score": sc, **res})

        # 2) DLBCL PFS-only (GOYA PFS + LYSA PFS)
        r_pfs, c_pfs = [], []
        if not g_pfs.empty and sc != "CD20_IntPred_ML":
            r_pfs.append((g_pfs.iloc[0]["log_hr_arm0"], g_pfs.iloc[0]["se_arm0"]))
            c_pfs.append((g_pfs.iloc[0]["log_hr_arm1"], g_pfs.iloc[0]["se_arm1"]))
        if not l_pfs.empty:
            r_pfs.append((l_pfs.iloc[0]["log_hr_arm1"], l_pfs.iloc[0]["se_arm1"]))
        res = pool_and_diff(r_pfs, c_pfs)
        rows.append({"analysis": "2_DLBCL_PFS_Only", "score": sc, **res})

        # 3) DLBCL OS-only (GOYA OS + LYSA OS + LLMPP OS + HMRN OS)
        r_os, c_os = [], []
        if not g_os.empty and sc != "CD20_IntPred_ML":
            r_os.append((g_os.iloc[0]["log_hr_arm0"], g_os.iloc[0]["se_arm0"]))
            c_os.append((g_os.iloc[0]["log_hr_arm1"], g_os.iloc[0]["se_arm1"]))
        if not l_os.empty:
            r_os.append((l_os.iloc[0]["log_hr_arm1"], l_os.iloc[0]["se_arm1"]))
        if not ll_os.empty:
            r_os.append((ll_os.iloc[0]["log_hr_arm1"], ll_os.iloc[0]["se_arm1"]))
            c_os.append((ll_os.iloc[0]["log_hr_arm0"], ll_os.iloc[0]["se_arm0"]))
        if not h_r.empty:
            r_os.append((h_r.iloc[0]["log_hr"], h_r.iloc[0]["se"]))
        if not h_c.empty:
            c_os.append((h_c.iloc[0]["log_hr"], h_c.iloc[0]["se"]))
        res = pool_and_diff(r_os, c_os)
        rows.append({"analysis": "3_DLBCL_OS_Only", "score": sc, **res})

        # 4) Pan-B-NHL Primary (MCL OS)
        r_pan_os = list(r_dlbcl_prim)
        c_pan_os = list(c_dlbcl_prim)
        if not fl_r.empty:
            r_pan_os.append((fl_r.iloc[0]["log_hr"], fl_r.iloc[0]["se"]))
        if not fl_c.empty:
            c_pan_os.append((fl_c.iloc[0]["log_hr"], fl_c.iloc[0]["se"]))
        if not m_r_os.empty:
            r_pan_os.append((m_r_os.iloc[0]["log_hr"], m_r_os.iloc[0]["se"]))
        if not m_c.empty:
            c_pan_os.append((m_c.iloc[0]["log_hr"], m_c.iloc[0]["se"]))
        res = pool_and_diff(r_pan_os, c_pan_os)
        rows.append({"analysis": "4_PanBNHL_MCL_OS", "score": sc, **res})

        # 5) Pan-B-NHL Strict PFS/FFS-Preferred Sensitivity (substituting MCL PFS!)
        r_pan_pfs = list(r_dlbcl_prim)
        c_pan_pfs = list(c_dlbcl_prim)
        if not fl_r.empty:
            r_pan_pfs.append((fl_r.iloc[0]["log_hr"], fl_r.iloc[0]["se"]))
        if not fl_c.empty:
            c_pan_pfs.append((fl_c.iloc[0]["log_hr"], fl_c.iloc[0]["se"]))
        if not m_r_pfs.empty:
            r_pan_pfs.append((m_r_pfs.iloc[0]["log_hr"], m_r_pfs.iloc[0]["se"]))
        if not m_c.empty:
            c_pan_pfs.append((m_c.iloc[0]["log_hr"], m_c.iloc[0]["se"]))
        res = pool_and_diff(r_pan_pfs, c_pan_pfs)
        rows.append({"analysis": "5_PanBNHL_Strict_MCL_PFS", "score": sc, **res})

        # 6) Pan-B-NHL OS-Only (all 6 Type I arms on OS vs all 5 Control arms on OS!)
        r_all_os = list(r_os)
        c_all_os = list(c_os)
        if not fl_r_os.empty:
            r_all_os.append((fl_r_os.iloc[0]["log_hr"], fl_r_os.iloc[0]["se"]))
        if not fl_c.empty:
            c_all_os.append((fl_c.iloc[0]["log_hr"], fl_c.iloc[0]["se"]))
        if not m_r_os.empty:
            r_all_os.append((m_r_os.iloc[0]["log_hr"], m_r_os.iloc[0]["se"]))
        if not m_c.empty:
            c_all_os.append((m_c.iloc[0]["log_hr"], m_c.iloc[0]["se"]))
        res = pool_and_diff(r_all_os, c_all_os)
        rows.append({"analysis": "6_PanBNHL_OS_Only", "score": sc, **res})

    mdf = pd.DataFrame(rows)
    mdf.to_csv(TABLES / "exp6d_sensitivity_meta_analysis.csv", index=False)
    focus_sc = ["GENE_MS4A1", "GENE_FCGR2B", "STOICH_Bpure", "CD20_IRS_v0", "CD20_IRS_Bpure", "CD20_IRS_SingleSample", "CD20_IntPred_ML"]
    sub_m = mdf[mdf["score"].isin(focus_sc)].copy()
    for an in sub_m["analysis"].unique():
        print(f"\n--- {an} ---", flush=True)
        print(sub_m[sub_m["analysis"] == an][["score", "k_R", "HR_R", "P_R", "I2_R", "k_Ctrl", "HR_Ctrl", "P_Ctrl", "P_int"]].to_string(index=False), flush=True)


def run_6d_exp1b_transparent_summary() -> None:
    print("\n================ Exp 6D: Full Transparent Exp 1B Deconvolution Benchmark Summary ================", flush=True)
    mc = pd.read_csv(TABLES / "exp1b_gse68092_deconv_mc_benchmark.csv")
    ests = [
        ("Raw Bulk FCGR2B", "r_raw_FCGR2B"),
        ("NNLS Residualized FCGR2B_Bpure", "r_tme_FCGR2B"),
        ("Linear B-Purity FCGR2B_LinBpure", "r_lin_FCGR2B"),
        ("Raw Stoichiometric log2(FCGR2B/MS4A1)", "r_raw_Ratio"),
        ("Residualized Stoichiometric log2(FCGR2B_Bpure/MS4A1)", "r_pure_Ratio"),
    ]
    rows = []
    for label, col in ests:
        vals = mc[col].values
        w_p = stats.wilcoxon(vals, mc["r_raw_FCGR2B"].values).pvalue if col != "r_raw_FCGR2B" else np.nan
        rows.append({
            "estimator": label,
            "mean_r": round(float(np.mean(vals)), 4),
            "sd_r": round(float(np.std(vals, ddof=1)), 4),
            "min_r": round(float(np.min(vals)), 4),
            "max_r": round(float(np.max(vals)), 4),
            "wins_vs_raw_of_50": int((vals > mc["r_raw_FCGR2B"].values).sum()) if col != "r_raw_FCGR2B" else np.nan,
            "wilcoxon_p_vs_raw": w_p,
        })
    out = pd.DataFrame(rows)
    out.to_csv(TABLES / "exp6e_exp1b_full_deconv_summary.csv", index=False)
    print(out.to_string(index=False), flush=True)


def main() -> None:
    goya = pd.read_csv(PROC / "clean_GOYA_cd20_features.csv", index_col=0)
    lysa = pd.read_csv(PROC / "clean_LYSA_GSE87371_features.csv", index_col=0)
    hmrn_r, hmrn_nr = load_hmrn_both_arms()
    print(f"Loaded HMRN R-CHOP n={len(hmrn_r)} (events={int(hmrn_r['os_event'].sum())}), Pure Non-R n={len(hmrn_nr)} (events={int(hmrn_nr['os_event'].sum())})", flush=True)
    run_6a_four_quadrant_audit(goya, lysa, hmrn_r, hmrn_nr)
    run_6b_goya_nnt_ci(goya)
    run_6c_sensitivity_meta()
    run_6d_exp1b_transparent_summary()


if __name__ == "__main__":
    main()
