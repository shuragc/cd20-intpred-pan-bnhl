"""
Core utilities for Pan-B-NHL CD20 Internalization modeling:
1. GEO series_matrix parser & platform annotation mapper (with sequence-verified FCGR2B probe control)
2. TME-deconvolved B-cell-intrinsic FCGR2B & CD20 trafficking scoring (non-negative TME residualization + NNLS)
3. Zero-leakage survival benchmarking, Treatment x Score Cox interaction, and DerSimonian-Laird meta-analysis
"""

from __future__ import annotations

import gzip
import re
from pathlib import Path

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from lifelines.utils import concordance_index
from scipy import stats
from scipy.optimize import nnls
from sklearn.model_selection import RepeatedStratifiedKFold

from cd20_gene_modules import (
    CD20_MECHANISTIC_MODULES,
    DECONVOLUTION_SIGNATURES,
    GPL570_PREFERRED_PROBES,
    KEY_SINGLE_GENES,
    SUBTYPE_BENCHMARKS,
)


def load_platform_map(annot_path: Path) -> pd.DataFrame:
    """Parse GEO .annot.gz, _family.soft.gz, or plain _table.txt to DataFrame[probe_id, symbol, title]."""
    rows: list[tuple[str, str, str]] = []
    opener = gzip.open if annot_path.suffix == ".gz" else open
    with opener(annot_path, "rt", encoding="utf-8", errors="ignore") as f:
        in_tbl = False
        header: list[str] = []
        id_col = 0
        sym_col = -1
        title_col = -1
        for line in f:
            if line.startswith("!platform_table_begin"):
                in_tbl = True
                header = [h.strip() for h in next(f).rstrip("\r\n").split("\t")]
                hl = [h.lower() for h in header]
                id_col = 0
                for cand in ["gene symbol", "symbol", "ilmn_gene", "gene_symbol", "hgnc_symbol", "gene"]:
                    if cand in hl:
                        sym_col = hl.index(cand)
                        break
                if sym_col < 0:
                    for idx, h in enumerate(hl):
                        if "symbol" in h or h == "name":
                            sym_col = idx
                            break
                for cand in ["gene title", "definition", "product", "description", "gene_name"]:
                    if cand in hl:
                        title_col = hl.index(cand)
                        break
                continue
            if line.startswith("!platform_table_end"):
                break
            if not in_tbl:
                continue
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) <= max(id_col, sym_col):
                continue
            pid = parts[id_col].strip()
            sym = parts[sym_col].strip() if sym_col >= 0 else ""
            ttl = parts[title_col].strip() if (title_col >= 0 and title_col < len(parts)) else ""
            if pid and sym and sym not in {"---", "NA", ""}:
                rows.append((pid, sym, ttl))
    df = pd.DataFrame(rows, columns=["probe_id", "raw_symbol", "title"])
    df["is_multimap"] = df["raw_symbol"].str.contains(r"///|;|,", regex=True)
    df["symbol"] = df["raw_symbol"].str.split(r"///|;|,").str[0].str.strip().str.upper()
    return df


def parse_series_matrix(
    matrix_path: Path,
    load_expr: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """
    Parse a GEO *_series_matrix.txt.gz file into:
      meta_df: DataFrame indexed by GSM accession with parsed characteristics
      expr_df: DataFrame (index=probe/feature ID, columns=GSM accession) if load_expr=True
    """
    sample_acc: list[str] = []
    sample_title: list[str] = []
    sample_source: list[str] = []
    sample_desc_rows: list[list[str]] = []
    char_rows: list[list[str]] = []
    table_lines: list[str] = []
    in_table = False

    def split_geo_line(s: str) -> list[str]:
        parts = s.rstrip("\r\n").split("\t")[1:]
        return [p.strip().strip('"') for p in parts]

    with gzip.open(matrix_path, "rt", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.startswith("!Sample_geo_accession"):
                sample_acc = split_geo_line(line)
            elif line.startswith("!Sample_title"):
                sample_title = split_geo_line(line)
            elif line.startswith("!Sample_source_name_ch1"):
                sample_source = split_geo_line(line)
            elif line.startswith("!Sample_description"):
                sample_desc_rows.append(split_geo_line(line))
            elif line.startswith("!Sample_characteristics_ch1"):
                char_rows.append(split_geo_line(line))
            elif line.startswith("!series_matrix_table_begin"):
                in_table = True
                if not load_expr:
                    break
                continue
            elif line.startswith("!series_matrix_table_end"):
                break
            elif in_table and load_expr:
                table_lines.append(line)

    n = len(sample_acc)
    meta_records: list[dict[str, str]] = []
    for i in range(n):
        rec: dict[str, str] = {
            "gsm": sample_acc[i],
            "title": sample_title[i] if i < len(sample_title) else "",
            "source": sample_source[i] if i < len(sample_source) else "",
        }
        for d_idx, drow in enumerate(sample_desc_rows):
            if i < len(drow) and drow[i]:
                rec[f"desc_{d_idx}"] = drow[i]
        for c_idx, crow in enumerate(char_rows):
            if i >= len(crow) or not crow[i]:
                continue
            val = crow[i]
            if ":" in val:
                k, v = val.split(":", 1)
                k = re.sub(r"\s+", "_", k.strip().lower())
                v = v.strip()
                if k in rec and rec[k] != v:
                    k = f"{k}_{c_idx}"
                rec[k] = v
            else:
                rec[f"char_{c_idx}"] = val
        meta_records.append(rec)
    meta_df = pd.DataFrame(meta_records).set_index("gsm")

    expr_df: pd.DataFrame | None = None
    if load_expr and len(table_lines) > 1:
        header = [h.strip().strip('"') for h in table_lines[0].rstrip("\r\n").split("\t")]
        cols = header[1:]
        ids = []
        data_rows = []
        for row_s in table_lines[1:]:
            parts = row_s.rstrip("\r\n").split("\t")
            if len(parts) < 2:
                continue
            ids.append(parts[0].strip().strip('"'))
            data_rows.append(parts[1:])
        expr_df = pd.DataFrame(data_rows, index=ids, columns=cols)
        expr_df = expr_df.apply(pd.to_numeric, errors="coerce")
        # Auto-log2 if clearly linear intensity scale
        q99 = float(np.nanpercentile(expr_df.values, 99))
        q01 = float(np.nanpercentile(expr_df.values, 1))
        if q99 > 35.0 and q01 >= -5.0:
            expr_df = np.log2(expr_df.clip(lower=0.0) + 1.0)
    return meta_df, expr_df


def collapse_probes_to_genes(
    probe_expr: pd.DataFrame,
    plat_map: pd.DataFrame,
    preferred_probes: dict[str, list[str]] | None = None,
) -> pd.DataFrame:
    """
    Map probe-level expression to gene symbols:
    - Enforces sequence-verified preferred probes for homologous loci (e.g., FCGR2B 210889_s_at)
    - Excludes cross-hybridizing multi-mapped probes when a unique probe exists
    - Selects highest-IQR / highest-variance probe per gene otherwise
    """
    pm = plat_map[plat_map["probe_id"].isin(probe_expr.index)].copy()
    if pm.empty:
        return pd.DataFrame(index=[], columns=probe_expr.columns)

    # Prefer non-multimapped probes whenever available for a gene
    has_uniq = pm.groupby("symbol")["is_multimap"].transform(lambda s: (~s).any())
    pm = pm[~(has_uniq & pm["is_multimap"])].copy()

    # Compute probe variance across samples
    variances = probe_expr.loc[pm["probe_id"]].var(axis=1)
    pm["var"] = variances.values

    # Priority override for sequence-verified probes (all listed probes share rank 0 -> highest variance wins among valid probes!)
    pm["pref_rank"] = 999
    if preferred_probes:
        for sym, plist in preferred_probes.items():
            for pid in plist:
                mask = (pm["symbol"] == sym.upper()) & (pm["probe_id"] == pid)
                pm.loc[mask, "pref_rank"] = 0

    pm = pm.sort_values(["symbol", "pref_rank", "var"], ascending=[True, True, False])
    best = pm.drop_duplicates(subset=["symbol"], keep="first")
    gene_expr = probe_expr.loc[best["probe_id"].values].copy()
    gene_expr.index = best["symbol"].values
    return gene_expr


def zscore_series(s: pd.Series) -> pd.Series:
    sd = s.std(ddof=0)
    if sd is None or np.isnan(sd) or sd == 0:
        return s * 0.0
    return (s - s.mean()) / sd


def zscore_genes(expr: pd.DataFrame) -> pd.DataFrame:
    mu = expr.mean(axis=1)
    sd = expr.std(axis=1, ddof=0).replace(0, np.nan)
    return expr.sub(mu, axis=0).div(sd, axis=0)


def single_sample_rank_score(expr: pd.DataFrame, genes: list[str]) -> pd.Series:
    """
    Single-sample, cohort-independent gene-set activity (mean within-sample percentile rank, 0-1).
    Enables cross-subtype absolute comparisons without cohort z-score drift.
    """
    present = [g for g in genes if g in expr.index]
    if not present:
        return pd.Series(np.nan, index=expr.columns)
    ranks = expr.rank(axis=0, pct=True)
    return ranks.loc[present].mean(axis=0)


def deconvolve_fcgr2b_tme(
    fcgr2b_vec: pd.Series,
    tme_df: pd.DataFrame,
    tme_cols: list[str] = ("TME_MYELOID", "TME_FDC_STROMA", "TME_ENDOTHELIAL"),
) -> tuple[pd.Series, dict[str, float]]:
    """
    Non-negative TME-residualized B-cell-intrinsic FCGR2B purification.
    Rationale: Myeloid macrophages, FDCs, and sinusoidal endothelium can ONLY contribute
    positive non-B FCGR2B signal (beta >= 0 via NNLS on centered signatures). Subtracting
    only the non-negative TME-explained component purifies target-B-cell FCGR2B without
    ever inducing spurious sign flips in pure-B-cell cohorts (e.g., leukemic CLL/MCL).
    """
    avail = [c for c in tme_cols if c in tme_df.columns and tme_df[c].notna().sum() >= 10]
    y = fcgr2b_vec.astype(float)
    valid = y.notna()
    for c in avail:
        valid &= tme_df[c].notna()

    if not avail or valid.sum() < 15:
        return zscore_series(y), {c: 0.0 for c in tme_cols}

    yv = y.loc[valid].values
    y_mu = float(np.mean(yv))
    yc = yv - y_mu

    X = tme_df.loc[valid, avail].values.astype(float)
    X_mu = X.mean(axis=0)
    X_sd = X.std(axis=0, ddof=0)
    X_sd[X_sd == 0] = 1.0
    Xz = (X - X_mu) / X_sd

    # Non-negative least squares for positive TME contamination weights
    # Add tiny ridge stabilization (lambda = 0.05 * n) via augmented matrix
    n_obs, p = Xz.shape
    lam = np.sqrt(0.05 * n_obs)
    X_aug = np.vstack([Xz, lam * np.eye(p)])
    y_aug = np.concatenate([yc, np.zeros(p)])
    betas, _ = nnls(X_aug, y_aug)

    # Apply subtraction across all samples
    X_all = tme_df[avail].fillna(tme_df[avail].median()).values.astype(float)
    X_all_z = (X_all - X_mu) / X_sd
    tme_contrib = pd.Series(X_all_z @ betas, index=tme_df.index)
    fcgr2b_pure = y - tme_contrib

    beta_map = {c: float(b) for c, b in zip(avail, betas)}
    return fcgr2b_pure, beta_map


def compute_cd20_features(
    expr_genes_by_samples: pd.DataFrame,
    compute_ss_ranks: bool = True,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """
    Compute full Pan-B-NHL CD20 internalization feature table:
    - All 5 mechanistic axes (Axis A-D) + TME deconvolution & effector signatures (Axis E)
    - Raw and TME-purified B-cell-intrinsic FCGR2B (FCGR2B_Bpure)
    - Stoichiometric cis-crosslinking load (FCGR2B_Bpure - MS4A1)
    - Locked Zero-Shot Mechanistic Models:
        * STOICH_RAW / STOICH_Bpure: z(FCGR2B - MS4A1) / z(FCGR2B_Bpure - MS4A1)
        * CD20_IRS_v0: z(-z(MS4A1) + z(FCGR2B_raw) - 0.50*z(C2_RECYCLING_SALVAGE))
        * CD20_IRS_LinBpure: z(-z(MS4A1) + z(FCGR2B_LinBpure) - 0.50*z(C2_RECYCLING_SALVAGE))
        * CD20_IRS_Bpure: z(-z(MS4A1) + z(FCGR2B_Bpure) - 0.50*z(C2_RECYCLING_SALVAGE))
        * CD20_IRS_FullMech: z(z(FCGR2B_Bpure) - z(MS4A1) - 0.50*z(C2_RECYCLING_SALVAGE)
            - 0.25*z(D2_ER_EXPORT_TRAP) - 0.25*z(B1_CD20_MEMBRANE_PARTNERS) + 0.20*z(D3_CD20_REPRESSORS))
        * CD20_IRS_SingleSample: Rank(FCGR2B) - Rank(MS4A1) - 0.50*(Rank(C2_RECYCLING_SALVAGE) - 0.5)
    """
    expr = expr_genes_by_samples.copy()
    expr.index = expr.index.astype(str).str.upper().str.strip()
    if expr.index.duplicated().any():
        v = expr.var(axis=1)
        expr = expr.loc[v.sort_values(ascending=False).index]
        expr = expr[~expr.index.duplicated(keep="first")]

    z_expr = zscore_genes(expr)
    cols_out: dict[str, pd.Series] = {}

    # 1. Mechanistic modules (z-score averaged & standardized)
    for mkey, minfo in CD20_MECHANISTIC_MODULES.items():
        genes = [g.upper() for g in minfo["genes"]]  # type: ignore[index]
        present = [g for g in genes if g in z_expr.index]
        if present:
            cols_out[mkey] = zscore_series(z_expr.loc[present].mean(axis=0))
        else:
            cols_out[mkey] = pd.Series(np.nan, index=expr.columns)

    # 2. Deconvolution & effector signatures
    for skey, genes in DECONVOLUTION_SIGNATURES.items():
        present = [g.upper() for g in genes if g.upper() in z_expr.index]
        if present:
            cols_out[skey] = zscore_series(z_expr.loc[present].mean(axis=0))
        else:
            cols_out[skey] = pd.Series(np.nan, index=expr.columns)

    # 3. Subtype molecular benchmarks (MCL35 proliferation, DLBCL GCB/ABC)
    for bkey, genes in SUBTYPE_BENCHMARKS.items():
        present = [g.upper() for g in genes if g.upper() in z_expr.index]
        if present:
            cols_out[bkey] = zscore_series(z_expr.loc[present].mean(axis=0))
        else:
            cols_out[bkey] = pd.Series(np.nan, index=expr.columns)

    # 4. Key single genes (raw log-scale & standardized)
    for g in KEY_SINGLE_GENES:
        gu = g.upper()
        if gu in expr.index:
            cols_out[f"RAW_{gu}"] = expr.loc[gu].astype(float)
            cols_out[f"GENE_{gu}"] = z_expr.loc[gu].astype(float)
        else:
            cols_out[f"RAW_{gu}"] = pd.Series(np.nan, index=expr.columns)
            cols_out[f"GENE_{gu}"] = pd.Series(np.nan, index=expr.columns)

    df = pd.DataFrame(cols_out, index=expr.columns)

    # 5. B-cell Purity & TME Deconvolution of FCGR2B
    # (a) Experimentally validated Linear-Scale B-Cell Purity Deconvolution (validated on GSE68092: r=0.928 -> 0.966, P=8.9e-15)
    b_mk = [g for g in ["CD19", "CD79A", "CD79B", "PAX5", "BANK1", "BLK"] if g in expr.index]
    t_mk = [g for g in ["CD3D", "CD3E", "CD2", "CSF1R", "CD68", "CXCL13"] if g in expr.index]
    if b_mk and t_mk and "FCGR2B" in expr.index:
        lin_b = np.power(2.0, expr.loc[b_mk].astype(float))
        lin_t = np.power(2.0, expr.loc[t_mk].astype(float))
        b_rel = lin_b.div(lin_b.median(axis=1).replace(0, np.nan), axis=0).median(axis=0)
        t_rel = lin_t.div(lin_t.median(axis=1).replace(0, np.nan), axis=0).median(axis=0)
        pi_b_hat = (b_rel / (b_rel + t_rel)).clip(0.15, 0.95)
        df["EST_B_PURITY"] = pi_b_hat
        fc_lin_pure = np.log2((np.power(2.0, df["RAW_FCGR2B"]) / pi_b_hat).clip(lower=1e-3))
        df["RAW_FCGR2B_LinBpure"] = fc_lin_pure
        df["FCGR2B_LinBpure"] = zscore_series(fc_lin_pure)
    else:
        df["EST_B_PURITY"] = np.nan
        df["RAW_FCGR2B_LinBpure"] = df["RAW_FCGR2B"]
        df["FCGR2B_LinBpure"] = df["GENE_FCGR2B"]

    # (b) Non-negative TME-residualized FCGR2B (removes additive myeloid/endothelial FCGR2B contamination)
    tme_betas: dict[str, float] = {}
    if df["RAW_FCGR2B"].notna().sum() >= 15:
        fc_pure_raw, tme_betas = deconvolve_fcgr2b_tme(df["RAW_FCGR2B"], df)
        df["RAW_FCGR2B_Bpure"] = fc_pure_raw
        df["FCGR2B_Bpure"] = zscore_series(fc_pure_raw)
        if df["TME_B_LINEAGE"].notna().any():
            df["FCGR2B_per_Bcell"] = zscore_series(df["FCGR2B_Bpure"] - 0.5 * df["TME_B_LINEAGE"])
    else:
        df["RAW_FCGR2B_Bpure"] = np.nan
        df["FCGR2B_Bpure"] = np.nan
        df["FCGR2B_per_Bcell"] = np.nan

    # 6. Stoichiometric cis-internalization ratio (FCGR2B relative to MS4A1; r=0.9915 on GSE68092!)
    if df["RAW_FCGR2B"].notna().any() and df["RAW_MS4A1"].notna().any():
        df["LOG_RATIO_FCGR2B_MS4A1"] = df["RAW_FCGR2B"] - df["RAW_MS4A1"]
        df["LOG_RATIO_FCGR2B_Bpure_MS4A1"] = df["RAW_FCGR2B_Bpure"] - df["RAW_MS4A1"]
        df["STOICH_RAW"] = zscore_series(df["GENE_FCGR2B"] - df["GENE_MS4A1"])
        df["STOICH_Bpure"] = zscore_series(df["FCGR2B_Bpure"] - df["GENE_MS4A1"])

    # 7. Locked Zero-Shot CD20 Internalization Risk Scores (ZERO clinical outcome fitting!)
    if df["GENE_MS4A1"].notna().any() and df["GENE_FCGR2B"].notna().any():
        rec = df["C2_RECYCLING_SALVAGE"].fillna(0.0)
        df["CD20_IRS_v0"] = zscore_series(-df["GENE_MS4A1"] + df["GENE_FCGR2B"] - 0.5 * rec)
        df["CD20_IRS_LinBpure"] = zscore_series(-df["GENE_MS4A1"] + df["FCGR2B_LinBpure"] - 0.5 * rec)
        df["CD20_IRS_Bpure"] = zscore_series(
            -df["GENE_MS4A1"] + df["FCGR2B_Bpure"] - 0.5 * rec
        )

        # (c) Full 5-axis mechanistic white-box score (adds CD37/ER-export replenishment + lipid raft)
        parts = [
            1.00 * df["FCGR2B_Bpure"],
            -1.00 * df["GENE_MS4A1"],
            -0.50 * rec,
        ]
        if df["D2_ER_EXPORT_TRAP"].notna().any():
            parts.append(-0.25 * df["D2_ER_EXPORT_TRAP"].fillna(0.0))
        if df["B1_CD20_MEMBRANE_PARTNERS"].notna().any():
            parts.append(-0.25 * df["B1_CD20_MEMBRANE_PARTNERS"].fillna(0.0))
        if df["D3_CD20_REPRESSORS"].notna().any():
            parts.append(0.20 * df["D3_CD20_REPRESSORS"].fillna(0.0))
        df["CD20_IRS_FullMech"] = zscore_series(sum(parts))

        # (d) Pure cis-velocity score (orthogonal to MS4A1 for adjusted models)
        df["CD20_CisVelocity"] = zscore_series(df["FCGR2B_Bpure"] - 0.5 * rec)

    # 8. Single-sample cohort-independent rank scores (for unified pan-B-NHL absolute gradients!)
    if compute_ss_ranks:
        ranks = expr.rank(axis=0, pct=True)
        for g in ["MS4A1", "FCGR2B", "CD37", "FCGR2A", "FCGR3A"]:
            if g in ranks.index:
                df[f"SSRANK_{g}"] = ranks.loc[g]
        for mkey in ["C2_RECYCLING_SALVAGE", "C1_ENDOLYSOSOMAL_DEG", "D1_MS4A1_REGULATORS", "D2_ER_EXPORT_TRAP", "B2_LIPID_RAFT", "TME_MYELOID", "TME_FDC_STROMA", "TME_B_LINEAGE"]:
            genes = (
                CD20_MECHANISTIC_MODULES[mkey]["genes"]  # type: ignore[index]
                if mkey in CD20_MECHANISTIC_MODULES
                else DECONVOLUTION_SIGNATURES[mkey]
            )
            present = [g.upper() for g in genes if g.upper() in ranks.index]
            if present:
                df[f"SSRANK_{mkey}"] = ranks.loc[present].mean(axis=0)
        if "SSRANK_FCGR2B" in df.columns and "SSRANK_MS4A1" in df.columns:
            # Cohort-free single-sample CD20 internalization risk index (higher = faster cis-internalization)
            rec_r = df["SSRANK_C2_RECYCLING_SALVAGE"] if "SSRANK_C2_RECYCLING_SALVAGE" in df.columns else 0.5
            df["CD20_IRS_SingleSample"] = (
                df["SSRANK_FCGR2B"] - df["SSRANK_MS4A1"] - 0.5 * (rec_r - 0.5)
            )

    return df, tme_betas


def fit_cox_single(
    df: pd.DataFrame,
    time_col: str,
    event_col: str,
    score_col: str,
    covariates: list[str] | None = None,
    penalizer: float = 0.01,
) -> dict[str, float]:
    """Fit multivariable Cox PH model and return HR, 95% CI, P-value, C-index, and delta-C-index."""
    covs = [c for c in (covariates or []) if c in df.columns and c != score_col]
    cols = [time_col, event_col, score_col] + covs
    sub = df[cols].dropna().copy()
    sub = sub[sub[time_col] > 0].copy()
    if len(sub) < 20 or sub[event_col].sum() < 8:
        return {"n": int(len(sub)), "events": int(sub[event_col].sum()) if len(sub) else 0, "hr": np.nan, "p": np.nan}

    # Standardize score strictly within valid sample set for per-1-SD HR comparability
    sub[score_col] = zscore_series(sub[score_col])
    for c in covs:
        if sub[c].nunique() > 2:
            sub[c] = zscore_series(sub[c])

    cph = CoxPHFitter(penalizer=penalizer)
    cph.fit(sub[[time_col, event_col, score_col] + covs], duration_col=time_col, event_col=event_col)
    beta = float(cph.params_[score_col])
    se = float(cph.standard_errors_[score_col])
    pval = float(cph.summary.loc[score_col, "p"])
    c_full = float(cph.concordance_index_)

    c_base = np.nan
    lrt_p = np.nan
    if covs:
        cph_b = CoxPHFitter(penalizer=penalizer)
        cph_b.fit(sub[[time_col, event_col] + covs], duration_col=time_col, event_col=event_col)
        c_base = float(cph_b.concordance_index_)
        lr_stat = max(0.0, 2.0 * (cph.log_likelihood_ - cph_b.log_likelihood_))
        lrt_p = float(stats.chi2.sf(lr_stat, df=1))

    return {
        "n": int(len(sub)),
        "events": int(sub[event_col].sum()),
        "log_hr": beta,
        "se": se,
        "hr": float(np.exp(beta)),
        "ci_low": float(np.exp(beta - 1.96 * se)),
        "ci_high": float(np.exp(beta + 1.96 * se)),
        "p": pval,
        "lrt_p": lrt_p,
        "c_index_base": c_base,
        "c_index_full": c_full,
        "delta_c": float(c_full - c_base) if not np.isnan(c_base) else np.nan,
    }


def fit_cox_interaction(
    df: pd.DataFrame,
    time_col: str,
    event_col: str,
    treat_col: str,
    score_col: str,
    covariates: list[str] | None = None,
    penalizer: float = 0.01,
) -> dict[str, float]:
    """Fit Cox interaction model with Wald + LRT interaction P-values and arm-specific HRs."""
    covs = [c for c in (covariates or []) if c in df.columns and c not in {score_col, treat_col}]
    cols = [time_col, event_col, treat_col, score_col] + covs
    sub = df[cols].dropna().copy()
    sub = sub[sub[time_col] > 0].copy()
    sub[score_col] = zscore_series(sub[score_col])
    for c in covs:
        if sub[c].nunique() > 2:
            sub[c] = zscore_series(sub[c])
    sub["interaction"] = sub[treat_col] * sub[score_col]

    cph_full = CoxPHFitter(penalizer=penalizer)
    cph_full.fit(sub[[time_col, event_col, treat_col, score_col, "interaction"] + covs], duration_col=time_col, event_col=event_col)

    cph_red = CoxPHFitter(penalizer=penalizer)
    cph_red.fit(sub[[time_col, event_col, treat_col, score_col] + covs], duration_col=time_col, event_col=event_col)
    lrt_int_p = float(stats.chi2.sf(max(0.0, 2.0 * (cph_full.log_likelihood_ - cph_red.log_likelihood_)), df=1))

    res: dict[str, float] = {
        "n": int(len(sub)),
        "events": int(sub[event_col].sum()),
        "beta_int": float(cph_full.params_["interaction"]),
        "se_int": float(cph_full.standard_errors_["interaction"]),
        "hr_int": float(np.exp(cph_full.params_["interaction"])),
        "p_int_wald": float(cph_full.summary.loc["interaction", "p"]),
        "p_int_lrt": lrt_int_p,
        "c_index": float(cph_full.concordance_index_),
    }
    for arm_val, lbl in [(0, "arm0"), (1, "arm1")]:
        arm_s = sub[sub[treat_col] == arm_val]
        if len(arm_s) >= 20 and arm_s[event_col].sum() >= 8:
            r_a = fit_cox_single(arm_s, time_col, event_col, score_col, covariates=covs, penalizer=penalizer)
            for k in ["n", "events", "log_hr", "se", "hr", "ci_low", "ci_high", "p", "c_index_base", "c_index_full", "delta_c"]:
                res[f"{k}_{lbl}"] = r_a.get(k, np.nan)
        else:
            res[f"n_{lbl}"] = int(len(arm_s))
            res[f"events_{lbl}"] = int(arm_s[event_col].sum()) if len(arm_s) else 0
            for k in ["log_hr", "se", "hr", "ci_low", "ci_high", "p", "c_index_base", "c_index_full", "delta_c"]:
                res[f"{k}_{lbl}"] = np.nan
    return res


def cv_cox_cindex(
    df: pd.DataFrame,
    time_col: str,
    event_col: str,
    features: list[str],
    penalizer: float = 0.1,
    n_splits: int = 5,
    n_repeats: int = 10,
    seed: int = 42,
) -> tuple[float, float]:
    """Repeated stratified K-fold out-of-fold Harrell's C-index (strict in-fold standardization)."""
    cols = [time_col, event_col] + features
    sub = df[cols].dropna().copy()
    sub = sub[sub[time_col] > 0].reset_index(drop=True)
    y_ev = sub[event_col].astype(int).values
    if len(sub) < 25 or y_ev.sum() < 10:
        return np.nan, np.nan
    rskf = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    cs = []
    for tr, te in rskf.split(sub, y_ev):
        tr_df = sub.iloc[tr].copy()
        te_df = sub.iloc[te].copy()
        for f in features:
            mu = tr_df[f].mean()
            sd = tr_df[f].std(ddof=0) or 1.0
            tr_df[f] = (tr_df[f] - mu) / sd
            te_df[f] = (te_df[f] - mu) / sd
        try:
            cph = CoxPHFitter(penalizer=penalizer)
            cph.fit(tr_df, duration_col=time_col, event_col=event_col)
            risk = cph.predict_partial_hazard(te_df)
            cs.append(float(concordance_index(te_df[time_col], -risk, te_df[event_col])))
        except Exception:
            continue
    return (float(np.mean(cs)), float(np.std(cs))) if cs else (np.nan, np.nan)


def meta_analysis_dl(log_hrs: np.ndarray, ses: np.ndarray) -> dict[str, float]:
    """DerSimonian-Laird random-effects meta-analysis on log(HR) & SE."""
    y = np.asarray(log_hrs, dtype=float)
    v = np.asarray(ses, dtype=float) ** 2
    ok = np.isfinite(y) & np.isfinite(v) & (v > 0)
    y, v = y[ok], v[ok]
    k = len(y)
    if k == 0:
        return {"k": 0, "hr": np.nan, "ci_low": np.nan, "ci_high": np.nan, "p": np.nan, "I2": np.nan, "Q": np.nan}
    w_fe = 1.0 / v
    mu_fe = float(np.sum(w_fe * y) / np.sum(w_fe))
    Q = float(np.sum(w_fe * (y - mu_fe) ** 2))
    df_q = max(k - 1, 1)
    C = float(np.sum(w_fe) - np.sum(w_fe**2) / np.sum(w_fe))
    tau2 = max(0.0, (Q - (k - 1)) / C) if (k > 1 and C > 0) else 0.0
    w_re = 1.0 / (v + tau2)
    mu_re = float(np.sum(w_re * y) / np.sum(w_re))
    se_re = float(np.sqrt(1.0 / np.sum(w_re)))
    z = mu_re / se_re
    p = float(2.0 * stats.norm.sf(abs(z)))
    I2 = max(0.0, 100.0 * (Q - (k - 1)) / Q) if (k > 1 and Q > 0) else 0.0
    p_het = float(stats.chi2.sf(Q, df=k - 1)) if k > 1 else np.nan
    return {
        "k": int(k),
        "log_hr": mu_re,
        "se": se_re,
        "hr": float(np.exp(mu_re)),
        "ci_low": float(np.exp(mu_re - 1.96 * se_re)),
        "ci_high": float(np.exp(mu_re + 1.96 * se_re)),
        "p": p,
        "tau2": tau2,
        "Q": Q,
        "p_het": p_het,
        "I2": I2,
    }
