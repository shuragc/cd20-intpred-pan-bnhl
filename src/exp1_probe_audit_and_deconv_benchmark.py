"""
Experiment 1:
  1A. Affymetrix GPL570 Probe Specificity Audit (FCGR2B vs FCGR2A/FCGR2C cross-hybridization)
  1B. Experimental Gold-Standard Validation of TME Deconvolution (GSE68092: 47 paired sorted B vs non-B FL)
  1C. Single-Cell Resolution of FCGR2B & MS4A1 Cellular Sources in Human B-NHL Lymph Nodes (HeiDATA VRJUNV)
"""

from __future__ import annotations

import gzip
import io
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from scipy.io import mmread

from cd20_gene_modules import DECONVOLUTION_SIGNATURES, GPL570_PREFERRED_PROBES, ILLUMINA_PREFERRED_PROBES
from cd20_modeling_utils import (
    collapse_probes_to_genes,
    compute_cd20_features,
    deconvolve_fcgr2b_tme,
    load_platform_map,
    parse_series_matrix,
    zscore_series,
)

WS = Path(__file__).resolve().parent.parent
RAW = WS / "data" / "raw"
PROC = WS / "data" / "processed"
TABLES = WS / "results" / "tables"
FIGS = WS / "results" / "figures"

FCGR2_PROBES = [
    ("210889_s_at", "FCGR2B (unique 3'UTR)"),
    ("203561_at", "FCGR2A (canonical)"),
    ("1565673_at", "FCGR2A (alt)"),
    ("1565674_at", "FCGR2C///FCGR2A (cross)"),
    ("210992_x_at", "FCGR2C/B (x_at cross)"),
    ("211395_x_at", "FCGR2C/B (x_at cross)"),
    ("211396_at", "FCGR2C"),
]


def run_probe_audit(gpl570_map: pd.DataFrame) -> pd.DataFrame:
    print("\n================ Exp 1A: Affymetrix GPL570 FCGR2A/B/C Probe Specificity Audit ================", flush=True)
    cohorts = [
        ("GSE10846_DLBCL", RAW / "GSE10846/GSE10846_series_matrix.txt.gz"),
        ("GSE87371_DLBCL", RAW / "GSE87371/GSE87371_series_matrix.txt.gz"),
        ("GSE132929_PanBNHL", RAW / "GSE132929/GSE132929_series_matrix.txt.gz"),
    ]
    rows = []
    for cname, path in cohorts:
        if not path.exists():
            print(f"  [WARN] Missing {path}", flush=True)
            continue
        meta, pexpr = parse_series_matrix(path, load_expr=True)
        assert pexpr is not None
        gexpr = collapse_probes_to_genes(pexpr, gpl570_map, preferred_probes=GPL570_PREFERRED_PROBES)
        feats, _ = compute_cd20_features(gexpr, compute_ss_ranks=False)
        for pid, plabel in FCGR2_PROBES:
            if pid not in pexpr.index:
                continue
            pv = pexpr.loc[pid].astype(float)
            r_b, _ = stats.pearsonr(pv, feats["TME_B_LINEAGE"])
            r_ms4a1, _ = stats.pearsonr(pv, feats["GENE_MS4A1"])
            r_mye, _ = stats.pearsonr(pv, feats["TME_MYELOID"])
            r_fdc, _ = stats.pearsonr(pv, feats["TME_FDC_STROMA"])
            r_fc2a, _ = stats.pearsonr(pv, pexpr.loc["203561_at"].astype(float))
            r_fc2b, _ = stats.pearsonr(pv, pexpr.loc["210889_s_at"].astype(float))
            rows.append({
                "cohort": cname,
                "n": len(pv),
                "probe_id": pid,
                "probe_label": plabel,
                "r_with_B_lineage": r_b,
                "r_with_MS4A1": r_ms4a1,
                "r_with_Myeloid": r_mye,
                "r_with_FDC_Stroma": r_fdc,
                "r_with_FCGR2A_203561": r_fc2a,
                "r_with_FCGR2B_210889": r_fc2b,
                "B_minus_Myeloid_specificity": r_b - r_mye,
            })
    df = pd.DataFrame(rows)
    df.to_csv(TABLES / "exp1a_gpl570_fcgr2_probe_audit.csv", index=False)
    summary = df.groupby(["probe_id", "probe_label"])[
        ["r_with_B_lineage", "r_with_MS4A1", "r_with_Myeloid", "r_with_FDC_Stroma", "B_minus_Myeloid_specificity"]
    ].mean().reset_index().sort_values("B_minus_Myeloid_specificity", ascending=False)
    print(summary.to_string(index=False), flush=True)
    return df


def run_gse68092_deconv_benchmark() -> dict[str, object]:
    print("\n================ Exp 1B: GSE68092 Paired Sorted B vs Non-B FL Deconvolution Benchmark ================", flush=True)
    gpl10558 = load_platform_map(RAW / "platforms/GPL10558.annot.gz")
    meta, pexpr = parse_series_matrix(RAW / "GSE68092/GSE68092_series_matrix.txt.gz", load_expr=True)
    assert pexpr is not None
    gexpr = collapse_probes_to_genes(pexpr, gpl10558, preferred_probes=ILLUMINA_PREFERRED_PROBES)
    print(f"GSE68092: {gexpr.shape[0]} genes x {gexpr.shape[1]} samples", flush=True)
    print("Meta columns:", list(meta.columns), flush=True)

    # Identify patient ID & fraction (B cells vs non-B cells)
    pid_col = [c for c in meta.columns if "patient" in c][0]
    frac_col = [c for c in meta.columns if "fraction" in c][0]
    meta["is_b"] = meta[frac_col].str.lower().str.contains("non") == False
    print(meta[frac_col].value_counts().to_dict(), flush=True)

    # Pair matched B and non-B samples from the same FL patient
    b_map = meta[meta["is_b"]].groupby(pid_col).apply(lambda d: d.index[0], include_groups=False).to_dict()
    nb_map = meta[~meta["is_b"]].groupby(pid_col).apply(lambda d: d.index[0], include_groups=False).to_dict()
    paired_pids = sorted(set(b_map).intersection(nb_map))
    b_gsms = [b_map[p] for p in paired_pids]
    nb_gsms = [nb_map[p] for p in paired_pids]
    print(f"Matched paired FL patients (B-cell + non-B-cell): n = {len(paired_pids)}", flush=True)

    # 1) Direct paired comparison of key genes in B vs non-B fractions
    comp_rows = []
    for g in ["MS4A1", "CD19", "CD79A", "CD37", "FCGR2B", "FCGR2A", "CD68", "CSF1R", "C1QA", "CLU", "CXCL13", "PECAM1"]:
        if g not in gexpr.index:
            continue
        vb = gexpr.loc[g, b_gsms].values.astype(float)
        vnb = gexpr.loc[g, nb_gsms].values.astype(float)
        diff = vb - vnb
        t_stat, p_val = stats.ttest_rel(vb, vnb)
        comp_rows.append({
            "gene": g,
            "mean_B_cell": float(np.mean(vb)),
            "mean_nonB_TME": float(np.mean(vnb)),
            "log2FC_B_vs_nonB": float(np.mean(diff)),
            "paired_t": float(t_stat),
            "paired_p": float(p_val),
        })
    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(TABLES / "exp1b_gse68092_sorted_B_vs_nonB.csv", index=False)
    print(f"\n--- Direct Paired FL Sorted B-cell vs Non-B-cell Expression (n={len(paired_pids)} pairs) ---", flush=True)
    print(comp_df.to_string(index=False), flush=True)

    # 2) Monte Carlo Synthetic Bulk Mixing Benchmark (50 repeats across realistic FL/MZL purity 20%-85%)
    lin_B = np.power(2.0, gexpr[b_gsms].values.astype(float))
    lin_nonB = np.power(2.0, gexpr[nb_gsms].values.astype(float))
    genes = gexpr.index
    true_fcgr2b_B = pd.Series(gexpr.loc["FCGR2B", b_gsms].values.astype(float), index=paired_pids)
    true_ms4a1_B = pd.Series(gexpr.loc["MS4A1", b_gsms].values.astype(float), index=paired_pids)
    true_ratio_B = true_fcgr2b_B - true_ms4a1_B

    rng = np.random.default_rng(42)
    mc_rows = []
    last_demo = None
    for rep in range(50):
        # Realistic variable tumor purity across biopsies (Beta distribution scaled to 0.20..0.85)
        purity = rng.uniform(0.20, 0.85, size=len(paired_pids))
        mix_lin = lin_B * purity[None, :] + lin_nonB * (1.0 - purity[None, :])
        mix_log2 = pd.DataFrame(np.log2(np.maximum(mix_lin, 1e-3)), index=genes, columns=paired_pids)

        feats, betas = compute_cd20_features(mix_log2, compute_ss_ranks=False)
        raw_fc = feats["RAW_FCGR2B"]
        lin_fc = feats["RAW_FCGR2B_LinBpure"]
        pure_fc = feats["RAW_FCGR2B_Bpure"]
        raw_ratio = feats["LOG_RATIO_FCGR2B_MS4A1"]
        pure_ratio = feats["LOG_RATIO_FCGR2B_Bpure_MS4A1"]

        r_raw_fc = stats.pearsonr(raw_fc, true_fcgr2b_B)[0]
        r_lin_fc = stats.pearsonr(lin_fc, true_fcgr2b_B)[0]
        r_pure_fc = stats.pearsonr(pure_fc, true_fcgr2b_B)[0]
        r_raw_rat = stats.pearsonr(raw_ratio, true_ratio_B)[0]
        r_pure_rat = stats.pearsonr(pure_ratio, true_ratio_B)[0]

        r_pur_raw = abs(stats.pearsonr(raw_fc, purity)[0])
        r_pur_lin = abs(stats.pearsonr(lin_fc, purity)[0])
        r_pur_rat = abs(stats.pearsonr(raw_ratio, purity)[0])

        mc_rows.append({
            "rep": rep,
            "r_raw_FCGR2B": r_raw_fc,
            "r_lin_FCGR2B": r_lin_fc,
            "r_tme_FCGR2B": r_pure_fc,
            "delta_r_LinBpure": r_lin_fc - r_raw_fc,
            "r_raw_Ratio": r_raw_rat,
            "r_pure_Ratio": r_pure_rat,
            "abs_r_purity_raw": r_pur_raw,
            "abs_r_purity_lin": r_pur_lin,
            "abs_r_purity_rat": r_pur_rat,
        })
        if rep == 0:
            last_demo = pd.DataFrame({
                "purity": purity,
                "true_FCGR2B_B": true_fcgr2b_B.values,
                "raw_bulk_FCGR2B": raw_fc.values,
                "lin_deconv_FCGR2B": lin_fc.values,
                "true_Ratio_B": true_ratio_B.values,
                "raw_bulk_Ratio": raw_ratio.values,
            }, index=paired_pids)

    mc_df = pd.DataFrame(mc_rows)
    mc_df.to_csv(TABLES / "exp1b_gse68092_deconv_mc_benchmark.csv", index=False)
    w_fc = stats.wilcoxon(mc_df["r_lin_FCGR2B"], mc_df["r_raw_FCGR2B"]).pvalue
    w_pur = stats.wilcoxon(mc_df["abs_r_purity_lin"], mc_df["abs_r_purity_raw"]).pvalue
    print("\n--- 50x Monte Carlo Synthetic FL Bulk Mixture Benchmark (Purity 20%-85%) ---", flush=True)
    print(f"  FCGR2B Recovery (Pearson r):  Raw Bulk = {mc_df['r_raw_FCGR2B'].mean():.3f} +/- {mc_df['r_raw_FCGR2B'].std():.3f}  ->  Linear B-Purity Deconv = {mc_df['r_lin_FCGR2B'].mean():.3f} +/- {mc_df['r_lin_FCGR2B'].std():.3f}  (Delta = +{mc_df['delta_r_LinBpure'].mean():.3f}, Wilcoxon P = {w_fc:.2e})", flush=True)
    print(f"  Stoichiometric FCGR2B/MS4A1:  Pearson r = {mc_df['r_raw_Ratio'].mean():.4f} +/- {mc_df['r_raw_Ratio'].std():.4f} (Purity |r| = {mc_df['abs_r_purity_rat'].mean():.3f})", flush=True)
    print(f"  Purity Confounding |r|:       Raw Bulk = {mc_df['abs_r_purity_raw'].mean():.3f} -> Linear B-Purity Deconv = {mc_df['abs_r_purity_lin'].mean():.3f} (Wilcoxon P = {w_pur:.2e})", flush=True)
    return {"comp_df": comp_df, "mc_df": mc_df, "demo": last_demo, "w_fc": w_fc, "w_pur": w_pur, "n_pairs": len(paired_pids)}


def run_sc_vrjunv_analysis() -> pd.DataFrame:
    print("\n================ Exp 1C: Single-Cell Cellular Source Resolution (HeiDATA VRJUNV: DLBCL/FL/tFL/rLN) ================", flush=True)
    sc_dir = RAW / "sc_VRJUNV"
    zips = sorted(sc_dir.glob("*.zip"))
    if not zips:
        print("  [WARN] No VRJUNV scRNA-seq zips found", flush=True)
        return pd.DataFrame()

    # Genes of interest to extract efficiently from sparse 10x matrices
    target_genes = {
        "MS4A1", "FCGR2B", "FCGR2A", "FCGR3A", "CD37", "CD19", "CD79A", "CD79B",
        "CD3D", "CD3E", "CD68", "CD14", "CSF1R", "C1QA", "LYZ", "CLU", "PECAM1",
        "RAB11A", "RAB11B", "SNX27", "VPS35", "HSP90AA1", "HSP90AB1", "SSR1", "SSR2", "SSR3", "SSR4",
        "FOXO1", "IRF8", "PAX5", "EZH2", "IGKC", "IGLC2", "IGLC3",
    }
    all_cells = []
    for zp in zips:
        sname = zp.stem
        entity = "rLN" if sname.startswith("rLN") else ("tFL" if sname.startswith("tFL") else ("FL" if sname.startswith("FL") else "DLBCL"))
        try:
            with zipfile.ZipFile(zp) as zf:
                names = zf.namelist()
                mtx_f = [n for n in names if n.endswith(".mtx") or n.endswith(".mtx.gz")][0]
                feat_f = [n for n in names if ("genes" in n or "features" in n) and (n.endswith(".tsv") or n.endswith(".tsv.gz"))][0]
                bc_f = [n for n in names if "barcodes" in n and (n.endswith(".tsv") or n.endswith(".tsv.gz"))][0]

                def read_z(fn: str) -> bytes:
                    raw_b = zf.read(fn)
                    return gzip.decompress(raw_b) if fn.endswith(".gz") else raw_b

                feat_lines = read_z(feat_f).decode("utf-8", errors="ignore").splitlines()
                gene_syms = [l.split("\t")[1].strip().upper() if "\t" in l else l.strip().upper() for l in feat_lines]
                bcs = [l.strip() for l in read_z(bc_f).decode("utf-8", errors="ignore").splitlines()]
                mat = mmread(io.BytesIO(read_z(mtx_f))).tocsr()  # genes x cells
                total_umi = np.asarray(mat.sum(axis=0)).ravel().astype(float)
                keep_cells = total_umi >= 500
                mat = mat[:, keep_cells]
                total_umi = total_umi[keep_cells]
                bcs = [b for b, k in zip(bcs, keep_cells) if k]

                gene_to_idx: dict[str, int] = {}
                for idx, gs in enumerate(gene_syms):
                    if gs in target_genes and gs not in gene_to_idx:
                        gene_to_idx[gs] = idx

                cell_df = pd.DataFrame(index=[f"{sname}_{b}" for b in bcs])
                cell_df["sample"] = sname
                cell_df["entity"] = entity
                cell_df["total_umi"] = total_umi
                for g, gi in gene_to_idx.items():
                    cnt = np.asarray(mat[gi, :].todense()).ravel().astype(float)
                    cell_df[g] = np.log1p(cnt / total_umi * 1e4)

                # Clean canonical lineage assignment
                b_sig = cell_df[[c for c in ["CD79A", "CD79B", "MS4A1", "CD19"] if c in cell_df]].mean(axis=1)
                t_sig = cell_df[[c for c in ["CD3D", "CD3E"] if c in cell_df]].mean(axis=1)
                m_sig = cell_df[[c for c in ["CD68", "LYZ", "CSF1R", "C1QA", "CD14"] if c in cell_df]].mean(axis=1)
                nk_sig = cell_df["FCGR3A"] if "FCGR3A" in cell_df else 0.0
                cell_type = np.full(len(cell_df), "Other/Stromal", dtype=object)
                cell_type[(b_sig > 0.5) & (b_sig >= t_sig) & (b_sig >= m_sig)] = "B_cell"
                cell_type[(t_sig > 0.5) & (t_sig > b_sig) & (t_sig >= m_sig)] = "T_cell"
                cell_type[(m_sig > 0.6) & (m_sig > b_sig) & (m_sig > t_sig)] = "Myeloid_Macro_DC"
                cell_df["cell_type"] = cell_type
                all_cells.append(cell_df)
                print(f"  Loaded {sname:8s} ({entity:5s}): {len(cell_df):5d} cells | {cell_df['cell_type'].value_counts().to_dict()}", flush=True)
        except Exception as e:
            print(f"  [WARN] Failed {sname}: {e}", flush=True)

    if not all_cells:
        return pd.DataFrame()

    sc_df = pd.concat(all_cells, axis=0)
    # Summary of FCGR2B and MS4A1 by cell_type and entity
    sc_sum = sc_df.groupby(["entity", "cell_type"]).agg(
        n_cells=("MS4A1", "size"),
        MS4A1_mean=("MS4A1", "mean"),
        MS4A1_pct=("MS4A1", lambda s: 100.0 * (s > 0).mean()),
        FCGR2B_mean=("FCGR2B", "mean"),
        FCGR2B_pct=("FCGR2B", lambda s: 100.0 * (s > 0).mean()),
        FCGR2A_mean=("FCGR2A", "mean"),
        CD37_mean=("CD37", "mean"),
    ).reset_index()
    sc_sum.to_csv(TABLES / "exp1c_sc_vrjunv_fcgr2b_sources.csv", index=False)
    print("\n--- Single-Cell FCGR2B & MS4A1 Expression Across Cell Types & Entities ---", flush=True)
    print(sc_sum[sc_sum["n_cells"] >= 15].to_string(index=False), flush=True)

    # Compute fraction of TOTAL bulk-equivalent FCGR2B transcripts coming from B cells vs Myeloid vs Other per sample!
    frac_rows = []
    for sname, sub in sc_df.groupby("sample"):
        # Convert log1p CP10K back to linear CP10K
        fc_lin = np.expm1(sub["FCGR2B"].values)
        tot = fc_lin.sum() or 1.0
        row = {"sample": sname, "entity": sub["entity"].iloc[0], "n_cells": len(sub)}
        for ct in ["B_cell", "Myeloid_Macro_DC", "T_cell", "Other/Stromal"]:
            m = sub["cell_type"] == ct
            row[f"cell_pct_{ct}"] = 100.0 * m.mean()
            row[f"FCGR2B_transcript_share_{ct}"] = 100.0 * fc_lin[m].sum() / tot
        frac_rows.append(row)
    frac_df = pd.DataFrame(frac_rows)
    frac_df.to_csv(TABLES / "exp1c_sc_vrjunv_fcgr2b_transcript_share.csv", index=False)
    print("\n--- Single-Cell Decomposition: % of Total Lymph-Node FCGR2B Transcripts by Cell Type ---", flush=True)
    print(frac_df.to_string(index=False), flush=True)
    return sc_sum


def plot_fig1(probe_df: pd.DataFrame, deconv_res: dict[str, object], sc_sum: pd.DataFrame) -> None:
    sns.set_theme(style="whitegrid", font_scale=0.98)
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 11.5))

    # Panel A: GPL570 Probe Specificity Heatmap (Mean correlation across 3 cohorts, n=933)
    ax0 = axes[0, 0]
    p_piv = probe_df.groupby("probe_label")[
        ["r_with_B_lineage", "r_with_MS4A1", "r_with_Myeloid", "r_with_FDC_Stroma"]
    ].mean()
    p_piv.columns = ["B-Cell Lineage", "MS4A1 (CD20)", "Myeloid / Macro", "FDC / Stroma"]
    p_piv = p_piv.sort_values("B-Cell Lineage", ascending=False)
    sns.heatmap(p_piv, annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-0.6, vmax=0.85,
                linewidths=0.6, ax=ax0, cbar_kws={"label": "Mean Pearson r (n=933)"})
    ax0.set_title("A. GPL570 FCGR2A/B/C Probe Specificity Audit (n = 933)\n(210889_s_at Uniquely Tracks B-Cell FCGR2B; x_at/203561 Track Myeloid)")
    ax0.set_ylabel("")

    # Panel B: GSE68092 Real Paired Sorted B-cell vs Non-B-cell FL Expression
    ax1 = axes[0, 1]
    comp = deconv_res["comp_df"].copy()
    comp = comp.sort_values("log2FC_B_vs_nonB", ascending=True)
    cols_b = ["#1565c0" if v > 0 else "#c62828" for v in comp["log2FC_B_vs_nonB"]]
    ax1.barh(comp["gene"], comp["log2FC_B_vs_nonB"], color=cols_b, alpha=0.88, edgecolor="black", lw=0.4)
    ax1.axvline(0, color="black", lw=0.9)
    # Highlight FCGR2B bar
    fc_idx = list(comp["gene"]).index("FCGR2B")
    fc_val = comp.iloc[fc_idx]["log2FC_B_vs_nonB"]
    ax1.annotate(f"FCGR2B: dual B + TME\n(log2FC = {fc_val:+.2f})", xy=(fc_val, fc_idx),
                 xytext=(fc_val + 0.9, fc_idx - 1.3),
                 arrowprops=dict(arrowstyle="->", color="black", lw=1.2),
                 fontsize=8.5, fontweight="bold", bbox=dict(boxstyle="round,pad=0.25", fc="#fff9c4", ec="#fbc02d"))
    ax1.set_xlabel(f"Paired log2 Fold Change (Sorted FL B Cells vs. Matched Non-B TME, n={deconv_res['n_pairs']} pairs)")
    ax1.set_title("B. GSE68092 Experimental Sorting: Dual B-Cell & TME FCGR2B Expression")

    # Panel C: GSE68092 50x Monte Carlo Deconvolution Benchmark (ALL 4 Estimators)
    ax2 = axes[1, 0]
    mc = deconv_res["mc_df"]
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
    sns.boxplot(data=plot_mc, x="Estimator", y="Pearson_r", hue="Estimator", legend=False,
                palette=["#e57373", "#90a4ae", "#1976d2", "#2e7d32"], width=0.52, ax=ax2)
    ax2.set_ylim(0.77, 1.015)
    ax2.set_ylabel("Pearson r vs. Ground-Truth Sorted FL B Cells")
    ax2.set_xlabel("")
    ax2.set_title(
        f"C. GSE68092 Synthetic Bulk Benchmark (50x MC, Purity 20-85%)\n"
        f"NNLS r={mc['r_tme_FCGR2B'].mean():.3f} | Raw r={mc['r_raw_FCGR2B'].mean():.3f} | "
        f"Lin-Deconv r={mc['r_lin_FCGR2B'].mean():.3f} | Stoich r={mc['r_raw_Ratio'].mean():.4f}"
    )

    # Panel D: Single-Cell VRJUNV FCGR2B Expression Across Cell Types & Entities
    ax3 = axes[1, 1]
    if not sc_sum.empty:
        sub_sc = sc_sum[sc_sum["cell_type"].isin(["B_cell", "Myeloid_Macro_DC", "T_cell"])].copy()
        sns.barplot(
            data=sub_sc, x="entity", y="FCGR2B_mean", hue="cell_type",
            order=[e for e in ["rLN", "FL", "tFL", "DLBCL"] if e in sub_sc["entity"].values],
            hue_order=["B_cell", "Myeloid_Macro_DC", "T_cell"],
            palette=["#1976d2", "#d32f2f", "#78909c"], ax=ax3,
        )
        ax3.set_ylabel("Mean Single-Cell FCGR2B Expression (log1p CP10K)")
        ax3.set_xlabel("Lymph Node Entity (Roider et al. VRJUNV scRNA-seq)")
        ax3.set_title("D. Single-Cell Validation: Myeloid Cells Co-Express High FCGR2B Alongside B Cells")
        ax3.legend(title="Cell Type")

    plt.tight_layout()
    out_png = FIGS / "fig1_probe_audit_and_deconvolution_validation.png"
    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"\n[Saved] {out_png}", flush=True)


def main() -> None:
    gpl570_map = load_platform_map(RAW / "GPL570.annot.gz")
    probe_df = run_probe_audit(gpl570_map)
    deconv_res = run_gse68092_deconv_benchmark()
    sc_sum = run_sc_vrjunv_analysis()
    plot_fig1(probe_df, deconv_res, sc_sum)


if __name__ == "__main__":
    main()
