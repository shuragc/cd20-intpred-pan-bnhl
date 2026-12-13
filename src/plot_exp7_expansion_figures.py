"""
Generate publication-grade 300-DPI Figures 7 and 8 from verified Experiment 7 CSV outputs
(zero overlapping text, clean typography, staged into artifact directory):
  - Figure 7: Expanded 8-Entity Pan-B-NHL CD20 Internalization Atlas & Subtype-Specific Biology
  - Figure 8: Expanded Multi-Subtype Clinical Replication, Microenvironmental Convergence,
              FFPE Technical Reproducibility & 12-Arm Pan-B-NHL Meta-Analysis
"""

from __future__ import annotations

import shutil
from pathlib import Path

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

WS = Path(__file__).resolve().parent.parent
PROC = WS / "data" / "processed"
TABLES = WS / "results" / "tables"
FIGS = WS / "results" / "figures"
ARTIFACT_DIR = WS / "results" / "figures"
FIGS.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.0,
    "axes.titlesize": 10.4,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.labelsize": 8.3,
    "ytick.labelsize": 8.3,
    "legend.fontsize": 7.8,
    "figure.dpi": 300,
    "savefig.dpi": 300,
})


def build_figure7() -> Path:
    fig = plt.figure(figsize=(15.0, 11.2), facecolor="white")
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.34, wspace=0.30, height_ratios=[1.12, 1.0])

    # =========================================================================
    # PANEL A: Ranked 8-Entity Cohort-Free Pan-B-NHL CD20 Internalization Atlas
    #          (Zero-Overlap Horizontal Median + IQR Lollipop Chart)
    # =========================================================================
    axA = fig.add_subplot(gs[0, 0])
    atlas = pd.read_csv(TABLES / "exp7g_unified_8entity_pan_bnhl_atlas.csv")

    sel_rows = [
        ("MM (CD138+ PC)", "GSE6691", "MM Plasma (GSE6691, n=12)", "#4C1D95"),
        ("WM (CD138+ PC-clone)", "GSE6691", "WM CD138+ PC (GSE6691, n=10)", "#6D28D9"),
        ("WM (CD138+ PC-clone)", "GSE9656", "WM CD138+ PC (GSE9656, n=27)", "#7C3AED"),
        ("CLL (PBMC)", "GSE50006", "CLL PBMC (GSE50006, n=188)", "#9333EA"),
        ("CLL (Purified)", "GSE79196", "CLL Purified (GSE79196, n=54)", "#A855F7"),
        ("WM (CD19+ B-clone)", "GSE171739", "WM CD19+ B (GSE171739, n=36)", "#8B5CF6"),
        ("Healthy CD19+ B (PB)", "GSE50006", "Healthy Normal B (GSE50006, n=32)", "#16A34A"),
        ("MCL (LLMPP)", "GSE93291", "MCL Nodal (GSE93291, n=123)", "#B91C1C"),
        ("SMZL (Splenic)", "GSE35348", "SMZL Splenic (GSE35348, n=27)", "#DC2626"),
        ("FL (PRIMA RCT)", "GSE93261", "FL PRIMA RCT (GSE93261, n=149)", "#0D9488"),
        ("EMZL (Ocular MALT)", "GSE216340", "EMZL Ocular MALT (GSE216340, n=17)", "#EF4444"),
        ("MZL (Nodal)", "GSE132929", "MZL Nodal (GSE132929, n=23)", "#DC2626"),
        ("MCL (Nodal)", "GSE132929", "MCL Nodal (GSE132929, n=43)", "#B91C1C"),
        ("DLBCL-ABC", "GSE132929", "DLBCL-ABC (GSE132929, n=42)", "#D97706"),
        ("DLBCL-GCB", "GSE132929", "DLBCL-GCB (GSE132929, n=53)", "#2563EB"),
        ("Burkitt (mBL)", "GSE4475", "Burkitt mBL (GSE4475, n=44)", "#0369A1"),
        ("Burkitt (BL)", "GSE132929", "Burkitt BL (GSE132929, n=59)", "#0284C7"),
    ]

    recs = []
    for elbl, cid, disp, col in sel_rows:
        m = atlas[(atlas["entity_label"] == elbl) & (atlas["cohort"] == cid)]
        if not m.empty:
            r = m.iloc[0]
            recs.append((
                disp, float(r["med_CD20_IRS_SingleSample"]), float(r["iqr_CD20_IRS_SingleSample"]),
                float(r["med_SSRANK_FCGR2B"]), float(r["med_SSRANK_MS4A1"]), col,
            ))

    y_pos = np.arange(len(recs))[::-1]
    axA.axvspan(0.0, 0.90, color="#FEF2F2", alpha=0.55, zorder=0)
    axA.axvline(0.0, ls="--", color="#991B1B", lw=1.0, alpha=0.8, zorder=1)
    axA.axvline(-0.142, ls=":", color="#15803D", lw=1.1, alpha=0.8, zorder=1)
    axA.text(-0.135, 0.35, "Normal B ref", fontsize=7.0, color="#15803D", fontweight="bold", rotation=90, va="bottom")

    for yi, (disp, med, iqr, fc_r, ms_r, col) in zip(y_pos, recs):
        lo = med - iqr / 2.0
        hi = med + iqr / 2.0
        axA.plot([lo, hi], [yi, yi], color=col, lw=2.2, alpha=0.75, zorder=3)
        axA.scatter(med, yi, s=46, color=col, edgecolor="white", linewidth=0.9, zorder=4)
        axA.text(
            0.585, yi, f"F:{fc_r*100:.0f}% / C:{ms_r*100:.0f}%",
            va="center", ha="left", fontsize=6.9, color="#334155",
            fontweight="bold" if ("WM CD138" in disp or "CLL" in disp or "Burkitt" in disp) else "normal",
        )

    axA.text(0.585, len(recs) - 0.15, "FCGR2B / CD20\nRank Pct", fontsize=6.8, fontweight="bold", color="#1E293B", va="center")
    axA.set_yticks(y_pos)
    axA.set_yticklabels([r[0] for r in recs], fontsize=7.7)
    axA.set_xlim(-0.72, 0.90)
    axA.set_ylim(-0.7, len(recs) + 0.65)
    axA.set_xlabel("Cohort-Free CD20_IRS_SingleSample (Median ± IQR/2)")
    axA.set_title("A. Unified 8-Entity Pan-B-NHL Internalization Hierarchy", pad=10)
    axA.grid(True, axis="x", linestyle=":", alpha=0.35)

    # =========================================================================
    # PANEL B: WM Intra-Patient Paired CD19+ B vs CD138+ Plasma Escape (42 Pairs)
    # =========================================================================
    axB = fig.add_subplot(gs[0, 1])
    df171 = pd.read_csv(PROC / "clean_WM_GSE171739_features.csv", index_col=0)
    df66 = pd.read_csv(PROC / "clean_WM_GSE6691_features.csv", index_col=0)

    wm171 = df171[df171["diagnosis"] == "WM"].copy()
    p171_keys = sorted(wm171.groupby("pat_key")["cell_type"].nunique().loc[lambda s: s == 2].index.tolist())
    b171 = wm171[(wm171["pat_key"].isin(p171_keys)) & (wm171["cell_type"] == "CD19")].set_index("pat_key").loc[p171_keys]
    p171 = wm171[(wm171["pat_key"].isin(p171_keys)) & (wm171["cell_type"] == "CD138")].set_index("pat_key").loc[p171_keys]

    b66 = df66[df66["group"] == "WM_Bcell"].dropna(subset=["wm_pat_id"]).set_index("wm_pat_id")
    p66 = df66[df66["group"] == "WM_Plasma"].dropna(subset=["wm_pat_id"]).set_index("wm_pat_id")
    k66 = sorted(set(b66.index) & set(p66.index))
    b66, p66 = b66.loc[k66], p66.loc[k66]

    for idx_p in range(len(k66)):
        y0, y1 = float(b66["LOG_RATIO_FCGR2B_MS4A1"].iloc[idx_p]), float(p66["LOG_RATIO_FCGR2B_MS4A1"].iloc[idx_p])
        axB.plot([0, 1], [y0, y1], color="#7C3AED", alpha=0.45, lw=1.2)
    axB.scatter(np.zeros(len(k66)), b66["LOG_RATIO_FCGR2B_MS4A1"], color="#2563EB", s=34, edgecolor="white", zorder=4)
    axB.scatter(np.ones(len(k66)), p66["LOG_RATIO_FCGR2B_MS4A1"], color="#DC2626", s=34, edgecolor="white", zorder=4)
    axB.plot([0, 1], [b66["LOG_RATIO_FCGR2B_MS4A1"].median(), p66["LOG_RATIO_FCGR2B_MS4A1"].median()],
             color="#111827", lw=2.6, marker="D", ms=6, zorder=6)

    for idx_p in range(len(p171_keys)):
        y0, y1 = float(b171["LOG_RATIO_FCGR2B_MS4A1"].iloc[idx_p]), float(p171["LOG_RATIO_FCGR2B_MS4A1"].iloc[idx_p])
        col_l = "#7C3AED" if y1 > y0 else "#94A3B8"
        axB.plot([2.4, 3.4], [y0, y1], color=col_l, alpha=0.38, lw=1.0)
    axB.scatter(np.full(len(p171_keys), 2.4), b171["LOG_RATIO_FCGR2B_MS4A1"], color="#2563EB", s=26, edgecolor="white", zorder=4)
    axB.scatter(np.full(len(p171_keys), 3.4), p171["LOG_RATIO_FCGR2B_MS4A1"], color="#DC2626", s=26, edgecolor="white", zorder=4)
    axB.plot([2.4, 3.4], [b171["LOG_RATIO_FCGR2B_MS4A1"].median(), p171["LOG_RATIO_FCGR2B_MS4A1"].median()],
             color="#111827", lw=2.6, marker="D", ms=6, zorder=6)

    axB.axhline(0.0, ls="--", color="#64748B", lw=0.9, alpha=0.7)
    axB.axvline(1.7, ls=":", color="#CBD5E1", lw=1.1)
    axB.set_xticks([0, 1, 2.4, 3.4])
    axB.set_xticklabels(["WM CD19+\nB-Clone", "WM CD138+\nPC-Clone", "WM CD19+\nB-Clone", "WM CD138+\nPC-Clone"])
    axB.set_ylabel("log2(FCGR2B / MS4A1) Stoichiometry")
    axB.set_ylim(-2.9, 5.25)
    axB.set_title("B. WM Intra-Patient Dual-Clone Escape (42 Paired BM Biopsies)")

    axB.text(0.5, 5.05, "GSE6691 (GPL96, n=10 pairs)\nΔ = +2.42 log2 (10/10 up)\nWilcoxon P = 0.0020\nMS4A1 Δ = -3.52 (P = 0.0020)",
             ha="center", va="top", fontsize=7.6, bbox=dict(boxstyle="round,pad=0.3", fc="#F5F3FF", ec="#7C3AED", lw=0.85))
    axB.text(2.9, 5.05, "GSE171739 (GPL570, n=32 pairs)\nΔ = +0.38 log2 (66% up, P = 0.065)\nMS4A1 Δ = -1.12 (P = 1.5e-4)\nCD55/59/46 Δ = +1.20 SD (P = 0.0073)",
             ha="center", va="top", fontsize=7.6, bbox=dict(boxstyle="round,pad=0.3", fc="#F5F3FF", ec="#7C3AED", lw=0.85))
    axB.grid(True, axis="y", linestyle=":", alpha=0.35)

    # =========================================================================
    # PANEL C: CLL (n=188) vs Sorted Healthy Normal B Cells (n=32) [GSE50006]
    # =========================================================================
    axC = fig.add_subplot(gs[1, 0])
    df50 = pd.read_csv(PROC / "clean_CLL_GSE50006_vs_NormalB_features.csv", index_col=0)
    nb = df50[df50["group"] == "Normal_Bcell"]
    cll = df50[df50["group"] == "CLL"]

    metrics_c = [
        ("RAW_MS4A1", "MS4A1\n(CD20)", "Δ = -1.77\nP = 6.7e-14"),
        ("RAW_FCGR2B", "FCGR2B\n(Cis-Driver)", "Δ = +0.15\nP = 0.082"),
        ("LOG_RATIO_FCGR2B_MS4A1", "log2 Ratio\nFCGR2B / MS4A1", "Δ = +2.23\nP = 9.9e-15"),
    ]
    pos_nb = np.array([0.0, 2.2, 4.4])
    pos_cll = pos_nb + 0.72

    for i, (mcol, mlbl, ptxt) in enumerate(metrics_c):
        v_nb = nb[mcol].dropna().values
        v_cl = cll[mcol].dropna().values
        axC.boxplot([v_nb], positions=[pos_nb[i]], widths=0.52, patch_artist=True,
                    showfliers=False, medianprops=dict(color="#111827", lw=2.0),
                    boxprops=dict(facecolor="#BBF7D0", edgecolor="#15803D", lw=1.2),
                    whiskerprops=dict(color="#15803D"), capprops=dict(color="#15803D"))
        axC.boxplot([v_cl], positions=[pos_cll[i]], widths=0.52, patch_artist=True,
                    showfliers=False, medianprops=dict(color="#111827", lw=2.0),
                    boxprops=dict(facecolor="#E9D5FF", edgecolor="#7E22CE", lw=1.2),
                    whiskerprops=dict(color="#7E22CE"), capprops=dict(color="#7E22CE"))
        rng = np.random.default_rng(42 + i)
        axC.scatter(pos_nb[i] + rng.uniform(-0.14, 0.14, len(v_nb)), v_nb, color="#15803D", alpha=0.40, s=11, zorder=3)
        axC.scatter(pos_cll[i] + rng.uniform(-0.16, 0.16, len(v_cl)), v_cl, color="#7E22CE", alpha=0.22, s=8, zorder=3)
        top_y = max(np.percentile(v_nb, 97), np.percentile(v_cl, 97)) + 0.55
        axC.plot([pos_nb[i], pos_nb[i], pos_cll[i], pos_cll[i]], [top_y - 0.25, top_y, top_y, top_y - 0.25], color="#334155", lw=0.9)
        axC.text((pos_nb[i] + pos_cll[i]) / 2, top_y + 0.18, ptxt, ha="center", va="bottom", fontsize=7.6, fontweight="bold",
                 color="#991B1B" if "e-14" in ptxt or "e-15" in ptxt else "#475569")

    axC.axhline(0.0, ls="--", color="#64748B", lw=0.9, alpha=0.6)
    axC.set_xticks((pos_nb + pos_cll) / 2)
    axC.set_xticklabels([x[1] for x in metrics_c])
    axC.set_ylabel("log2 Expression / log2 Ratio (GPL570)")
    axC.set_ylim(-2.6, 15.9)
    axC.set_title("C. CLL Stoichiometric Inversion vs Healthy Normal B (GSE50006, N = 220)")
    axC.legend(handles=[
        Patch(facecolor="#BBF7D0", edgecolor="#15803D", label="Healthy CD19+ B (n=32)"),
        Patch(facecolor="#E9D5FF", edgecolor="#7E22CE", label="CLL PBMC (n=188)"),
    ], loc="lower left", frameon=True, facecolor="white", edgecolor="#CBD5E1")
    axC.grid(True, axis="y", linestyle=":", alpha=0.35)

    # =========================================================================
    # PANEL D: Ocular Adnexal EMZL/MALT vs Benign RLH/IOI [GSE216340 RNA-seq]
    # =========================================================================
    axD = fig.add_subplot(gs[1, 1])
    df216 = pd.read_csv(PROC / "clean_MZL_GSE216340_rnaseq_features.csv", index_col=0)
    ent_order = ["EMZL", "RLH", "IOI", "DLBCL"]
    ent_lbls = ["Ocular EMZL\n(MALT, n=17)", "Benign RLH\n(n=6)", "Benign IOI\n(n=4)", "Ocular DLBCL\n(n=3)"]
    ent_cols = ["#DC2626", "#16A34A", "#64748B", "#2563EB"]

    for idx_e, (ek, el, ec) in enumerate(zip(ent_order, ent_lbls, ent_cols)):
        vals = df216.loc[df216["entity"] == ek, "RAW_FCGR2B_Bpure"].dropna().values
        axD.boxplot([vals], positions=[idx_e], widths=0.50, patch_artist=True,
                    showfliers=False, medianprops=dict(color="#111827", lw=2.0),
                    boxprops=dict(facecolor=ec, alpha=0.28, edgecolor=ec, lw=1.3),
                    whiskerprops=dict(color=ec), capprops=dict(color=ec))
        rng = np.random.default_rng(100 + idx_e)
        axD.scatter(idx_e + rng.uniform(-0.14, 0.14, len(vals)), vals, color=ec, edgecolor="white", s=44, alpha=0.92, zorder=4)

    # Clean bracket & text well inside margins
    y_br = 8.55
    axD.plot([0, 0, 1, 1], [y_br - 0.18, y_br, y_br, y_br - 0.18], color="#1E293B", lw=1.1)
    axD.text(0.55, y_br + 0.14, "EMZL vs RLH: Δ = +1.47 log2 (2.8×)\nFCGR2B_Bpure P = 0.0059 | SS-IRS P = 0.0013",
             ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#991B1B")

    # Place B-Cell Intrinsic Proof callout cleanly in open upper-right space above IOI & DLBCL (y=6.5..9.5 is empty!)
    axD.text(
        2.50, 8.95,
        "B-Cell Intrinsic Proof:\nEMZL has LOWER Myeloid TME\nthan RLH (-0.64 vs +0.68 SD,\nMW P = 2.4e-4), confirming\nB-intrinsic FCGR2B surge\n(97.5th percentile)",
        fontsize=7.5, va="top", ha="center",
        bbox=dict(boxstyle="round,pad=0.35", fc="#FEF2F2", ec="#DC2626", lw=0.85),
    )
    axD.set_xticks(range(len(ent_order)))
    axD.set_xticklabels(ent_lbls)
    axD.set_xlim(-0.55, 3.55)
    axD.set_ylabel("Deconvolved FCGR2B_Bpure [log2(CPM+1)]")
    axD.set_ylim(3.4, 9.85)
    axD.set_title("D. Ocular Adnexal EMZL/MALT vs Benign RLH (GSE216340 RNA-seq)")
    axD.grid(True, axis="y", linestyle=":", alpha=0.35)

    out_path = FIGS / "fig7_expanded_8entity_wm_mzl_bl_cll_atlas.png"
    fig.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)
    pass  # Figures saved in results/figures/
    print(f"[Saved Figure 7] {out_path}", flush=True)
    return out_path


def build_figure8() -> Path:
    fig = plt.figure(figsize=(15.4, 11.0), facecolor="white")
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.42, wspace=0.36, height_ratios=[1.0, 1.08])

    # =========================================================================
    # PANEL A: Pooled Independent CLL Survival Meta-Analysis (N = 151, I2=0%)
    # =========================================================================
    axA = fig.add_subplot(gs[0, 0])
    cll_m = pd.read_csv(TABLES / "exp7f_cll_pooled_meta_n151.csv")
    sc_order = ["CD20_IRS_SingleSample", "CD20_IRS_Bpure", "STOICH_Bpure", "CD20_IntPred_ML", "GENE_MS4A1"]
    sc_labels = ["CD20_IRS_SingleSample", "CD20_IRS_Bpure", "STOICH_Bpure", "CD20_IntPred_ML", "GENE_MS4A1 (Control)"]

    y_base = np.arange(len(sc_order))[::-1]
    for i, sc in enumerate(sc_order):
        r_os = cll_m[(cll_m["endpoint"] == "OS") & (cll_m["score"] == sc)].iloc[0]
        r_tt = cll_m[(cll_m["endpoint"] == "TTT") & (cll_m["score"] == sc)].iloc[0]
        yb = y_base[i]
        axA.errorbar(
            r_os["hr"], yb + 0.16,
            xerr=[[r_os["hr"] - r_os["ci_low"]], [r_os["ci_high"] - r_os["hr"]]],
            fmt="o", color="#B91C1C" if r_os["p"] < 0.05 else "#64748B",
            ecolor="#B91C1C" if r_os["p"] < 0.05 else "#94A3B8",
            capsize=3.5, lw=1.7, ms=6.2, label="Pooled OS (n=151, 41 deaths)" if i == 0 else None,
        )
        p_os_s = f"P={r_os['p']:.1e}" if r_os["p"] < 0.001 else f"P={r_os['p']:.3f}"
        axA.text(r_os["ci_high"] + 0.06, yb + 0.16, f"HR={r_os['hr']:.2f} ({p_os_s}, I²={r_os['I2']:.0f}%)",
                 va="center", fontsize=7.4, fontweight="bold" if r_os["p"] < 0.05 else "normal",
                 color="#991B1B" if r_os["p"] < 0.05 else "#475569")

        axA.errorbar(
            r_tt["hr"], yb - 0.16,
            xerr=[[r_tt["hr"] - r_tt["ci_low"]], [r_tt["ci_high"] - r_tt["hr"]]],
            fmt="s", color="#1D4ED8" if r_tt["p"] < 0.05 else "#64748B",
            ecolor="#1D4ED8" if r_tt["p"] < 0.05 else "#94A3B8",
            capsize=3.5, lw=1.5, ms=5.5, label="Pooled TTT (n=99, 55 events)" if i == 0 else None,
        )
        axA.text(r_tt["ci_high"] + 0.06, yb - 0.16, f"HR={r_tt['hr']:.2f} (P={r_tt['p']:.3f})",
                 va="center", fontsize=7.2, color="#1E40AF" if r_tt["p"] < 0.05 else "#64748B")

    axA.axvline(1.0, ls="--", color="#334155", lw=1.0)
    axA.set_yticks(y_base)
    axA.set_yticklabels(sc_labels)
    axA.set_xlim(0.65, 3.85)
    axA.set_xlabel("Pooled Hazard Ratio per 1-SD (DerSimonian-Laird RE)")
    axA.set_title("A. CLL Independent Replication Meta-Analysis (GSE22762 GPL570+GPL96)")
    axA.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1")
    axA.grid(True, axis="x", linestyle=":", alpha=0.35)

    # =========================================================================
    # PANEL B: PRIMA Phase III FL RCT (GSE93261, n=149) High-FLIPI Effector Loss
    # =========================================================================
    axB = fig.add_subplot(gs[0, 1])
    fl_p = pd.read_csv(TABLES / "exp7c_fl_prima_flipi_associations.csv")
    sel_fl = [
        ("CD20_IntPred_ML", "CD20_IntPred_ML"),
        ("CD20_IRS_Bpure", "CD20_IRS_Bpure"),
        ("STOICH_Bpure", "STOICH_Bpure"),
        ("FCGR2B_Bpure", "FCGR2B_Bpure"),
        ("GENE_MS4A1", "MS4A1 (CD20)"),
        ("COMPLEMENT_INHIB", "Complement Inhib (CD55/59/46)"),
        ("TME_MYELOID", "Myeloid TME"),
        ("TME_T_CELL", "T-Cell TME"),
        ("TME_FDC_STROMA", "FDC / Stromal Meshwork"),
        ("TME_NK_ADCC", "NK / ADCC Effector Axis"),
    ]
    sub_fl = fl_p.set_index("feature").loc[[x[0] for x in sel_fl]].copy()
    sub_fl["disp"] = [x[1] for x in sel_fl]
    y_fl = np.arange(len(sub_fl))[::-1]
    diffs = sub_fl["diff_high_minus_low"].values
    p_mws = sub_fl["mw_p"].values
    p_sps = sub_fl["spearman_p"].values

    bar_cols = []
    for d, pm, ps in zip(diffs, p_mws, p_sps):
        if min(pm, ps) < 0.05:
            bar_cols.append("#DC2626" if d > 0 else "#1D4ED8")
        elif min(pm, ps) < 0.08:
            bar_cols.append("#F59E0B" if d > 0 else "#60A5FA")
        else:
            bar_cols.append("#CBD5E1")

    axB.barh(y_fl, diffs, height=0.62, color=bar_cols, edgecolor="#334155", linewidth=0.6)
    axB.axvline(0.0, color="#1E293B", lw=1.0)
    for yi, d, pm, ps, rho in zip(y_fl, diffs, p_mws, p_sps, sub_fl["spearman_rho_flipi"].values):
        star = "*" if min(pm, ps) < 0.05 else ("†" if min(pm, ps) < 0.08 else "")
        txt = f"{d:+.2f} (ρ={rho:+.2f}, P={min(pm, ps):.3f}){star}"
        if d >= 0:
            axB.text(d + 0.025, yi, txt, va="center", ha="left", fontsize=7.1, fontweight="bold" if star == "*" else "normal", color="#1E293B")
        else:
            axB.text(d - 0.025, yi, txt, va="center", ha="right", fontsize=7.1, fontweight="bold" if star == "*" else "normal", color="#1E3A8A" if star == "*" else "#475569")

    axB.set_yticks(y_fl)
    axB.set_yticklabels(sub_fl["disp"])
    axB.set_xlim(-1.14, 1.02)
    axB.set_xlabel("Mean Shift in FLIPI High (3–5, n=65) vs Low/Int (0–2, n=84) [SD]")
    axB.set_title("B. PRIMA Phase III FL RCT (GSE93261, n=149): High-FLIPI Effector Loss")
    axB.grid(True, axis="x", linestyle=":", alpha=0.35)

    # =========================================================================
    # PANEL C: Clinical FFPE Technical Reproducibility (GSE69051, n=30 pairs)
    # =========================================================================
    axC = fig.add_subplot(gs[1, 0])
    rep_df = pd.read_csv(TABLES / "exp7b_gse69051_ffpe_replicate_concordance.csv")
    rep_order = ["FCGR2B_Bpure", "STOICH_Bpure", "CD20_IRS_SingleSample", "CD20_IRS_Bpure", "GENE_MS4A1"]
    rep_sub = rep_df.set_index("metric").loc[rep_order]
    x_r = np.arange(len(rep_order))
    w = 0.34
    axC.bar(x_r - w / 2, rep_sub["pearson_r"], width=w, color="#0F766E", alpha=0.9, label="Pearson r")
    axC.bar(x_r + w / 2, rep_sub["spearman_rho"], width=w, color="#0284C7", alpha=0.85, label="Spearman ρ")
    for idx_b, (pr, sr, pp) in enumerate(zip(rep_sub["pearson_r"], rep_sub["spearman_rho"], rep_sub["pearson_p"])):
        p_s = f"P={pp:.3f}" if pp >= 0.001 else f"P={pp:.1e}"
        axC.text(idx_b, max(pr, sr) + 0.022, f"{p_s}", ha="center", va="bottom", fontsize=7.5,
                 fontweight="bold" if pp < 0.05 else "normal", color="#0F172A" if pp < 0.05 else "#991B1B")

    axC.axhline(0.5, ls="--", color="#94A3B8", lw=0.9)
    axC.set_xticks(x_r)
    axC.set_xticklabels(["FCGR2B\nBpure", "STOICH\nBpure", "CD20_IRS\nSingleSample", "CD20_IRS\nBpure", "MS4A1\n(Single Gene)"])
    axC.set_ylim(0, 0.90)
    axC.set_ylabel("Paired FFPE Replicate Correlation (n = 30 Pairs)")
    axC.set_title("C. Archival FFPE Assay Reproducibility (GSE69051) & BL Validation")
    # Put Burkitt callout box cleanly across top above y=0.66, and legend cleanly in empty space above MS4A1 bar!
    axC.text(
        2.0, 0.875,
        "Burkitt Multi-Platform Check (GSE4475 + GSE132929 + GSE69051):\n"
        "• IHC CD20+ vs CD20- confirmed by MS4A1 mRNA (P = 5.1e-10)\n"
        "• BL cis-FCGR2B null in OS (HR = 0.95–1.05, P > 0.72); D2 ER-export TRAP leads (HR = 1.43–1.86)",
        ha="center", va="top", fontsize=7.2,
        bbox=dict(boxstyle="round,pad=0.30", fc="#F0F9FF", ec="#0284C7", lw=0.85),
    )
    axC.legend(loc="center right", bbox_to_anchor=(0.99, 0.50), frameon=True, facecolor="white", edgecolor="#CBD5E1")
    axC.grid(True, axis="y", linestyle=":", alpha=0.35)

    # =========================================================================
    # PANEL D: Expanded 12-Arm Pan-B-NHL Meta-Analysis (N = 2,801 Verified Arms)
    # =========================================================================
    axD = fig.add_subplot(gs[1, 1])
    em = pd.read_csv(TABLES / "exp7g_expanded_meta_analysis.csv")
    sc_m = ["STOICH_Bpure", "CD20_IRS_Bpure", "CD20_IRS_LinBpure", "CD20_IRS_SingleSample", "CD20_IRS_FullMech", "GENE_MS4A1"]
    lbl_m = ["STOICH_Bpure", "CD20_IRS_Bpure", "CD20_IRS_LinBpure", "CD20_IRS_SingleSample", "CD20_IRS_FullMech", "GENE_MS4A1 (Ref)"]
    em_sub = em.set_index("score").loc[sc_m]
    y_m = np.arange(len(sc_m))[::-1]

    for i, sc in enumerate(sc_m):
        r = em_sub.loc[sc]
        yi = y_m[i]
        axD.scatter(r["dlbcl_t1_hr"], yi + 0.17, color="#DC2626", s=62, marker="D", zorder=5,
                    label="DLBCL Type I R (k=4, n=1,595)" if i == 0 else None)
        axD.scatter(r["dlbcl_ct_hr"], yi + 0.17, color="#64748B", s=54, marker="o", facecolor="white", edgecolor="#475569", lw=1.6, zorder=5,
                    label="DLBCL Controls: G/Non-R (k=4, n=725)" if i == 0 else None)
        axD.plot([r["dlbcl_ct_hr"], r["dlbcl_t1_hr"]], [yi + 0.17, yi + 0.17], color="#DC2626", lw=1.4, alpha=0.65, zorder=4)

        axD.scatter(r["pan_t1_hr"], yi - 0.17, color="#7C3AED", s=54, marker="^", zorder=5,
                    label="Pan-B-NHL Type I (k=6, n=1,773)" if i == 0 else None)
        axD.scatter(r["pan_ct_hr"], yi - 0.17, color="#94A3B8", s=46, marker="s", facecolor="white", edgecolor="#64748B", lw=1.4, zorder=5,
                    label="Pan-B-NHL Controls (k=6, n=1,028)" if i == 0 else None)
        axD.plot([r["pan_ct_hr"], r["pan_t1_hr"]], [yi - 0.17, yi - 0.17], color="#7C3AED", lw=1.2, alpha=0.6, zorder=4)

        xmax_row = max(r["dlbcl_t1_hr"], r["dlbcl_ct_hr"], r["pan_t1_hr"], r["pan_ct_hr"])
        axD.text(
            xmax_row + 0.022, yi,
            f"DLBCL P_int={r['dlbcl_p_interaction']:.4f}\nPan P_int={r['pan_p_interaction']:.4f}",
            va="center", ha="left", fontsize=7.0,
            fontweight="bold" if r["pan_p_interaction"] < 0.05 else "normal",
            color="#1E293B" if r["dlbcl_p_interaction"] < 0.05 else "#64748B",
        )

    axD.axvline(1.0, ls="--", color="#334155", lw=1.0)
    axD.set_yticks(y_m)
    axD.set_yticklabels(lbl_m)
    axD.set_xlim(0.80, 1.48)
    axD.set_ylim(-0.65, 5.55)
    axD.set_xlabel("Pooled Random-Effects Hazard Ratio per 1-SD (Type I vs Controls)")
    axD.set_title("D. Expanded 12-Arm Meta-Analysis (+ GSE4475 Non-R Control, N = 2,801)")
    axD.legend(loc="upper center", bbox_to_anchor=(0.48, -0.17), ncol=2, fontsize=7.3, frameon=True, facecolor="white", edgecolor="#CBD5E1")
    axD.grid(True, axis="x", linestyle=":", alpha=0.35)

    out_path = FIGS / "fig8_expanded_subtype_survival_reproducibility_meta.png"
    fig.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)
    pass  # Figures saved in results/figures/
    print(f"[Saved Figure 8] {out_path}", flush=True)
    return out_path


if __name__ == "__main__":
    build_figure7()
    build_figure8()
