"""
CD20-IntPred: Standalone Pan-B-NHL CD20 Internalization & Anti-CD20 Efficacy Predictor.

Usage:
    python src/cd20_intpred_scorer.py --expr <genes_x_samples.csv(.gz)> --out <scores.csv>

Accepts any log2-normalized gene-by-sample expression matrix (RNA-seq log2-CPM/TPM or
Affymetrix/Illumina microarray with official HGNC gene symbols) and outputs:
  - TME-purified B-cell-intrinsic FCGR2B (FCGR2B_Bpure)
  - Stoichiometric cis-internalization load (STOICH_Bpure)
  - Locked zero-shot CD20 Internalization Risk Scores:
      * CD20_IRS_Bpure (Primary white-box mechanistic model)
      * CD20_IRS_FullMech (5-axis mechanistic model)
      * CD20_IRS_SingleSample (Cohort-independent single-patient rank index)
      * CD20_IntPred_ML (GOYA-calibrated locked Ridge model)
  - 4-Quadrant Precision Therapy Recommendation (Q1 Optimal Rituximab, Q2/Q4 Type II
    Obinutuzumab or Anti-FCGR2B BI-1206 priority, Q3 CD20-dim priming/target switch)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from cd20_modeling_utils import compute_cd20_features, zscore_series

DEFAULT_WEIGHTS = {
    "GENE_MS4A1": -0.01475925,
    "FCGR2B_Bpure": 0.03871184,
    "C2_RECYCLING_SALVAGE": -0.02998792,
    "D2_ER_EXPORT_TRAP": -0.01683086,
    "B1_CD20_MEMBRANE_PARTNERS": 0.02391943,
    "C1_ENDOLYSOSOMAL_DEG": -0.02747913,
}


def score_expression_matrix(
    expr_df: pd.DataFrame,
    weights_path: Path | None = None,
) -> pd.DataFrame:
    feats, betas = compute_cd20_features(expr_df, compute_ss_ranks=True)
    weights = DEFAULT_WEIGHTS
    if weights_path and weights_path.exists():
        with open(weights_path, "r", encoding="utf-8") as fh:
            weights = json.load(fh)

    acc = pd.Series(0.0, index=feats.index)
    for k, w in weights.items():
        if k in feats.columns:
            acc = acc + w * feats[k].fillna(0.0)
    feats["CD20_IntPred_ML"] = zscore_series(acc)

    # Assign actionable 4-quadrant therapeutic classes
    if "FCGR2B_Bpure" in feats.columns and "GENE_MS4A1" in feats.columns:
        fc_hi = feats["FCGR2B_Bpure"] >= feats["FCGR2B_Bpure"].median()
        ms_hi = feats["GENE_MS4A1"] >= feats["GENE_MS4A1"].median()
        quad = np.full(len(feats), "Q1_Optimal_Rituximab", dtype=object)
        quad[(fc_hi) & (ms_hi)] = "Q2_CisInternalizing_Obinutuzumab_or_BI1206"
        quad[(~fc_hi) & (~ms_hi)] = "Q3_CD20Dim_EpigeneticPriming_or_TargetSwitch"
        quad[(fc_hi) & (~ms_hi)] = "Q4_ExtremeTypeIResistance_Priority_Obinutuzumab_or_BI1206"
        feats["Therapeutic_Quadrant"] = quad

    feats.attrs["tme_deconvolution_betas"] = betas
    return feats


def main() -> None:
    parser = argparse.ArgumentParser(description="CD20-IntPred Pan-B-NHL Scorer")
    parser.add_argument("--expr", required=True, help="Path to log2 gene-by-sample CSV/CSV.GZ")
    parser.add_argument("--out", required=True, help="Output CSV path for scores")
    parser.add_argument("--weights", default=None, help="Optional locked ML weights JSON path")
    args = parser.parse_args()

    expr = pd.read_csv(args.expr, index_col=0)
    wpath = Path(args.weights) if args.weights else None
    out_df = score_expression_matrix(expr, wpath)
    out_df.to_csv(args.out)
    print(f"Scored {len(out_df)} samples -> {args.out} | TME betas={out_df.attrs.get('tme_deconvolution_betas')}")


if __name__ == "__main__":
    main()
