# CD20-IntPred: Stoichiometric Transcriptomic Prediction of CD20 Internalization and Anti-CD20 Efficacy Across B-Cell Lymphomas

<!-- gh-zenodo-doi-badge:start -->
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25155831.svg)](https://doi.org/10.5281/zenodo.25155831)
<!-- gh-zenodo-doi-badge:end -->


Reproducible analysis code, probe-audited gene modules, frozen GOYA-trained model weights, statistical summary tables, and standalone single-sample CLI scorer accompanying the manuscript:

> **Stoichiometric Transcriptomic Prediction of CD20 Internalization and Anti-CD20 Efficacy Across B-Cell Lymphomas**  
> Chao Guo*, Ya-yue Gao, Qian-qian Ju, Min Wang, Zi-xian Liu, Yuan Huang, Li-ling Huang, Yu Qiu, Jing-ya Wang, Yang Li, Chun-xia Zhang, Ming Gong, and Zhen-ling Li  
> Department of Hematology, China-Japan Friendship Hospital, Beijing, China  
> Correspondence: guochao@cjfh.org.cn | ORCID: [0000-0003-3729-4594](https://orcid.org/0000-0003-3729-4594)

## Overview

`CD20-IntPred` provides a strictly probe-audited, cross-platform transcriptomic framework for predicting Type I anti-CD20 (rituximab) *cis*-internalization resistance driven by target B-cell FcγRIIb (`FCGR2B`) relative to CD20 (`MS4A1`). Across **28 public datasets (N = 4,853 unique bulk/sorted biopsies plus 9,973 human nodal B-NHL single cells across RNA-seq, Affymetrix GPL570/GPL96, and Illumina FFPE WG-DASL)** spanning **eight mature B-cell lymphoma entities** (DLBCL, FL, MCL, MZL [EMZL/NMZL/SMZL], Waldenström macroglobulinemia [WM/LPL], Burkitt lymphoma [BL], and CLL) plus healthy B-cell and plasma-cell anchors, parsimonious `FCGR2B/MS4A1` stoichiometry (`STOICH_Bpure`) and cohort-free single-sample ranking (`CD20_IRS_SingleSample`):

- Resolve homologous Affymetrix `FCGR2A/B/C` probe cross-hybridization (isolating unique 3'-UTR `210889_s_at`) and exclude non-functional Illumina FFPE `MS4A1` probe `ILMN_1697830`.
- Demonstrate superior archival FFPE technical reproducibility (`GSE69051`, 30 paired replicates: Spearman ρ = 0.54–0.57, P ≤ 0.009) compared with single-gene `MS4A1` (r = 0.21, P = 0.27).
- Predict Type I rituximab resistance across **12 verified Pan–B-NHL treatment arms (N = 2,801)** (`STOICH_Bpure`: DLBCL Type I HR = 1.21, P = 1.0 × 10⁻⁶ vs. 4 Controls HR = 1.00, P_interaction = 0.0032; Pan–B-NHL Type I HR = 1.18, P = 6.0 × 10⁻⁶ vs. 6 Controls HR = 1.05, P_interaction = 0.0356).
- Enrich obinutuzumab 3-year PFS gain in the GOYA Phase III RCT from +2.3% (NNT = 44) to **+17.0% (NNT = 6, adjusted HR = 0.46, P = 0.0049)** in the top tertile of cohort-free `CD20_IRS_SingleSample`.
- Uncover entity-specific escape mechanisms across all eight B-NHL subtypes, including intra-patient paired `CD19+` B-cell to `CD138+` plasma-cell differentiation escape in WM (42 paired bone marrow biopsies), a 4.7-fold stoichiometric inversion in CLL versus healthy normal B cells with zero-heterogeneity OS replication (N = 151, I² = 0%), B-cell–intrinsic `FCGR2B` elevation in ocular EMZL/MALT, FDC/NK/complement escape in FL (BCCA & PRIMA), high-`FCGR2B` ceiling in MCL, and `FCGR2B` silencing in Burkitt lymphoma.

## Quick Start: Single-Sample CLI Scorer

```bash
pip install -r requirements.txt

python src/cd20_intpred_scorer.py \
  --expr path/to/log2_genes_by_samples.csv \
  --weights data/processed/locked_cd20_intpred_ml_weights.json \
  --out cd20_intpred_scores.csv
```

The scorer accepts any log2-normalized gene-by-sample expression matrix (HGNC gene symbols as row index) from RNA-seq or microarrays and outputs `FCGR2B_LinBpure`, `FCGR2B_Bpure`, `STOICH_Bpure`, `CD20_IRS_Bpure`, cohort-free `CD20_IRS_SingleSample`, locked `CD20_IntPred_ML`, and the 4-Quadrant therapeutic class (`Q1`–`Q4`).

## Full Study Reproduction Pipeline

1. **Download public cohorts from NCBI GEO:**
   ```bash
   python src/download_pan_bnhl_cohorts.py
   python src/download_expansion_subtypes.py
   ```
2. **Run core experiments and expanded eight-entity validation (zero leakage):**
   ```bash
   python src/exp1_probe_audit_and_deconv_benchmark.py
   python src/exp2_pan_bnhl_atlas_and_dynamics.py
   python src/exp3_dlbcl_rct_and_control_validation.py
   python src/exp4_cross_subtype_fl_mcl_mzl_cll_meta.py
   python src/exp5_ablation_and_clinical_translation.py
   python src/exp6_routeA_revision_audits.py
   python src/exp7_expanded_bnhl_subtypes_validation.py
   ```
3. **Regenerate 300-DPI publication figures:**
   ```bash
   python src/regenerate_routeA_figures.py
   python src/plot_exp7_expansion_figures.py
   ```

## Repository Structure

- `src/cd20_gene_modules.py` — Curated CD20 trafficking modules, non-overlapping TME deconvolution signatures, and sequence-verified Affymetrix/Illumina preferred probes.
- `src/cd20_modeling_utils.py` — GEO series matrix parser, variance-ranked preferred-probe collapser, linear purity & NNLS TME deconvolution, cohort-free rank scoring, Cox interaction, and DerSimonian-Laird meta-analysis utilities.
- `src/cd20_intpred_scorer.py` — Standalone CLI scorer for single-sample and cohort deployment.
- `src/exp1_*.py` – `src/exp7_*.py` — Complete end-to-end statistical pipelines across all 28 public cohorts.
- `data/processed/locked_cd20_intpred_ml_weights.json` — Frozen GOYA-rituximab Ridge Cox weights (zero external refitting).
- `results/tables/*.csv` — Complete audited statistical result tables exported directly by `exp1`–`exp7`.

## Public Data Sources

All datasets are de-identified and publicly accessible via NCBI GEO (`GSE68092`, `GSE132929`, `GSE79196`, `GSE70910`, `GSE146814`, `GSE35348`, `GSE216340`, `GSE15490`, `GSE125966`, `GSE87371`, `GSE10846`, `GSE181063`, `GSE119214`, `GSE16131`, `GSE93261`, `GSE93291`, `GSE271664`, `GSE271503`, `GSE171739`, `GSE6691`, `GSE9656`, `GSE232994`, `GSE4475`, `GSE69051`, `GSE22762`, `GSE39671`, `GSE50006`), cBioPortal (`mbn_mdacc_2013`), and HeiDATA (`doi:10.11588/data/VRJUNV`).

## License

Released under the [MIT License](LICENSE).
