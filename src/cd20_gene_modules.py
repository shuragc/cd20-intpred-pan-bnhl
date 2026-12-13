"""
CD20-Specific Mechanistic Gene Modules, Deconvolution Signatures, and Subtype Covariates
for Pan-B-Cell Lymphoma (DLBCL, FL, MCL, MZL, CLL) Internalization & Anti-CD20 Efficacy Prediction.

Design Principles (upgraded from prior general surfaceome study):
1. Strictly decouple target-B-cell FCGR2B (cis-internalization driver) from pan-BCR/B-cell
   purity genes (LYN/SYK/BLNK) that previously diluted the GOYA interaction signal.
2. Separate non-B TME sources of FCGR2B (Myeloid/Macrophages, FDC/Stroma, Sinusoidal Endothelium)
   using strictly non-B-cell lineage markers so bulk FCGR2B can be purified cleanly across
   TME-rich lymphomas (especially FL and MZL).
3. Incorporate CD20-specific biology: CD37 membrane stabilization, lipid-raft partitioning,
   endolysosomal degradation vs. RAB11/Retromer/HSP90 recycling salvage, and CRISPR-validated
   MS4A1 transcriptional & TRAP-complex ER-export replenishment machinery.
"""

from __future__ import annotations

# Mechanistic CD20 Internalization & Surface Retention Axes
CD20_MECHANISTIC_MODULES: dict[str, dict[str, object]] = {
    # Axis A: Type-I Cis-FCGR2B & Cortical Actin Capping/Clustering
    "A1_CIS_FCGR2B": {
        "axis": "A",
        "name": "Target-Cell Cis-FcgammaRIIb Driver",
        "direction": +1,
        "genes": ["FCGR2B"],
    },
    "A2_ACTIN_CLUSTERING": {
        "axis": "A",
        "name": "FcgammaRIIb-Linked Actin Capping & ITIM Scaffolding",
        "direction": +1,
        "genes": [
            "INPP5D", "RAC2", "WAS", "ARPC2", "ARPC3", "MYH9", "WIPF1", "CORO1A", "CDC42",
        ],
    },
    # Axis B: Membrane Microdomain Partners & Lipid-Raft Partitioning
    "B1_CD20_MEMBRANE_PARTNERS": {
        "axis": "B",
        "name": "CD20 Tetraspanin & Microdomain Stabilizers",
        "direction": -1,
        "genes": ["CD37", "CD81", "CD53", "CD19"],
    },
    "B2_LIPID_RAFT": {
        "axis": "B",
        "name": "Lipid-Raft Scaffold & Sphingolipid/Cholesterol Remodeling",
        "direction": +1,
        "genes": [
            "PAG1", "FLOT1", "FLOT2", "CAV1", "CAV2", "SMPD1", "SGMS1",
            "HMGCR", "SQLE", "SREBF2", "ABCA1", "STOM",
        ],
    },
    # Axis C: Endosomal Fate Bifurcation (Degradation vs. Recycling Salvage)
    "C1_ENDOLYSOSOMAL_DEG": {
        "axis": "C",
        "name": "Endosomal Maturation & Lysosomal Degradation",
        "direction": +1,
        "genes": [
            "RAB5A", "RAB5B", "RAB5C", "RAB7A", "EEA1", "HGS", "TSG101",
            "VPS4A", "VPS4B", "LAMP1", "LAMP2", "ATP6V1A", "ATP6V1B2",
            "ATP6V0C", "CTSB", "CTSL", "CTSD",
        ],
    },
    "C2_RECYCLING_SALVAGE": {
        "axis": "C",
        "name": "Endocytic Recycling & Chaperone Surface Salvage",
        "direction": -1,
        "genes": [
            "RAB4A", "RAB4B", "RAB11A", "RAB11B", "RAB11FIP1", "RAB11FIP2",
            "SNX27", "VPS35", "VPS29", "VPS26A", "EHD1", "FCGRT",
            "HSP90AA1", "HSP90AB1", "USP8", "USP9X",
        ],
    },
    "C3_CME_CORE": {
        "axis": "C",
        "name": "Clathrin-Mediated Endocytosis Machinery",
        "direction": +1,
        "genes": [
            "CLTC", "CLTA", "AP2A1", "AP2B1", "AP2M1", "DNM2", "EPS15", "PICALM", "EPN1",
        ],
    },
    # Axis D: MS4A1 Synthesis, Epigenetic Control & ER-Export Replenishment Reserve
    "D1_MS4A1_REGULATORS": {
        "axis": "D",
        "name": "MS4A1 Transcriptional Activators (Replenishment Reserve)",
        "direction": -1,
        "genes": [
            "FOXO1", "IRF8", "POU2F2", "SPI1", "PAX5", "EBF1", "CREBBP", "EP300", "MEF2B",
        ],
    },
    "D2_ER_EXPORT_TRAP": {
        "axis": "D",
        "name": "ER Translocation & Surface Trafficking (TRAP Complex)",
        "direction": -1,
        "genes": [
            "SSR1", "SSR2", "SSR3", "SSR4", "SEC61A1", "BCAP31", "LMAN1", "SAR1A", "SEC23A", "SEC24A",
        ],
    },
    "D3_CD20_REPRESSORS": {
        "axis": "D",
        "name": "Epigenetic & BCR-Negative Repressors of CD20",
        "direction": +1,
        "genes": ["EZH2", "HDAC1", "HDAC2", "SMAD2", "SMAD3", "CSK"],
    },
}

# Strictly Non-Overlapping Lineage Signatures for Bulk TME Deconvolution
# NOTE: B_LINEAGE deliberately excludes MS4A1 and FCGR2B to avoid circularity.
# NOTE: FDC_STROMA deliberately excludes CR2/FCER2 (which B cells also express).
DECONVOLUTION_SIGNATURES: dict[str, list[str]] = {
    "TME_B_LINEAGE": [
        "CD19", "CD79A", "CD79B", "PAX5", "BANK1", "BLK", "CD22", "FCRL5", "VPREB3", "TCL1A",
    ],
    "TME_MYELOID": [
        "CD68", "CD14", "CSF1R", "C1QA", "C1QB", "C1QC", "CD163", "MRC1",
        "FCGR1A", "FCGR2A", "TYROBP", "AIF1", "MS4A6A", "LILRB2", "ITGAM",
    ],
    "TME_FDC_STROMA": [
        "CLU", "CXCL13", "FDCSP", "PDPN", "COL1A1", "COL1A2", "COL3A1",
        "DCN", "LUM", "FAP", "CXCL12", "C7",
    ],
    "TME_ENDOTHELIAL": [
        "PECAM1", "VWF", "CDH5", "CLDN5", "KDR", "PLVAP", "ERG", "ENG", "ACKR1", "CLEC4G",
    ],
    "TME_T_CELL": [
        "CD3D", "CD3E", "CD3G", "CD2", "CD8A", "CD4", "TRAC", "IL7R", "TCF7",
    ],
    "TME_NK_ADCC": [
        "FCGR3A", "KLRD1", "KLRB1", "NKG7", "GNLY", "PRF1", "GZMB", "NCAM1", "NCR1",
    ],
    "COMPLEMENT_INHIB": [
        "CD55", "CD59", "CD46",
    ],
}

# Subtype-specific gold-standard molecular benchmark gene sets (for multivariable adjustment)
SUBTYPE_BENCHMARKS: dict[str, list[str]] = {
    # Scott et al. JCO 2017 MCL35 proliferation signature (17 informative genes)
    "MCL35_PROLIF": [
        "AKAP12", "BUB1B", "CCNB2", "CDC20", "CDC25C", "CDK1", "CENPF", "FOXM1",
        "KIF2C", "MKI67", "NCAPG", "NDC80", "PBK", "PTTG1", "TOP2A", "TPX2", "UBE2C",
    ],
    # Canonical GCB vs ABC genes for COO sanity verification
    "DLBCL_GCB": ["BCL6", "MME", "LMO2", "MYBL1", "SERPINA9", "LRMP", "NEK6"],
    "DLBCL_ABC": ["IRF4", "FOXP1", "PIM2", "IGHM", "TNFRSF13B", "CCND2", "SH3BP5"],
}

# Affymetrix HG-U133 Plus 2.0 (GPL570) / HG-U133A (GPL96) Sequence-Verified Probe Preferences
# Verified from GPL570 annotation: 210889_s_at specifically targets FCGR2B 3' region,
# whereas 203561_at targets FCGR2A and 211395_x_at / 210992_x_at cross-hybridize FCGR2C/2B.
GPL570_PREFERRED_PROBES: dict[str, list[str]] = {
    "FCGR2B": ["210889_s_at"],
    "FCGR2A": ["203561_at"],
    "MS4A1": ["228592_at", "210356_x_at", "217418_x_at", "228599_at"],
    "CD37": ["204192_at"],
}

# Illumina HumanHT-12 / WG-DASL (GPL10558 / GPL13938 / GPL14951) Validated Probe Preferences
# Verified from GSE68092 paired sorted B vs non-B FL & GSE119214 FFPE DASL audit:
# ILMN_1697830 (MS4A1) is dead/anti-correlated with B cells; ILMN_1776939 and ILMN_2401714 track true CD20.
# ILMN_1660027 and ILMN_2382403 specifically track B-cell FCGR2B; ILMN_1666932 tracks myeloid FCGR2A.
ILLUMINA_PREFERRED_PROBES: dict[str, list[str]] = {
    "FCGR2B": ["ILMN_1660027", "ILMN_2382403"],
    "FCGR2A": ["ILMN_1666932"],
    "MS4A1": ["ILMN_1776939", "ILMN_2401714"],
    "CD37": ["ILMN_2375825", "ILMN_1786176"],
}

KEY_SINGLE_GENES: list[str] = [
    "MS4A1", "FCGR2B", "FCGR2A", "FCGR3A", "CD37", "CD19", "CD79A", "CD79B",
    "RAB11A", "CLTC", "CAV1", "HSP90AA1", "HSP90AB1", "FOXO1", "IRF8", "EZH2", "CD55", "CD59",
]
