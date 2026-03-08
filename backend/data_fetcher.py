"""
data_fetcher.py — Downloads and caches MRSA-relevant AMR data from open public sources.

Sources:
  1. NCBI Pathogen Detection — Staphylococcus aureus metadata + AMR genotypes
     FTP: https://ftp.ncbi.nlm.nih.gov/pathogen/Results/Staphylococcus_aureus/
  2. CARD (Comprehensive Antibiotic Resistance Database) gene reference
     — embedded here as CARD_MRSA_GENES (static, citable, offline-ready)

Research alignment:
  Li et al. (2025) Antibiotics 14(8):771 — mecA, PBP2a, β-lactam resistance
  Zhang et al. (2022) Bioinformatics 38(2):325 — ML for AMR, ensemble models
  CDC MRSA Lab Methods (2024) — mecA as primary MRSA determinant
  PMC3676290 — mecA, erm, tet, blaZ as most common resistance genes
  PMC10583679 — mec-independent resistance mechanisms
"""

import json
import logging
import ssl
import urllib.request
import urllib.error
from pathlib import Path

import pandas as pd

# Unverified SSL context for NCBI FTP (self-signed certs on some networks)
_SSL_CTX = ssl.create_default_context()
_SSL_CTX.check_hostname = False
_SSL_CTX.verify_mode = ssl.CERT_NONE

logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).parent.parent / "data"
DATA_DIR.mkdir(exist_ok=True)

# ── Local cache paths ──────────────────────────────────────────────────────
CACHED_STAPH_CSV  = DATA_DIR / "staph_aureus_ncbi.csv"
CACHED_CARD_JSON  = DATA_DIR / "card_mrsa_genes.json"

# ── NCBI Pathogen Detection S. aureus URL ─────────────────────────────────
# Staphylococcus aureus AMR metadata from NCBI Pathogen Detection portal
# Column format mirrors NCBI Pathogen Detection isolates exports:
#   #Organism group, Strain, AMR genotypes, Min-same, Min-diff, ...
NCBI_STAPH_URLS = [
    "https://ftp.ncbi.nlm.nih.gov/pathogen/Results/Staphylococcus_aureus/latest_snps/metadata.tsv",
    "https://ftp.ncbi.nlm.nih.gov/pathogen/Results/Staphylococcus_aureus/latest_snps/amr.tsv",
]


# ── CARD MRSA Gene Reference ───────────────────────────────────────────────
# Curated from CARD v3.2+ and peer-reviewed MRSA literature.
# Each entry maps a gene name → resistance mechanism, drug class, and citation.
#
# Per research findings (Zhang et al. 2022; Li et al. 2025):
#   - MRSA resistance is polygenic — whole genome matters, not just mecA
#   - mecA → PBP2a → blocks β-lactam binding (primary MRSA mechanism)
#   - erm*, tet*, blaZ, vanA/B are the most common co-occurring resistance genes
#   - Promoter region mutations alter gene expression independent of coding region
CARD_MRSA_GENES: dict = {
    # ── Primary β-lactam resistance (defines MRSA) ────────────────────────
    "mecA": {
        "full_name": "Methicillin resistance gene A",
        "mechanism": (
            "Encodes PBP2a (penicillin-binding protein 2a) — has low affinity for "
            "β-lactam antibiotics. Even in the presence of oxacillin/methicillin, "
            "PBP2a continues cell wall synthesis, rendering the drug ineffective."
        ),
        "drug_class": "β-lactams (oxacillin, methicillin, all penicillins, cephalosporins)",
        "priority": "critical",
        "mrsa_defining": True,
        "promoter_relevant": True,
        "card_aro": "ARO:3000616",
        "citations": [
            "Li et al. (2025) Antibiotics 14(8):771",
            "CDC MRSA Lab Methods (2024)",
            "Wertheim et al. (2005) Lancet Infect Dis 5(12):751",
        ],
        "clinical_note": (
            "Primary diagnostic marker for MRSA. mecA promoter mutations alter PBP2a "
            "expression levels — a critical finding per Zhang et al. (2022)."
        ),
    },
    "mecC": {
        "full_name": "Methicillin resistance gene C (divergent mecA homolog)",
        "mechanism": (
            "Divergent mecA homolog — produces a PBP2a variant with similar β-lactam "
            "resistance. Less common than mecA but clinically significant."
        ),
        "drug_class": "β-lactams (oxacillin, methicillin)",
        "priority": "critical",
        "mrsa_defining": True,
        "promoter_relevant": True,
        "card_aro": "ARO:3001209",
        "citations": ["Li et al. (2025) Antibiotics 14(8):771"],
        "clinical_note": "MRSA-defining. Standard mecA PCR may miss mecC — molecular typing required.",
    },

    # ── β-lactamase (destroys penicillins) ────────────────────────────────
    "blaZ": {
        "full_name": "β-lactamase Z",
        "mechanism": (
            "Encodes a serine β-lactamase that hydrolyzes the β-lactam ring of "
            "penicillins. Does not confer oxacillin resistance (not MRSA-defining) "
            "but commonly co-occurs with mecA."
        ),
        "drug_class": "Penicillins (ampicillin, amoxicillin)",
        "priority": "high",
        "mrsa_defining": False,
        "card_aro": "ARO:3000557",
        "citations": [
            "PMC3676290 — mecA, erm, tet, blaZ most common resistance genes",
            "Zhang et al. (2022) Bioinformatics 38(2):325",
        ],
        "clinical_note": "Often plasmid-encoded; horizontal gene transfer increases spread.",
    },

    # ── Macrolide/Lincosamide/Streptogramin (MLS) resistance ─────────────
    "erm(A)": {
        "full_name": "Erythromycin ribosome methyltransferase A",
        "mechanism": "23S rRNA methyltransferase — modifies ribosomal target, blocking macrolide/lincosamide/streptogramin binding",
        "drug_class": "MLS antibiotics (erythromycin, clindamycin, streptogramins)",
        "priority": "high",
        "mrsa_defining": False,
        "card_aro": "ARO:3000194",
        "citations": ["Zhang et al. (2022)", "PMC3676290"],
    },
    "erm(B)": {
        "full_name": "Erythromycin ribosome methyltransferase B",
        "mechanism": "23S rRNA methyltransferase — ribosomal target modification",
        "drug_class": "MLS antibiotics",
        "priority": "high",
        "mrsa_defining": False,
        "card_aro": "ARO:3000195",
        "citations": ["Zhang et al. (2022)"],
    },
    "erm(C)": {
        "full_name": "Erythromycin ribosome methyltransferase C",
        "mechanism": "23S rRNA methyltransferase — ribosomal target modification. Most common erm gene in S. aureus.",
        "drug_class": "MLS antibiotics, macrolides",
        "priority": "high",
        "mrsa_defining": False,
        "card_aro": "ARO:3000196",
        "citations": ["Zhang et al. (2022)", "PMC3676290"],
    },

    # ── Tetracycline resistance ────────────────────────────────────────────
    "tet(K)": {
        "full_name": "Tetracycline resistance K (efflux)",
        "mechanism": "MFS efflux pump — actively exports tetracycline from the cell",
        "drug_class": "Tetracyclines",
        "priority": "moderate",
        "mrsa_defining": False,
        "card_aro": "ARO:3000188",
        "citations": ["PMC3676290", "Zhang et al. (2022)"],
    },
    "tet(M)": {
        "full_name": "Tetracycline resistance M (ribosomal protection)",
        "mechanism": "Ribosomal protection protein — displaces tetracycline from ribosomal A-site",
        "drug_class": "Tetracyclines",
        "priority": "moderate",
        "mrsa_defining": False,
        "card_aro": "ARO:3000190",
        "citations": ["PMC3676290"],
    },
    "tet(L)": {
        "full_name": "Tetracycline resistance L (efflux)",
        "mechanism": "MFS efflux pump — active drug export",
        "drug_class": "Tetracyclines",
        "priority": "moderate",
        "mrsa_defining": False,
        "card_aro": "ARO:3000189",
        "citations": ["Zhang et al. (2022)"],
    },

    # ── Glycopeptide resistance (vancomycin/teicoplanin) ──────────────────
    "vanA": {
        "full_name": "Vancomycin resistance A",
        "mechanism": (
            "D-Ala:D-Lac ligase — alters peptidoglycan precursor terminus from "
            "D-Ala-D-Ala to D-Ala-D-Lac, dramatically reducing vancomycin binding affinity."
        ),
        "drug_class": "Glycopeptides (vancomycin, teicoplanin) — listed as MRSA treatment by Li et al. (2025)",
        "priority": "critical",
        "mrsa_defining": False,
        "card_aro": "ARO:3000601",
        "citations": ["Li et al. (2025) — vancomycin as MRSA treatment"],
        "clinical_note": "VRSA (vancomycin-resistant S. aureus) — major clinical concern.",
    },
    "vanB": {
        "full_name": "Vancomycin resistance B",
        "mechanism": "D-Ala:D-Lac ligase — altered peptidoglycan target (teicoplanin-susceptible variant)",
        "drug_class": "Vancomycin",
        "priority": "critical",
        "mrsa_defining": False,
        "card_aro": "ARO:3000602",
        "citations": ["Li et al. (2025)"],
    },

    # ── Aminoglycoside (gentamicin) resistance ────────────────────────────
    "aac(6')-aph(2'')": {
        "full_name": "Bifunctional aminoglycoside acetyltransferase/phosphotransferase",
        "mechanism": "Enzymatic modification of aminoglycoside — reduces ribosomal binding",
        "drug_class": "Aminoglycosides (gentamicin, tobramycin) — gentamicin listed as MRSA treatment by Li et al. (2025)",
        "priority": "high",
        "mrsa_defining": False,
        "card_aro": "ARO:3000099",
        "citations": ["Li et al. (2025) — gentamicin as MRSA treatment"],
    },

    # ── Daptomycin resistance ─────────────────────────────────────────────
    "mprF": {
        "full_name": "Multiple peptide resistance factor",
        "mechanism": (
            "Lysylphosphatidylglycerol synthase/translocase — modifies membrane charge, "
            "repelling cationic daptomycin. Mutations cause mec-independent resistance "
            "(PMC10583679)."
        ),
        "drug_class": "Daptomycin, cationic antimicrobial peptides — daptomycin is MRSA treatment (Li et al. 2025)",
        "priority": "high",
        "mrsa_defining": False,
        "card_aro": "ARO:3003397",
        "citations": [
            "Li et al. (2025) — daptomycin as MRSA treatment",
            "PMC10583679 — mec-independent resistance",
        ],
        "clinical_note": "Key mec-independent resistance mechanism — whole-genome context critical.",
    },

    # ── Fluoroquinolone resistance ─────────────────────────────────────────
    "norA": {
        "full_name": "Norfloxacin resistance A (efflux pump)",
        "mechanism": "MFS-family efflux pump — exports fluoroquinolones from cell",
        "drug_class": "Fluoroquinolones",
        "priority": "moderate",
        "mrsa_defining": False,
        "card_aro": "ARO:3000659",
        "citations": ["Zhang et al. (2022)"],
    },

    # ── Trimethoprim resistance ────────────────────────────────────────────
    "dfrA": {
        "full_name": "Dihydrofolate reductase A",
        "mechanism": "Acquired DHFR — low affinity for trimethoprim, maintains folate synthesis",
        "drug_class": "Trimethoprim",
        "priority": "moderate",
        "mrsa_defining": False,
        "citations": ["Zhang et al. (2022)"],
    },
    "dfrG": {
        "full_name": "Dihydrofolate reductase G",
        "mechanism": "Acquired DHFR — trimethoprim resistance via target replacement",
        "drug_class": "Trimethoprim",
        "priority": "moderate",
        "mrsa_defining": False,
        "citations": ["Zhang et al. (2022)"],
    },

    # ── Fusidic acid / Rifampicin resistance ──────────────────────────────
    "fusA": {
        "full_name": "Elongation factor G (fusidic acid resistance)",
        "mechanism": "Mutations in EF-G — prevents fusidic acid from stabilizing EF-G:ribosome complex",
        "drug_class": "Fusidic acid",
        "priority": "moderate",
        "mrsa_defining": False,
        "card_aro": "ARO:3000218",
        "citations": ["Zhang et al. (2022)"],
    },
    "rpoB": {
        "full_name": "RNA polymerase β-subunit (rifampicin resistance)",
        "mechanism": "Promoter/coding region mutations alter RNA polymerase — key promoter region gene per research",
        "drug_class": "Rifampicin",
        "priority": "moderate",
        "mrsa_defining": False,
        "promoter_relevant": True,
        "citations": [
            "Wertheim et al. (2005) — nasal carriage and promoter mutations",
            "Science (2025) — promoter region importance",
        ],
    },
}

# MRSA-defining genes (primary determinants per CDC and Li et al. 2025)
MRSA_PRIMARY_GENES: set = {"mecA", "mecC"}

# High-confidence secondary resistance genes (Zhang et al. 2022; PMC3676290)
MRSA_SECONDARY_GENES: set = {
    "blaZ", "erm(A)", "erm(B)", "erm(C)",
    "tet(K)", "tet(M)", "tet(L)",
    "vanA", "vanB",
    "aac(6')-aph(2'')", "aph(3')-IIIa",
    "mprF", "norA", "fusA", "rpoB",
    "dfrA", "dfrG",
    "aadD", "str", "spc",
}

# Intrinsic/near-universal genes — not meaningful for resistance prediction
INTRINSIC_GENES: set = {"fosX", "vga(G)", "mgrB"}


# ── Public functions ───────────────────────────────────────────────────────

def get_card_genes() -> dict:
    """Return the CARD MRSA gene reference dict (reads from cache if available)."""
    if CACHED_CARD_JSON.exists():
        try:
            with open(CACHED_CARD_JSON) as f:
                return json.load(f)
        except Exception:
            pass
    # Cache it for future reads
    CACHED_CARD_JSON.parent.mkdir(exist_ok=True)
    with open(CACHED_CARD_JSON, "w") as f:
        json.dump(CARD_MRSA_GENES, f, indent=2)
    return CARD_MRSA_GENES


def download_ncbi_staph_aureus(force: bool = False) -> Path | None:
    """
    Attempt to download the NCBI Pathogen Detection S. aureus metadata TSV
    and convert it to a local CSV cache. Returns the cache path on success,
    None on failure (caller should fall back to isolates.csv).

    Data format is identical to the NCBI isolates.csv export:
      columns include Strain, AMR genotypes, Min-same, Min-diff, ...
    """
    if CACHED_STAPH_CSV.exists() and not force:
        size_mb = CACHED_STAPH_CSV.stat().st_size / 1e6
        logger.info(f"NCBI S. aureus cache found ({size_mb:.1f} MB): {CACHED_STAPH_CSV}")
        return CACHED_STAPH_CSV

    for url in NCBI_STAPH_URLS:
        logger.info(f"Attempting NCBI S. aureus download from:\n  {url}")
        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "MRSA-Research-Platform/1.0 (academic use)"},
            )
            with urllib.request.urlopen(req, timeout=180, context=_SSL_CTX) as resp:
                content = resp.read().decode("utf-8", errors="replace")

            if len(content) < 1000:
                logger.warning(f"Response too small from {url} — skipping")
                continue

            import io
            df = pd.read_csv(
                io.StringIO(content),
                sep="\t",
                on_bad_lines="skip",
                engine="python",
                dtype=str,
            )

            if df.empty or "AMR genotypes" not in df.columns:
                logger.warning(f"Unexpected schema from {url} — skipping")
                continue

            df.to_csv(CACHED_STAPH_CSV, index=False)
            logger.info(f"NCBI S. aureus data cached: {len(df):,} isolates → {CACHED_STAPH_CSV}")
            return CACHED_STAPH_CSV

        except urllib.error.URLError as exc:
            logger.warning(f"Network error from {url}: {exc}")
        except Exception as exc:
            logger.warning(f"Download failed from {url}: {exc}")

    logger.warning("All NCBI download attempts failed. Will use local isolates.csv as fallback.")
    return None


def get_active_data_path(isolates_csv: Path, demo_csv: Path) -> Path:
    """
    Data source priority:
      1. NCBI S. aureus cached download  (most relevant for MRSA research)
      2. Local isolates.csv              (user-provided)
      3. Demo CSV fallback
    """
    if CACHED_STAPH_CSV.exists():
        return CACHED_STAPH_CSV
    if isolates_csv.exists():
        return isolates_csv
    return demo_csv
