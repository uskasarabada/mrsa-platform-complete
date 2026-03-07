"""
generate_demo.py
----------------
Generates a synthetic SNP dataset for demo purposes.

IMPORTANT: This data is entirely synthetic and does NOT represent real
Staphylococcus aureus isolates. It is designed only to demonstrate the
application pipeline. Replace with real data from PATRIC/BV-BRC, NCBI,
or ENA for actual research.

Run:  python generate_demo.py
Output: demo_snp.csv
"""

import numpy as np
import pandas as pd

RNG = np.random.default_rng(seed=42)

N_ISOLATES  = 250
N_SNPS      = 60
RESIST_FRAC = 0.62   # ~62% resistant (reflects real MRSA prevalence skew)

# Known MRSA-associated loci (used only as plausible feature names — not biological ground truth)
KNOWN_LOCI = [
    "mecA_1234", "mecA_1289", "SCCmec_45", "SCCmec_112",
    "pbp2a_567", "pbp2a_603", "blaZ_89", "blaZ_145",
    "norA_23", "norA_78", "fusA_301", "fusA_444",
    "rpoB_516", "rpoB_531", "gyrA_84", "gyrA_88",
]
# Fill remaining with generic SNP position labels
N_EXTRA = N_SNPS - len(KNOWN_LOCI)
EXTRA_LOCI = [f"SNP_{pos}" for pos in RNG.integers(1000, 99000, size=N_EXTRA)]
ALL_SNPS = KNOWN_LOCI + list(EXTRA_LOCI)

# Generate labels
labels = RNG.choice([0, 1], size=N_ISOLATES, p=[1 - RESIST_FRAC, RESIST_FRAC])

# Generate SNP binary matrix
# Resistant isolates have higher allele frequencies for the first ~16 known loci
X = RNG.binomial(1, 0.15, size=(N_ISOLATES, N_SNPS))
for i, locus in enumerate(KNOWN_LOCI):
    col_idx = i
    # Resistant isolates: higher probability for known-loci alleles
    X[labels == 1, col_idx] = RNG.binomial(1, 0.70, size=(labels == 1).sum())
    X[labels == 0, col_idx] = RNG.binomial(1, 0.10, size=(labels == 0).sum())

# Add a small amount of noise
noise_mask = RNG.random(X.shape) < 0.03
X = np.where(noise_mask, 1 - X, X)

# Build DataFrame
isolate_ids = [f"SA_{str(i).zfill(4)}" for i in range(1, N_ISOLATES + 1)]
df = pd.DataFrame(X, columns=ALL_SNPS)
df.insert(0, "isolate_id", isolate_ids)
df["oxacillin_resistance"] = labels

# Introduce 2% missing values to make preprocessing realistic
missing_mask = RNG.random(df[ALL_SNPS].shape) < 0.02
snp_data = df[ALL_SNPS].values.astype(float)
snp_data[missing_mask] = np.nan
df[ALL_SNPS] = snp_data

out_path = "demo_snp.csv"
df.to_csv(out_path, index=False)
print(f"Saved {N_ISOLATES} synthetic isolates × {N_SNPS} SNPs → {out_path}")
print(f"  Resistant: {labels.sum()} | Susceptible: {(labels == 0).sum()}")
print("  NOTE: This data is SYNTHETIC — not real genomic data.")
