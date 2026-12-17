"""
Central configuration for the analysis of
"From Cohesion to Disruption: A Network-Based Characterization of
High-Fat Diet-Induced Metabolic Dysregulation".

Every parameter, seed and methodological choice is collected here, so that it
can be changed in one place.
"""
from pathlib import Path

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
CODE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = CODE_DIR.parent
DATA_FILE = PROJECT_DIR / "Data" / "experimental-data.csv"
HISTOLOGY_FILE = PROJECT_DIR / "Data" / "histology.csv"       # histology scores at 60 days
RESULTS_DIR = CODE_DIR / "outputs" / "results"
FIGURES_DIR = CODE_DIR / "outputs" / "figures"

# --------------------------------------------------------------------------
# Groups and time points
# --------------------------------------------------------------------------
CONTROL = "Control"
HFD = "HFD+C"
GROUPS = (CONTROL, HFD)
TIMES = ("0d", "30d", "60d")
POST_TIMES = ("30d", "60d")

# --------------------------------------------------------------------------
# Variables: column stem in the data file -> label used in tables and figures
# Ordered as in Table 1 / Fig. 3 (by physiological function).
# --------------------------------------------------------------------------
VARIABLES = {
    "Glucose": "Glucose",
    "Triglycerides": "Triglycerides",
    "Total_cholesterol": "Total cholesterol",
    "LDL_C": "LDL-C",
    "HDL_C": "HDL-C",
    "CK": "CK",
    "Albumin": "Albumin",
    "ALT": "ALT",
    "AST": "AST",
    "AP": "AP",
    "Globulins": "Globulins",
    "Total_protein": "TP",
    "Urea": "Urea",
    "Creatinine": "Creatinine",
    "Ca": "Ca",
    "K": "K",
    "Na": "Na",
    "P": "P",
    "Cl": "Cl",
    "Anion_gap": "Anion gap",
    "SID": "SID",
    "Body_weight": "Body weight",
}

# Functional blocks (Table 2 and background colours of Fig. 3)
BLOCKS = {
    "Metabolic profile": ["Glucose", "Triglycerides", "Total_cholesterol", "LDL_C", "HDL_C", "CK"],
    "Hepatic function": ["Albumin", "ALT", "AST", "AP", "Globulins", "Total_protein"],
    "Renal function": ["Urea", "Creatinine", "Ca", "K", "Na", "P", "Cl", "Anion_gap", "SID"],
    "Body weight": ["Body_weight"],
}
BLOCK_COLOURS = {
    "Metabolic profile": "#e0e0fb",
    "Hepatic function": "#fde3fb",
    "Renal function": "#fdf3e3",
    "Body weight": "#e0f0ee",
}

# Order of the layers in the Jaccard heat maps (as in Fig. 2 of the manuscript)
JACCARD_ORDER = ["Albumin", "SID", "Ca", "Total_cholesterol", "AP", "Na", "Creatinine",
                 "K", "Triglycerides", "Urea", "Glucose", "HDL_C", "Anion_gap", "P", "Cl",
                 "LDL_C", "Globulins", "ALT", "Total_protein", "CK", "Body_weight", "AST"]

# --------------------------------------------------------------------------
# Network construction (Methods)
# --------------------------------------------------------------------------
GAMMA = 0.3                    # similarity threshold, in units of SD
N_REPLICATES = 5               # virtual replicates per animal (augmentation)
AUGMENT_AMPLITUDE = 0.05       # uniform noise in [(1-a)x, (1+a)x]

# Set over which the SD of the link rule is computed:
# "pooled" = all records of both groups at the given time point (as in the
# manuscript); "within" = separately within each group. With a within-group SD
# the link rule would be scale-invariant within each group, and a group's
# dispersion could not affect its number of links.
SD_SCOPE = "pooled"
SD_DDOF = 1                    # sample SD (n - 1)

# Logarithm of the von Neumann entropy: "e" (nats, as in the manuscript) or 2.
LOG_BASE = "e"

# Augmented data: count links and compute the Jaccard index only between records
# of different animals. Links between the replicates of one animal are present
# in almost every layer and inflate the Jaccard index, more so in sparser
# networks (scripts 08 and 10). The entropy is always computed on all links.
BETWEEN_ANIMALS_ONLY = True

# Jaccard index of two layers that both have no links:
# 0.0 = the layers share nothing; None = the pair is skipped.
JACCARD_EMPTY = 0.0

# Control animal excluded so that both groups have 7 animals (42 nodes).
# Every possible exclusion is analysed in scripts/07_exclusion_sensitivity.py.
# "representative" -> the exclusion whose control metrics are closest to the
#                     median over all eight exclusions (netphys/exclusion.py);
#                     this is rabbit 11 with the default settings;
# None             -> chosen at random with SEED_EXCLUSION;
# a Rabbit_ID      -> that animal (e.g. 32).
EXCLUDED_CONTROL_ID = "representative"

# Batches of animals: rabbits with ID <= BATCH_1_MAX_ID arrived on one date and
# their blood samples were analysed in one run; the other rabbits arrived on a
# later date and their samples were analysed in a second run.
BATCH_1_MAX_ID = 18

# --------------------------------------------------------------------------
# Random seeds (fixed for reproducibility)
# --------------------------------------------------------------------------
SEED_EXCLUSION = 2024
SEED_AUGMENTATION = 1
SEED_PERMUTATION = 7
SEED_CI = 11
SEED_SIZE_SIMULATION = 3
SEED_REWIRING = 13

# --------------------------------------------------------------------------
# Bands of the entropy (Methods, "Confidence intervals of the entropy")
# --------------------------------------------------------------------------
N_CI_SIMULATIONS = 1000        # synthetic data sets per layer
# "paper"      -> centred on the observed entropy, half-width 1.96*s/sqrt(CI_N),
#                 with s the SD of the simulated entropies (CI_N = 1 as in the
#                 manuscript: observed +- 1.96 s);
# "percentile" -> 2.5th-97.5th percentiles of the simulated entropies.
CI_MODE = "paper"
CI_N = 1

# --------------------------------------------------------------------------
# Supplementary analyses and tests
# --------------------------------------------------------------------------
GAMMA_GRID = [0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10, 0.12,
              0.15, 0.17, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65,
              0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 0.99]   # Fig. S3
SIZE_GRID = list(range(5, 101, 5))   # Fig. S5: network sizes
N_SIZE_REALIZATIONS = 100            # Fig. S5: realizations per size
N_INTERACTION_PERMUTATIONS = 5000    # Table 1: group x time interaction test
N_REWIRINGS = 200                    # rewiring null model: realizations per network
N_SWAPS_PER_EDGE = 10                # rewiring null model: swaps attempted per link
ALPHA = 0.05

# Convention of the Wilcoxon tests: "scipy" (scipy.stats defaults, as in the
# manuscript) or "R" (mimics R's wilcox.test, which treats ties differently).
TEST_CONVENTION = "scipy"
