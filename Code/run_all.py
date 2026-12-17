"""Run every analysis script in order.

Usage:  python run_all.py            (all scripts)
        python run_all.py --quick    (skip the slow scripts 10, 13, 14 and 15)
"""
import subprocess
import sys
import time
from pathlib import Path

SCRIPTS = [
    "01_table1_descriptive_stats.py",
    "02_figS1_boxplots.py",
    "03_figS2_wilcoxon_pvalues.py",
    "04_figS3_gamma_sensitivity.py",
    "05_figS5_vne_vs_size.py",
    "06_network_analysis.py",
    "07_exclusion_sensitivity.py",
    "08_rewiring_null_model.py",
    "09_dispersion_baseline.py",
    "10_exact_permutation.py",
    "11_individual_animals.py",
    "12_histology.py",
    "13_gamma_free.py",
    "14_simulation_power.py",
    "15_animal_batches.py",
]

if __name__ == "__main__":
    here = Path(__file__).resolve().parent / "scripts"
    skip = {"10_exact_permutation.py", "13_gamma_free.py", "14_simulation_power.py",
                                     "15_animal_batches.py"} if "--quick" in sys.argv else set()
    for s in SCRIPTS:
        if s in skip:
            continue
        t0 = time.time()
        print(f"\n=== {s} ===", flush=True)
        subprocess.run([sys.executable, str(here / s)], check=True)
        print(f"--- done in {time.time() - t0:.0f} s", flush=True)
