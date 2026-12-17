# From Cohesion to Disruption — analysis code

Python code that reproduces every computation, table and figure of the manuscript
*"From Cohesion to Disruption: A Network-Based Characterization of High-Fat Diet-Induced
Metabolic Dysregulation"* and its Supplementary Information, from the data in `../Data`.

## Quick start

```bash
cd Code
pip install -r requirements.txt
python run_all.py            # everything (about 30 minutes on a laptop)
python run_all.py --quick    # skip the four slow scripts (10, 13, 14 and 15; about 8 minutes)
```

Each script can also be run on its own, e.g. `python scripts/06_network_analysis.py`.
Results (CSV) are written to `outputs/results/` and figures (PNG) to `outputs/figures/`.
All random steps use fixed seeds (`config.py`), so the outputs are reproducible.

Requires Python 3.10 or later. Tested with Python 3.13, NumPy 2.5, SciPy 1.18, pandas 3.0 and
matplotlib 3.11.

## Layout

```
Code/
├── config.py            parameters, seeds and methodological choices
├── run_all.py           runs every script in order
├── requirements.txt
├── netphys/             shared library
│   ├── data.py          reading the data; exclusion of one control animal
│   ├── networks.py      augmentation, fold changes, layers, links, Jaccard index,
│   │                    von Neumann entropy, entropy bands
│   ├── exclusion.py     all possible exclusions; choice of the representative one
│   ├── rewiring.py      degree-preserving rewiring null model
│   ├── stats.py         Wilcoxon tests, quartiles, group x time interaction test
│   └── plotting.py      shared figure functions
└── scripts/             one script per table or group of figures (below)
```

## What each script reproduces

| Script | Manuscript item | Main outputs |
|---|---|---|
| `01_table1_descriptive_stats.py` | Table 1 (medians, quartiles, Wilcoxon superscripts, group × time interaction) | `table1_descriptive_stats.csv`, `table1_rows.tex` |
| `02_figS1_boxplots.py` | Supplementary Fig. S1 | `figS1_boxplots.png` |
| `03_figS2_wilcoxon_pvalues.py` | Supplementary Fig. S2 | `figS2_wilcoxon_pvalues.png/.csv` |
| `04_figS3_gamma_sensitivity.py` | Supplementary Fig. S3 (choice of γ) | `figS3_vne_vs_gamma.png` |
| `05_figS5_vne_vs_size.py` | Supplementary Fig. S5 (entropy vs network size) | `figS5_vne_vs_size.png/.csv` |
| `06_network_analysis.py` | Results: connectivity, J_average, ⟨S⟩; Figs. 2 and 3; Table 2; Supplementary Figs. S8–S15 and Table S3 | `network_summary.csv`, `layer_entropy.csv`, `table2_entropy_by_block.csv`, `fig2_*.png`, `fig3_*.png`, `figS8`–`figS15_*.png` |
| `07_exclusion_sensitivity.py` | Every possible excluded control animal: Supplementary Table S1 and Fig. S6 | `exclusion_*.csv`, `figS6_exclusion_vne.png` |
| `08_rewiring_null_model.py` | Degree-preserving rewiring: Supplementary Table S4 | `rewiring_summary.csv` |
| `09_dispersion_baseline.py` | Network metrics vs conventional dispersion measures: Supplementary Section S8, Fig. S16 | `dispersion_vs_network_*.csv`, `figS16_dispersion_vs_network.png` |
| `10_exact_permutation.py` | Exact animal-level permutation tests: Table 3, Supplementary Table S2 | `exact_permutation_*.csv` |
| `11_individual_animals.py` | Leave-one-out influence (Fig. S7), departures (Table S5), isolation, similarity within and between batches of animals | `individual_*.csv`, `figS7_leave_one_out.png` |
| `12_histology.py` | Response types and liver histology: Fig. 4, Supplementary Table S6 | `fig4_individual_profiles.png`, `histology_*.csv` |
| `13_gamma_free.py` | Tests at every γ and for the area under the curve: Table 3, Supplementary Fig. S4 | `gamma_free_tests.csv`, `figS4_gamma_free.png` |
| `14_simulation_power.py` | Simulations: Supplementary Section S9, Fig. S17 | `simulation_power.csv`, `figS17_simulation_power.png` |
| `15_animal_batches.py` | Batches of animals (arrival date and analytical run): batch effect, batch-stratified exact tests, batch-adjusted response types (Supplementary Section S11, Table S7) | `batches_*.csv` |

## Analysis in brief

1. **Fold changes.** Every variable of every animal is divided by its own day-0 value.
2. **Exclusion.** One control animal is excluded so that both groups have seven animals. All
   eight possible exclusions are analysed; the one shown in the paper (rabbit 11) is the one
   whose control-group metrics are closest to the median of the eight.
3. **Augmentation.** Each animal gets five virtual replicates drawn uniformly in
   [0.95 x, 1.05 x] (on raw values, before normalisation), giving 42 records per group.
4. **Layers.** For each group, time point and variable, two records are linked if
   |x_i − x_j| ≤ γ·SD, with γ = 0.3 and SD computed over both groups.
5. **Metrics.** Fraction of links and Jaccard index between layers (for augmented data,
   from links between records of different animals); von Neumann entropy of each layer,
   S = −Σ λ ln λ, with ρ = L / Tr(D).
6. **Inference.** Exact permutation tests over all 3,432 divisions of the 14 animals into
   two groups of seven, each animal keeping its replicates; repeated for every γ, every
   excluded animal and every pair of removed animals.
7. **Null models.** Group-label permutation, variance equalization (z-scores within group)
   and degree-preserving rewiring.
8. **Individual animals.** z-scores of the fold changes relative to the controls,
   departures (|z| > 3), response types (hierarchical clustering) and liver histology.

All settings are in `config.py`, with comments.

## Data

See `../Data/README.md` for the description of the data files and their columns.
