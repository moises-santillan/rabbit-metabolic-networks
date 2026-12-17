# rabbit-metabolic-networks

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25341482.svg)](https://doi.org/10.5281/zenodo.25341482)

Data and code for the article

> Zabaleta-Ortega Á, Guzmán-Vargas L, Mas-Oliva J, Santillán M, Gutiérrez-Vidal R.
> **From Cohesion to Disruption: A Network-Based Characterization of High-Fat Diet-Induced
> Metabolic Dysregulation.** *Manuscript submitted for publication.*

The study uses multilayer similarity networks to describe how a high-fat diet supplemented
with cholesterol (HFD+C) changes the biochemical phenotype of rabbits. Twenty-one
biochemical variables and body weight were measured in control (n = 8) and HFD+C (n = 7)
New Zealand White rabbits at 0, 30 and 60 days, and liver and aortic histology was scored
at 60 days. For each group and time point, a 22-layer network links animals with similar
changes from baseline in each variable; the connectivity, overlap between layers and von
Neumann entropy of these networks summarize how cohesive the group is.

## Contents

```
Data/   experimental data (biochemistry, body weight, histology) and their description
Code/   Python code that reproduces every computation, table and figure of the article
        and its Supplementary Information
```

See [`Data/README.md`](Data/README.md) for the data files and their columns, and
[`Code/README.md`](Code/README.md) for what each script reproduces.

## Reproducing the analyses

Requires Python 3.10 or later.

```bash
git clone https://github.com/moises-santillan/rabbit-metabolic-networks.git
cd rabbit-metabolic-networks/Code
pip install -r requirements.txt
python run_all.py            # everything (about 30 minutes on a laptop)
python run_all.py --quick    # skip the four slowest scripts (about 8 minutes)
```

Results (CSV) are written to `Code/outputs/results/` and figures (PNG) to
`Code/outputs/figures/`. All random steps use fixed seeds, so the outputs are reproducible.

## Licence

- Code: MIT licence ([`LICENSE`](LICENSE)).
- Data: Creative Commons Attribution 4.0 International ([`Data/LICENSE`](Data/LICENSE)).

## Citation

If you use the data or the code, please cite the article (see [`CITATION.cff`](CITATION.cff)).
The data and code are archived in Zenodo: https://doi.org/10.5281/zenodo.25341482 (this DOI always resolves to the
latest version; each release also has its own version DOI, listed on the Zenodo page).

## Contact

Moisés Santillán (msantillan@cinvestav.mx), Lev Guzmán-Vargas (lguzmanv@ipn.mx) and
Roxana Gutiérrez-Vidal (roxana.gutierrezv@cinvestav.mx).
