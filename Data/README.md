# Data

Data of the study *"From Cohesion to Disruption: A Network-Based Characterization of
High-Fat Diet-Induced Metabolic Dysregulation"*.

Fifteen male New Zealand White rabbits were assigned to a standard diet (**Control**, n = 8)
or to the same diet supplemented with 10% corn oil and 1% cholesterol (**HFD+C**, n = 7)
for 60 days. Blood samples were taken after an overnight fast at 0, 30 and 60 days.

## `experimental-data.csv`

One row per animal; comma-separated, decimal point, UTF-8.

| Column | Description |
|---|---|
| `No.` | Order of the animal within its group |
| `Group` | `Control` or `HFD+C` |
| `Rabbit_ID` | Identification number of the animal |
| `<Variable>_<time> (<unit>)` | Value of the variable at day 0, 30 or 60 (`_0d`, `_30d`, `_60d`) |

Variables (22, each at three time points):

| Variable | Description | Unit |
|---|---|---|
| `Glucose` | Glucose | mmol/L |
| `Triglycerides` | Triglycerides | mmol/L |
| `Total_cholesterol` | Total cholesterol | mmol/L |
| `LDL_C` | Low-density lipoprotein cholesterol | mmol/L |
| `HDL_C` | High-density lipoprotein cholesterol | mmol/L |
| `CK` | Creatine kinase | U/L |
| `Albumin` | Albumin | g/L |
| `ALT` | Alanine transaminase | U/L |
| `AST` | Aspartate transaminase | U/L |
| `AP` | Alkaline phosphatase | U/L |
| `Globulins` | Globulins | g/L |
| `Total_protein` | Total protein | g/L |
| `Urea` | Urea | mmol/L |
| `Creatinine` | Creatinine | µmol/L |
| `Ca` | Calcium | mmol/L |
| `K` | Potassium | mmol/L |
| `Na` | Sodium | mmol/L |
| `P` | Phosphate | mmol/L |
| `Cl` | Chloride | mmol/L |
| `Anion_gap` | Anion gap | mmol/L |
| `SID` | Strong ion difference | mmol/L |
| `Body_weight` | Body weight | kg |

Body weight was recorded weekly; the values at 30 and 60 days are those recorded on days 28
and 56. There are no missing values.

The animals arrived at the facility in two batches, on different dates: rabbits 1–18 and
rabbits 32–43. The blood samples of each batch were analysed in a separate run. Both batches
include animals of both groups.

## `histology.csv`

Histological scores at the end of the experiment (day 60): steatosis and lobular
inflammation from 0 to 3, hepatocellular ballooning from 0 to 2, fibrosis from 0 to 4
and atherosclerosis from 0 to 6. Empty cells: not available.

| Column | Description |
|---|---|
| `Rabbit_ID`, `Group` | As above |
| `Atherosclerosis_60d` | Atherosclerosis |
| `Steatosis_60d` | Hepatic steatosis |
| `Inflammation_60d` | Lobular inflammation |
| `Ballooning_60d` | Hepatocellular ballooning |
| `Fibrosis_60d` | Hepatic fibrosis |

## Licence

The data are released under the Creative Commons Attribution 4.0 International licence
(CC BY 4.0); see [`LICENSE`](LICENSE). Please cite the article when you use them.
