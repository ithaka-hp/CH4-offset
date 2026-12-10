# BioCCS: vintage and atmospheric effect of the removal behind a certified unit

Calculation and figures for the policy commentary on the dating of removals
certified under the EU CRCF for BioCCS.

## What is computed

A forest stand grows for 100 years (1927-2027) along a Chapman-Richards function

    M(t) = Mmax (1 - exp(-k t))^p

scaled so that the stand holds 1,000 t CO2 at harvest, with k = 0.03 yr^-1 and p = 3
(illustrative values; p = 3 is the von Bertalanffy form of the function). The annual increments
dM_i are the removals from the atmosphere, booked at mid-year.

At harvest, 90% of the carbon (900 t CO2) is captured and stored; 10% is lost as
capture losses.

The reduction of atmospheric CO2 attributable to the stored share at time t is
(Equation 1 of the commentary)

    R(t) = 0.9 * sum_i dM_i * IRF(t - t_i)

with the impulse response function of Jeltsch-Thoemmes and Joos (2020),

    IRF(t) = a0 + sum_{j=1..5} a_j exp(-t / tau_j)

a0 = 0.008; a = 0.044, 0.112, 0.224, 0.310, 0.297; tau = 68521, 5312, 362, 47, 6 yr.

This is compared with the same IRF applied to a single pulse of 900 t CO2 removed in
2027, which is what a certificate issued in 2027 implies.

## Results (base case)

| Quantity | Value |
|---|---|
| Mean age of removal | 49 yr after planting (mean year 1976, 51 yr before harvest) |
| Remaining effect of the stored share at harvest, 2027 | 438 t CO2 (49% of 900 t) |
| Remaining effect of the stored share in 2127 | 291 t CO2 |
| Remaining effect of a 900 t pulse removed in 2027, in 2127 | 332 t CO2 |
| Excess claim of the certificate, integrated 2027-2127 | about 11,300 t CO2 yr |

Sensitivity over k = 0.02-0.05 yr^-1 and p = 2.5-4: mean year of removal 36-68 yr
before harvest; retained effect at harvest 43-55% of the stored amount. The full
grid is printed by `figure2_vintage.py`.

Further cases, printed by `sensitivity_check.py`: linear accumulation over 100 yr,
50%; rotations of 60 and 120 yr with k = 0.03 yr^-1 and p = 3, 60% and 44%;
k = 0.04 yr^-1 with p = 3, the slowest genus rate in Bukoski et al. (2022), 46%.

## Figures

Figure 1 (`figure1_scene.py`) shows the argument in one scene: (1) the part of a
removal of 100 t CO2 still absent from the atmosphere after 0 to 100 years; (2) the
annual uptake behind the stored 900 t, 1927-2027, split into the part still absent
in 2027 (438 t) and the part returned by the ocean and the land (462 t); (3) the
conversion of 2027; (4) the stored 900 t in the atmosphere of 2027 and on the
removal unit.

Figure 2 (`figure2_vintage.py`) shows (a) the annual removal and the carbon stock of
the stand and (b) the atmospheric effect of the removal behind the stored 900 t,
compared with 900 t removed in 2027.

## Files

- `figure1_scene.py` - Figure 1
- `Figure_1.png`, `Figure_1.pdf`, `Figure_1.svg` - Figure 1 (PDF and SVG with text as outlines)
- `Figure_1_data.csv` - data of Figure 1: annual uptake behind the stored 900 t and its
  parts still absent and returned in 2027, by year; part of a removal of 100 t still
  absent, by years since the removal
- `figure2_vintage.py` - calculation and Figure 2 (formerly `figure1_vintage.py`)
- `Figure_2.png`, `Figure_2.pdf` - Figure 2 (formerly `Figure_1.png`, `Figure_1.pdf`)
- `Figure_2_data.csv` - annual removals, stock and both effect curves, 1927-2127
  (formerly `Figure_1_data.csv`)
- `run_output.txt` - console output of `figure2_vintage.py`, including the sensitivity grid
- `sensitivity_check.py` - base case and the further sensitivity cases

## Usage

    pip install numpy matplotlib
    python figure1_scene.py
    python figure2_vintage.py
    python sensitivity_check.py

Figure 1 is laid out for the Inter font (https://rsms.me/inter). Without it the script
falls back to DejaVu Sans and some labels may shift. The PDF of Figure 1 in this
repository was made from the SVG with `rsvg-convert -f pdf -o Figure_1.pdf Figure_1.svg`.

## References

Bukoski, J.J. et al. (2022). Rates and drivers of aboveground carbon accumulation in
global monoculture plantation forests. Nature Communications 13, 4206.

Jeltsch-Thoemmes, A. & Joos, F. (2020). Modeling the evolution of pulse-like
perturbations in atmospheric carbon and carbon isotopes: the role of
weathering-sedimentation imbalances. Climate of the Past 16, 423-451.

Richards, F.J. (1959). A flexible growth function for empirical use.
Journal of Experimental Botany 10, 290-300.

Schmidt, H.-P. & Hagemann, N. (2026). Methane emissions offsetting with temporary
carbon sinks.
