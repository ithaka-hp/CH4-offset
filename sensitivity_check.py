"""
Checks for the BioCCS policy commentary (companion to figure2_vintage.py).

Part A reproduces the base case of figure2_vintage.py (same parameters, same functions).
Part B gives the further sensitivity values quoted in Section 4 of the commentary.
"""
import numpy as np

T_GROW, YR_PLANT, M_HARV, F_CAP = 100, 1927, 1000.0, 0.90
K, P = 0.03, 3.0

# IRF of Jeltsch-Thoemmes & Joos (2020), Table 2, CO2
A0, A, TAU = 0.008, np.array([0.044, 0.112, 0.224, 0.310, 0.297]), np.array([68521.0, 5312.0, 362.0, 47.0, 6.0])

def irf(t):
    t = np.asarray(t, dtype=float)
    return np.where(t < 0, 0.0, A0 + np.sum(A * np.exp(-t[..., None] / TAU), axis=-1))

def stand(k, p, t_grow=T_GROW, m_harv=M_HARV):
    """Annual removals dM_i (t CO2), booked at mid-year, scaled to m_harv at harvest."""
    mmax = m_harv / (1.0 - np.exp(-k * t_grow)) ** p
    M = mmax * (1.0 - np.exp(-k * np.arange(0, t_grow + 1))) ** p
    return np.diff(M), np.arange(1, t_grow + 1) - 0.5

def share(dM, t_rem, t_eval):
    """Share of the removals dM that is still absent from the atmosphere at age t_eval."""
    return float(np.sum(dM * irf(t_eval - t_rem)) / np.sum(dM))

if __name__ == "__main__":
    print("A. Base case (k = 0.03, p = 3, rotation of 100 yr)")
    dM, tr = stand(K, P)
    ma = float(np.sum(tr * dM) / np.sum(dM)); s = share(dM, tr, T_GROW)
    print(f"   mean age of removal {ma:.1f} yr -> year {YR_PLANT + ma:.0f}, {T_GROW - ma:.1f} yr before harvest")
    print(f"   still absent in 2027: {F_CAP * M_HARV * s:.1f} t of 900 t = {100 * s:.1f}%; returned {F_CAP * M_HARV * (1 - s):.1f} t")
    print(f"   overstatement of the removal unit: {100 * (1 / s - 1):.0f}%")
    print(f"   IRF(50) = {irf(np.array([50.0]))[0]:.3f}, IRF(100) = {irf(np.array([100.0]))[0]:.3f}")
    print(f"   increment peaks at {np.log(P) / K:.1f} yr; stock at 100 yr = {100 * (1 - np.exp(-K * 100)) ** P:.1f}% of the asymptote")

    print("B. Sensitivity (share of the stored amount still absent at harvest)")
    grid = [share(*stand(k, p), T_GROW) for k in (0.02, 0.03, 0.04, 0.05) for p in (2.5, 3.0, 3.5, 4.0)]
    print(f"   k = 0.02-0.05 yr^-1, p = 2.5-4: {100 * min(grid):.2f}% to {100 * max(grid):.2f}%")
    print(f"   k = 0.04 yr^-1, p = 3 (slowest genus rate in Bukoski et al. 2022): {100 * share(*stand(0.04, 3.0), T_GROW):.2f}%")
    print(f"   linear accumulation over 100 yr: {100 * share(np.ones(100), np.arange(1, 101) - 0.5, 100):.2f}%")
    for T in (60, 120):
        print(f"   rotation of {T} yr (k = 0.03, p = 3): {100 * share(*stand(K, P, T), T):.2f}%")
