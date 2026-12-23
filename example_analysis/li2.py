# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
# ---

# %% [markdown]
# # Li2 curve
#
# Restricted Hartree-Fock in cc-pVTZ, from `example_inputs/li2_scan.json5`. `README.md` says how to
# compute the data.
#
# The energy relative to the minimum. Restricted Hartree-Fock keeps both valence electrons in one
# orbital at any distance, so the curve rises above the energy of two separate atoms: the
# dissociation energy can't be read off at large `R`.
#
# The minimum is that of a cubic spline through the computed points.

# %%
import matplotlib.pyplot as plt
import numpy as np
from common import (
    BOHR_IN_ANGSTROM,
    HARTREE_IN_EV,
    INK,
    MUTED,
    SERIES,
    read_surface,
    set_plot_style,
)
from scipy.interpolate import CubicSpline

set_plot_style()

li2 = read_surface("li2_scan")
distance, energy = li2.axes["R"], li2.energy
found = np.isfinite(energy)
distance, energy = distance[found], energy[found]

curve = CubicSpline(distance, energy)
stationary = curve.derivative().roots(extrapolate=False)
r_min = float(stationary[np.argmin(curve(stationary))])
e_min = float(curve(r_min))
print(f"Li2 minimum: R = {r_min:.4f} bohr = {r_min * BOHR_IN_ANGSTROM:.4f} Å, E = {e_min:.8f} hartree")

fine = np.linspace(distance[0], distance[-1], 400)
fig, ax = plt.subplots(figsize=(6.4, 4))
ax.plot(fine, (curve(fine) - e_min) * HARTREE_IN_EV, color=SERIES[0])
ax.plot(distance, (energy - e_min) * HARTREE_IN_EV, "o", color=SERIES[0], markersize=5, markeredgecolor="white")
ax.annotate(
    f"minimum at {r_min:.2f} bohr",
    (r_min, 0),
    xytext=(r_min + 1.2, 0.03),
    color=INK,
    va="center",
    arrowprops={"arrowstyle": "-", "color": MUTED},
)
ax.set(xlabel="R [bohr]", ylabel="E − E(minimum) [eV]", title="Li$_2$, RHF/cc-pVTZ")
plt.show()
