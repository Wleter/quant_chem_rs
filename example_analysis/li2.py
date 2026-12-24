# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
# ---

# %% [markdown]
# # Li2 curves
#
# Hartree-Fock in cc-pVTZ, from `li2_scan.json5`, `li2_scan_uhf.json5` and `li2_triplet_scan.json5` in
# `example_inputs/`. `README.md` says how to compute the data.
#
# First the restricted curve of the ground state, relative to its minimum. Restricted Hartree-Fock keeps
# both valence electrons in one orbital at any distance, so the curve rises above the energy of two
# separate atoms: the dissociation energy can't be read off at large `R`.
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

# %% [markdown]
# The same curve with unrestricted Hartree-Fock, and the lowest triplet state with restricted open-shell
# Hartree-Fock, all relative to the unrestricted energy at the largest distance: two separate atoms.
#
# The unrestricted solution puts one valence electron on each atom at large `R`, so it dissociates
# correctly and meets the triplet there. It has a kink between 5.25 and 5.5 bohr, where two solutions cross,
# so the points are joined by straight lines. The triplet has no bond.

# %%
unrestricted, triplet = read_surface("li2_scan_uhf"), read_surface("li2_triplet_scan")
atoms = unrestricted.energy[-1]
print(f"RHF at R = {distance[-1]:g} bohr: {(energy[-1] - atoms) * HARTREE_IN_EV:.2f} eV above two atoms")
print(f"UHF: deepest point {(np.nanmin(unrestricted.energy) - atoms) * HARTREE_IN_EV:.3f} eV")

fig, ax = plt.subplots(figsize=(6.4, 4))
for color, label, distances, energies in (
    (SERIES[0], "singlet, RHF", distance, energy),
    (SERIES[1], "singlet, UHF", unrestricted.axes["R"], unrestricted.energy),
    (SERIES[2], "triplet, ROHF", triplet.axes["R"], triplet.energy),
):
    relative = (energies - atoms) * HARTREE_IN_EV
    ax.plot(distances, relative, "o-", color=color, markersize=5, markeredgecolor="white", label=label)
ax.axhline(0, color=MUTED, linewidth=1)
ax.set(ylim=(-0.3, 2.1), xlabel="R [bohr]", ylabel="E − E(Li + Li) [eV]", title="Li$_2$, cc-pVTZ")
ax.legend(frameon=False, labelcolor=INK)
plt.show()
