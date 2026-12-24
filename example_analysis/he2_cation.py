# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
# ---

# %% [markdown]
# # He2+ curve
#
# Unrestricted Hartree-Fock in aug-cc-pVTZ, from `example_inputs/he2_cation_scan.json5`. `README.md` says
# how to compute the data.
#
# Left: the energy relative to the largest distance, which is close to separate He and He+.
#
# Right: the dipole moment about the middle of the molecule. It is zero while the atoms share the charge.
# With the whole charge on one atom it is `R / 2`, the dashed line. Which atom gets the charge is arbitrary,
# so only the size is shown. The change happens within about 1 bohr; an exact solution would share the
# charge at every distance.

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

SYMMETRIC_UP_TO = 3.2  # bohr, the last computed point where the atoms share the charge

set_plot_style()

he2 = read_surface("he2_cation_scan")
assert he2.dipole is not None, "the scan has no dipole moments"
found = np.isfinite(he2.energy)
distance, energy, dipole = he2.axes["R"][found], he2.energy[found], np.abs(he2.dipole[found, 2])

# The curvature changes suddenly where the charge localises, so the spline ends before it.
bound = distance <= SYMMETRIC_UP_TO
curve = CubicSpline(distance[bound], energy[bound])
stationary = curve.derivative().roots(extrapolate=False)
r_min = float(stationary[np.argmin(curve(stationary))])
e_min = float(curve(r_min))
depth = (energy[-1] - e_min) * HARTREE_IN_EV
print(f"He2+ minimum: R = {r_min:.4f} bohr = {r_min * BOHR_IN_ANGSTROM:.4f} Å, E = {e_min:.8f} hartree")
print(f"{depth:.3f} eV below the energy at R = {distance[-1]:g} bohr")

fig, (left, right) = plt.subplots(1, 2, figsize=(9.6, 4))
relative = (energy - energy[-1]) * HARTREE_IN_EV
left.plot(distance, relative, "o-", color=SERIES[0], markersize=5, markeredgecolor="white")
left.axhline(0, color=MUTED, linewidth=1)
left.set(xlabel="R [bohr]", ylabel=f"E − E({distance[-1]:g} bohr) [eV]", title="He$_2^+$, UHF/aug-cc-pVTZ")
right.plot(distance, distance / 2, "--", color=MUTED, linewidth=1.2, label="charge on one atom")
right.plot(distance, dipole, "o-", color=SERIES[0], markersize=5, markeredgecolor="white", label="computed")
right.set(xlabel="R [bohr]", ylabel="|dipole moment| [e bohr]", title="Localisation of the charge")
right.legend(frameon=False, labelcolor=INK)
plt.show()
