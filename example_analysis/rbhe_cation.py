# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
# ---

# %% [markdown]
# # RbHe+ curve
#
# Restricted Hartree-Fock in def2-QZVPPD with an effective core potential for Rb, from
# `rbhe_cation_scan.json5`, `rbhe_cation_ghost_he.json5` and `rbhe_cation_ghost_rb.json5` in
# `example_inputs/`. `README.md` says how to compute the data.
#
# The interaction energy `V` is the energy of RbHe+ minus those of Rb+ and He, each with the basis functions
# of the other atom as a ghost (counterpoise correction). Without the ghosts, He in the molecule would gain
# energy just from the functions of Rb: 0.6 cm⁻¹ near the minimum, and still 5% of `V` at 20 bohr.
#
# At large distance the charge of Rb+ polarises He, and `V` approaches `-α / (2 R⁴)` with the polarisability
# `α` of He. It comes from a fit of `-α / (2 R⁴) - C / R⁶` to the points from `FIT_FROM` on. He alone has
# 1.318 bohr³ in this basis set (from its energy in a weak electric field, by PySCF).
#
# Left: `V`, with the polarisation energy alone as the dashed line. Right: `-2 R⁴ V`, which goes to `α`.

# %%
import matplotlib.pyplot as plt
import numpy as np
from common import (
    BOHR_IN_ANGSTROM,
    HARTREE_IN_INVERSE_CM,
    INK,
    MUTED,
    SERIES,
    read_surface,
    set_plot_style,
)
from scipy.interpolate import CubicSpline

FIT_FROM = 12.0  # bohr

set_plot_style()

rbhe, rb, he = (read_surface(f"rbhe_cation_{name}") for name in ("scan", "ghost_he", "ghost_rb"))
interaction = rbhe.energy - rb.energy - he.energy
found = np.isfinite(interaction)
distance, interaction = rbhe.axes["R"][found], interaction[found]

# -2 R⁴ V = α + 2 C / R² is a straight line in 1 / R².
far = distance >= FIT_FROM
_, polarisability = np.polyfit(distance[far] ** -2, -2 * distance[far] ** 4 * interaction[far], 1)

curve = CubicSpline(distance, interaction * HARTREE_IN_INVERSE_CM)
stationary = curve.derivative().roots(extrapolate=False)
r_min = float(stationary[np.argmin(curve(stationary))])
depth = -float(curve(r_min))
print(f"RbHe+ minimum: R = {r_min:.3f} bohr = {r_min * BOHR_IN_ANGSTROM:.3f} Å, {depth:.1f} cm⁻¹ deep")
print(f"Polarisability of He from the points at R ≥ {FIT_FROM:g} bohr: {polarisability:.3f} bohr³")

fine = np.linspace(distance[0], distance[-1], 400)
fig, (left, right) = plt.subplots(1, 2, figsize=(9.6, 4))
polarisation = -polarisability / (2 * fine**4) * HARTREE_IN_INVERSE_CM
left.plot(fine, polarisation, "--", color=MUTED, linewidth=1.2, label="−α / 2R$^4$")
left.plot(fine, curve(fine), color=SERIES[0])
left.plot(
    distance,
    interaction * HARTREE_IN_INVERSE_CM,
    "o",
    color=SERIES[0],
    markersize=5,
    markeredgecolor="white",
    label="computed",
)
left.axhline(0, color=MUTED, linewidth=1)
left.set(ylim=(-1.4 * depth, 2 * depth), xlabel="R [bohr]", ylabel="V [cm$^{-1}$]", title="RbHe$^+$, RHF/def2-QZVPPD")
left.legend(frameon=False, labelcolor=INK)
outside = distance >= r_min
right.axhline(polarisability, linestyle="--", color=MUTED, linewidth=1.2, label=f"α = {polarisability:.3f}")
right.plot(
    distance[outside],
    -2 * distance[outside] ** 4 * interaction[outside],
    "o-",
    color=SERIES[0],
    markersize=5,
    markeredgecolor="white",
    label="computed",
)
right.set(xlabel="R [bohr]", ylabel="−2 R$^4$ V [bohr$^3$]", title="Approach to the polarisation of He")
right.legend(frameon=False, labelcolor=INK)
plt.show()
