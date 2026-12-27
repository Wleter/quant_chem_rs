# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
# ---

# %% [markdown]
# # H + H2 van der Waals well
#
# MP2 on top of restricted open-shell Hartree-Fock in aug-cc-pVTZ with H2 fixed at `r` = 1.4 bohr, from
# `example_inputs/h_h2_mp2.json5`, and the Hartree-Fock energies of the same calculations. `README.md` says
# how to compute the data.
#
# The interaction energy is relative to the largest distance of the scan, at the same angle. It is not
# corrected for the basis set superposition error. As for He + H2 (`he_h2.py`), the angles are
# Gauss-Legendre nodes for the expansion in even Legendre polynomials.

# %%
import matplotlib.pyplot as plt
import numpy as np
from common import (
    HARTREE_IN_INVERSE_CM,
    INK,
    MUTED,
    SERIES,
    legendre_coefficients,
    read_surface,
    set_plot_style,
)
from scipy.interpolate import CubicSpline

DEGREES = [0, 2, 4, 6]

set_plot_style()

h_h2 = read_surface("h_h2_mp2")
assert h_h2.correlation_energy is not None, "the scan was computed without a correlation energy"
distance, theta = h_h2.axes["R"], h_h2.axes["theta"]
total = h_h2.energy[0]  # The only value of r.
hartree_fock = total - h_h2.correlation_energy[0]

complete = np.isfinite(total).all(axis=1)
distance = distance[complete]
mp2, scf = [(energy[complete] - energy[complete][-1]) * HARTREE_IN_INVERSE_CM for energy in (total, hartree_fock)]

for name, interaction in [("Hartree-Fock", scf), ("MP2", mp2)]:
    row, column = np.unravel_index(np.argmin(interaction), interaction.shape)
    print(
        f"{name}: lowest point {interaction[row, column]:.2f} cm⁻¹ at R = {distance[row]:g} bohr, theta = {theta[column]:.1f}°"
    )

# %% [markdown]
# The isotropic part `V_0` and the leading anisotropy `V_2`: solid lines with MP2, dashed ones with
# Hartree-Fock only.

# %%
fig, ax = plt.subplots(figsize=(6.4, 4))
fine = np.linspace(5, 12, 600)
shown = (distance >= 5) & (distance <= 12)
mp2_coefficients, scf_coefficients = [
    legendre_coefficients(interaction, theta, h_h2.weights["theta"], DEGREES)[0] for interaction in (mp2, scf)
]
for color, order in zip(SERIES[:2], range(2), strict=True):
    with_mp2, without = mp2_coefficients[:, order], scf_coefficients[:, order]
    ax.plot(fine, CubicSpline(distance, with_mp2)(fine), color=color, label=f"$V_{DEGREES[order]}$")
    ax.plot(fine, CubicSpline(distance, without)(fine), color=color, linestyle="dashed", linewidth=1.2)
    ax.plot(distance[shown], with_mp2[shown], "o", color=color, markersize=5, markeredgecolor="white")
ax.axhline(0, color=MUTED, linewidth=1)
ax.set(xlim=(5, 12), ylim=(-25, 25), xlabel="R [bohr]", ylabel="$V_l$ [cm⁻¹]")
ax.set_title("H + H$_2$, aug-cc-pVTZ: MP2 (solid), ROHF (dashed)")
ax.legend(frameon=False, labelcolor=INK)
plt.show()
