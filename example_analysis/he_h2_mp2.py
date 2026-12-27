# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
# ---

# %% [markdown]
# # He + H2 van der Waals well
#
# MP2 in aug-cc-pVTZ with H2 fixed at `r` = 1.4 bohr, from `example_inputs/he_h2_mp2.json5`, and the
# Hartree-Fock energies of the same calculations. `README.md` says how to compute the data.
#
# The interaction energy is relative to the largest distance of the scan, at the same angle. It is not
# corrected for the basis set superposition error.

# %%
import matplotlib.pyplot as plt
import numpy as np
from common import (
    HARTREE_IN_INVERSE_CM,
    INK,
    MUTED,
    SERIES,
    read_surface,
    set_plot_style,
)
from scipy.interpolate import CubicSpline

set_plot_style()

he_h2 = read_surface("he_h2_mp2")
assert he_h2.correlation_energy is not None, "the scan was computed without a correlation energy"
distance, theta = he_h2.axes["R"], he_h2.axes["theta"]
total = he_h2.energy[0]  # The only value of r.
hartree_fock = total - he_h2.correlation_energy[0]

complete = np.isfinite(total).all(axis=1)
distance = distance[complete]
mp2, scf = [(energy[complete] - energy[complete][-1]) * HARTREE_IN_INVERSE_CM for energy in (total, hartree_fock)]

for name, interaction in [("Hartree-Fock", scf), ("MP2", mp2)]:
    row, column = np.unravel_index(np.argmin(interaction), interaction.shape)
    print(
        f"{name}: lowest point {interaction[row, column]:.2f} cm⁻¹ at R = {distance[row]:g} bohr, theta = {theta[column]:.1f}°"
    )

# %% [markdown]
# Cuts at three of the computed angles: solid lines with MP2, dashed ones with Hartree-Fock only.

# %%
fig, ax = plt.subplots(figsize=(6.4, 4))
fine = np.linspace(5, 12, 600)
shown = (distance >= 5) & (distance <= 12)
for color, index in zip(SERIES, [0, len(theta) // 2 - 1, len(theta) - 1], strict=True):
    ax.plot(fine, CubicSpline(distance, mp2[:, index])(fine), color=color, label=f"θ = {theta[index]:.1f}°")
    ax.plot(fine, CubicSpline(distance, scf[:, index])(fine), color=color, linestyle="dashed", linewidth=1.2)
    ax.plot(distance[shown], mp2[shown, index], "o", color=color, markersize=5, markeredgecolor="white")
ax.axhline(0, color=MUTED, linewidth=1)
ax.set(xlim=(5, 12), ylim=(-15, 15), xlabel="R [bohr]", ylabel="V [cm⁻¹]")
ax.set_title("He + H$_2$, aug-cc-pVTZ: MP2 (solid), Hartree-Fock (dashed)")
ax.legend(frameon=False, labelcolor=INK)
plt.show()
