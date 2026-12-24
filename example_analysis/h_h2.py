# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
# ---

# %% [markdown]
# # H + H2 surface
#
# Restricted open-shell Hartree-Fock in aug-cc-pVTZ with H2 fixed at `r` = 1.4 bohr, from
# `example_inputs/h_h2.json5`. `README.md` says how to compute the data.
#
# The interaction energy is relative to the largest distance of the scan, at the same angle. As for
# He + H2 (`he_h2.py`), the angles are Gauss-Legendre nodes for the expansion in even Legendre polynomials.
# At a distance with a missing point the quadrature is impossible, so it is left out.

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

DEGREES = [0, 2, 4, 6]

set_plot_style()

h_h2 = read_surface("h_h2")
distance, theta = h_h2.axes["R"], h_h2.axes["theta"]
energy = h_h2.energy[0]  # The only value of r.

complete = np.isfinite(energy).all(axis=1)
distance, energy = distance[complete], energy[complete]
interaction = (energy - energy[-1]) * HARTREE_IN_INVERSE_CM
coefficients, _ = legendre_coefficients(interaction, theta, h_h2.weights["theta"], DEGREES)
row, column = np.unravel_index(np.argmin(interaction), interaction.shape)
print(f"lowest point: {interaction[row, column]:.3f} cm⁻¹ at R = {distance[row]:g} bohr, theta = {theta[column]:.1f}°")

# %% [markdown]
# The repulsive wall. Left: the isotropic part `V_0` and the leading anisotropy `V_2`. Right: the energy at
# three of the computed angles relative to `V_0`. Beyond 3 bohr H is repelled more at the ends of H2 than at
# its side, by an amount that is small beside `V_0`. Closer in, where H is about as far from the nearer atom
# of H2 as the two atoms are from each other, the order of the angles changes.

# %%
fig, (expansion, cuts) = plt.subplots(1, 2, figsize=(9.6, 4))
wall = distance <= 7
for color, order in zip(SERIES[:2], range(2), strict=True):
    size = coefficients[wall, order]
    label = f"$V_{DEGREES[order]}$"
    expansion.plot(distance[wall], size, "o-", color=color, markersize=5, markeredgecolor="white", label=label)
expansion.set(yscale="log", xlabel="R [bohr]", ylabel="$V_l$ [cm⁻¹]", title="H + H$_2$, ROHF/aug-cc-pVTZ")
expansion.legend(frameon=False, labelcolor=INK)
for color, index in zip(SERIES, [0, 1, 3], strict=True):
    ratio = interaction[wall, index] / coefficients[wall, 0]
    label = f"θ = {theta[index]:.1f}°"
    cuts.plot(distance[wall], ratio, "o-", color=color, markersize=5, markeredgecolor="white", label=label)
cuts.axhline(1, color=MUTED, linewidth=1)
cuts.set(xlabel="R [bohr]", ylabel="V / $V_0$", title="Anisotropy")
cuts.legend(frameon=False, labelcolor=INK)
plt.show()
