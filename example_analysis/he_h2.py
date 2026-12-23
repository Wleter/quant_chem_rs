# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
# ---

# %% [markdown]
# # He + H2 surface
#
# Restricted Hartree-Fock in aug-cc-pVTZ with H2 fixed at `r` = 1.4 bohr, from
# `example_inputs/he_h2.json5`. `README.md` says how to compute the data.
#
# The interaction energy is relative to the largest distance of the scan, at the same angle.
#
# The angles are Gauss-Legendre nodes in `cos(theta)` from 0 to 90 degrees, which is the whole
# surface because the atoms of H2 are equal. Only even Legendre polynomials contribute then:
# `V(R, theta) = sum_l V_l(R) P_l(cos(theta))`, with
# `V_l(R) = (2l + 1) * integral_0^1 V(R, theta) P_l(x) dx`, `x = cos(theta)`.
#
# At a distance with a missing point the quadrature is impossible, so it is left out.
#
# Hartree-Fock has no dispersion, so the well in the tail is far shallower than the real one.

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
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from scipy.interpolate import CubicSpline
from scipy.special import eval_legendre

BLUES = LinearSegmentedColormap.from_list("blues", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])

set_plot_style()

he_h2 = read_surface("he_h2")
distance, theta = he_h2.axes["R"], he_h2.axes["theta"]
energy = he_h2.energy[0]  # The only value of r.

complete = np.isfinite(energy).all(axis=1)
distance, energy = distance[complete], energy[complete]
interaction = (energy - energy[-1]) * HARTREE_IN_INVERSE_CM

DEGREES = [0, 2, 4, 6]
cosine = np.cos(np.radians(theta))
polynomials = np.array([eval_legendre(degree, cosine) for degree in DEGREES])
norms = 2 * np.array(DEGREES) + 1
coefficients = norms * ((interaction * he_h2.weights["theta"]) @ polynomials.T)

# How well the expansion gives back the computed energies.
error = np.abs(coefficients @ polynomials - interaction)
print(f"Legendre expansion up to l = {DEGREES[-1]}: largest error {error.max():.2g} cm⁻¹ at {interaction.max():.0f} cm⁻¹,")
print(f"beyond R = 6 bohr {error[distance >= 6].max():.2g} cm⁻¹")
row, column = np.unravel_index(np.argmin(interaction), interaction.shape)
print(f"lowest point: {interaction[row, column]:.3f} cm⁻¹ at R = {distance[row]:g} bohr, theta = {theta[column]:.1f}°")

# %% [markdown]
# The surface in the plane of the molecule: He at the point `(x, z)`, H2 along the z axis. The colour
# and the contours are logarithmic. The scan starts at `R` = 3 bohr, so the middle is empty.

# %%
MAP_RADIUS = 9  # bohr

radial = CubicSpline(distance, coefficients)
x, z = np.meshgrid(np.linspace(-MAP_RADIUS, MAP_RADIUS, 401), np.linspace(-MAP_RADIUS, MAP_RADIUS, 401))
big_r = np.hypot(x, z)
inside = (big_r >= distance[0]) & (big_r <= MAP_RADIUS)
values = np.full_like(big_r, np.nan)
angular = np.array([eval_legendre(degree, z[inside] / big_r[inside]) for degree in DEGREES])
values[inside] = np.einsum("pl,lp->p", radial(big_r[inside]), angular)

levels = [1, 3, 10, 30, 100, 300, 1000, 3000, 10000]
fig, ax = plt.subplots(figsize=(6.6, 5.4))
positive = np.where(values > 0, values, np.nan)
filled = ax.contourf(x, z, positive, levels=levels, cmap=BLUES, norm=LogNorm(levels[0], levels[-1]))
ax.contour(x, z, positive, levels=levels, colors="white", linewidths=0.8)
ax.contour(x, z, values, levels=[0], colors=INK, linewidths=1.2, linestyles="dashed")
h_atom = float(he_h2.axes["r"][0]) / 2
ax.plot([0, 0], [-h_atom, h_atom], "o-", color=INK, markersize=10, markeredgecolor="white")
ax.annotate("H$_2$", (0, 0), xytext=(0.6, 0), color=INK, va="center")
colorbar = fig.colorbar(filled, ax=ax, ticks=levels, format="%g", label="V [cm⁻¹]")
colorbar.outline.set_visible(False)
ax.set(xlabel="x [bohr]", ylabel="z [bohr]", title="He + H$_2$, RHF/aug-cc-pVTZ (dashed: V = 0)", aspect="equal")
ax.grid(False)
plt.show()

# %% [markdown]
# Cuts at three of the computed angles: the wall on a logarithmic scale, and the tail on a linear one.

# %%
fig, (wall, tail) = plt.subplots(1, 2, figsize=(9.6, 4))
fine = np.linspace(distance[0], 12, 600)
for color, index in zip(SERIES, [0, len(theta) // 2 - 1, len(theta) - 1], strict=True):
    cut = CubicSpline(distance, interaction[:, index])(fine)
    label = f"θ = {theta[index]:.1f}°"
    wall.plot(fine, np.where(cut > 0, cut, np.nan), color=color, label=label)
    tail.plot(fine, cut, color=color, label=label)
    shown = (distance >= 6.5) & (distance <= 12)
    tail.plot(distance[shown], interaction[shown, index], "o", color=color, markersize=5, markeredgecolor="white")
wall.set(yscale="log", xlim=(3, 7), ylim=(1, 2e4), xlabel="R [bohr]", ylabel="V [cm⁻¹]", title="Repulsive wall")
tail.set(xlim=(6.5, 12), ylim=(-0.5, 2), xlabel="R [bohr]", ylabel="V [cm⁻¹]", title="Tail")
tail.axhline(0, color=MUTED, linewidth=1)
tail.legend(frameon=False, labelcolor=INK)
plt.show()

# %% [markdown]
# The Legendre coefficients at the wall: `V_0` is the isotropic part and `V_2` the leading
# anisotropy. `V_2` is positive here, so He is repelled more at the ends of H2 than at its side. In
# the tail it changes sign, as the cuts show.

# %%
fig, ax = plt.subplots(figsize=(6.4, 4))
near = distance <= 6
for color, order in zip(SERIES, range(3), strict=True):
    size = coefficients[near, order]
    ax.plot(distance[near], size, "o-", color=color, markersize=5, markeredgecolor="white")
    ax.annotate(f"$V_{DEGREES[order]}$", (distance[near][-1], size[-1]), xytext=(6, 0), textcoords="offset points", color=INK)
ax.set(yscale="log", xlim=(2.9, 6.5), xlabel="R [bohr]", ylabel="$V_l$ [cm⁻¹]", title="He + H$_2$, Legendre coefficients")
plt.show()
