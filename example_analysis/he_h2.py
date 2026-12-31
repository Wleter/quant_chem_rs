# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
# ---

# %% [markdown]
# # He + H2 surface with Hartree-Fock, MP2, CCSD and CCSD(T)
#
# All in aug-cc-pVTZ with H2 fixed at `r` = 1.4 bohr, from `he_h2.json5`, `he_h2_mp2.json5`,
# `he_h2_ccsd.json5` and `he_h2_ccsd_t.json5` in `example_inputs/`. `README.md` says how to compute the data.
#
# The interaction energy is relative to the largest distance of the scan, at the same angle. It is not
# corrected for the basis set superposition error.
#
# The angles are Gauss-Legendre nodes in `cos(theta)` from 0 to 90 degrees, which is the whole
# surface because the atoms of H2 are equal. Only even Legendre polynomials contribute then:
# `V(R, theta) = sum_l V_l(R) P_l(cos(theta))`, with
# `V_l(R) = (2l + 1) * integral_0^1 V(R, theta) P_l(x) dx`, `x = cos(theta)`.
#
# At a distance with a missing point the quadrature is impossible, so it is left out.

# %%
import matplotlib.pyplot as plt
import numpy as np
from common import (
    INK,
    MUTED,
    SERIES,
    legendre_coefficients,
    read_interaction,
    set_plot_style,
)
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from scipy.interpolate import CubicSpline
from scipy.special import eval_legendre

BLUES = LinearSegmentedColormap.from_list("blues", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
SCANS = {"Hartree-Fock": "he_h2", "MP2": "he_h2_mp2", "CCSD": "he_h2_ccsd", "CCSD(T)": "he_h2_ccsd_t"}
COLORS = dict(zip(SCANS, [*SERIES, "#b5307a"], strict=True))
DEGREES = [0, 2, 4, 6]

set_plot_style()

surfaces = {method: read_interaction(scan) for method, scan in SCANS.items()}
expansions = {
    method: legendre_coefficients(surface.energy, surface.theta, surface.theta_weights, DEGREES)
    for method, surface in surfaces.items()
}
for method, surface in surfaces.items():
    surface.print_lowest_point(method)

ccsd = surfaces["CCSD"]
if ccsd.t1_diagnostic is not None:
    print(f"T₁ diagnostic of CCSD: {ccsd.t1_diagnostic.min():.4f} to {ccsd.t1_diagnostic.max():.4f}")

# How well the expansion gives back the computed energies.
coefficients, polynomials = expansions["CCSD"]
error = np.abs(coefficients @ polynomials - ccsd.energy)
print(f"Legendre expansion up to l = {DEGREES[-1]}: largest error {error.max():.2g} cm⁻¹ at {ccsd.energy.max():.0f} cm⁻¹,")
print(f"beyond R = 6 bohr {error[ccsd.distance >= 6].max():.2g} cm⁻¹")

# %% [markdown]
# The CCSD surface in the plane of the molecule: He at the point `(x, z)`, H2 along the z axis. The colour
# and the contours are logarithmic and show the repulsion; the well is outside the dashed line. The scan
# starts at `R` = 3 bohr, so the middle is empty.

# %%
MAP_RADIUS = 9  # bohr
BOND_LENGTH = 1.4  # bohr

radial = CubicSpline(ccsd.distance, coefficients)
x, z = np.meshgrid(np.linspace(-MAP_RADIUS, MAP_RADIUS, 401), np.linspace(-MAP_RADIUS, MAP_RADIUS, 401))
big_r = np.hypot(x, z)
inside = (big_r >= ccsd.distance[0]) & (big_r <= MAP_RADIUS)
values = np.full_like(big_r, np.nan)
angular = np.array([eval_legendre(degree, z[inside] / big_r[inside]) for degree in DEGREES])
values[inside] = np.einsum("pl,lp->p", radial(big_r[inside]), angular)

levels = [1, 3, 10, 30, 100, 300, 1000, 3000, 10000]
fig, ax = plt.subplots(figsize=(6.6, 5.4))
positive = np.where(values > 0, values, np.nan)
filled = ax.contourf(x, z, positive, levels=levels, cmap=BLUES, norm=LogNorm(levels[0], levels[-1]))
ax.contour(x, z, positive, levels=levels, colors="white", linewidths=0.8)
ax.contour(x, z, values, levels=[0], colors=INK, linewidths=1.2, linestyles="dashed")
ax.plot([0, 0], [-BOND_LENGTH / 2, BOND_LENGTH / 2], "o-", color=INK, markersize=10, markeredgecolor="white")
ax.annotate("H$_2$", (0, 0), xytext=(0.6, 0), color=INK, va="center")
colorbar = fig.colorbar(filled, ax=ax, ticks=levels, format="%g", label="V [cm⁻¹]")
colorbar.outline.set_visible(False)
ax.set(xlabel="x [bohr]", ylabel="z [bohr]", title="He + H$_2$, CCSD/aug-cc-pVTZ (dashed: V = 0)", aspect="equal")
ax.grid(False)
plt.show()

# %% [markdown]
# The van der Waals well at three of the computed angles. Hartree-Fock has no dispersion, so its well is far
# shallower than those with a correlation energy. CCSD lacks the excitations of three electrons, which add to the
# dispersion; CCSD(T) has a correction for them.

# %%
fine = np.linspace(5, 12, 600)
n_angles = len(ccsd.theta)
fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), sharey=True)
for ax, index in zip(axes, [0, n_angles // 2 - 1, n_angles - 1], strict=True):
    for method, surface in surfaces.items():
        shown = (surface.distance >= 5) & (surface.distance <= 12)
        color = COLORS[method]
        ax.plot(fine, CubicSpline(surface.distance, surface.energy[:, index])(fine), color=color, label=method)
        ax.plot(
            surface.distance[shown], surface.energy[shown, index], "o", color=color, markersize=4, markeredgecolor="white"
        )
    ax.axhline(0, color=MUTED, linewidth=1)
    ax.set(xlim=(5, 12), ylim=(-13, 15), xlabel="R [bohr]", title=f"θ = {ccsd.theta[index]:.1f}°")
axes[0].set_ylabel("V [cm⁻¹]")
axes[-1].legend(frameon=False, labelcolor=INK)
plt.show()

# %% [markdown]
# The Legendre coefficients: `V_0` is the isotropic part and `V_2` the leading anisotropy. Left: the wall
# with CCSD. `V_2` is positive there, so He is repelled more at the ends of H2 than at its side. Right: `V_0`
# (solid) and `V_2` (dashed) in the well. `V_2` is negative there, so He is bound more strongly at the ends.

# %%
fig, (wall, well) = plt.subplots(1, 2, figsize=(9.6, 4))
near = ccsd.distance <= 5
for order, marker in enumerate(["o-", "s-", "^-"]):
    size = coefficients[near, order]
    wall.plot(ccsd.distance[near], size, marker, color=COLORS["CCSD"], markersize=5, markeredgecolor="white")
    wall.annotate(
        f"$V_{DEGREES[order]}$", (ccsd.distance[near][-1], size[-1]), xytext=(6, 0), textcoords="offset points", color=INK
    )
wall.set(yscale="log", xlim=(2.9, 5.4), xlabel="R [bohr]", ylabel="$V_l$ [cm⁻¹]", title="Repulsive wall, CCSD")
for method, (by_degree, _) in expansions.items():
    spline = CubicSpline(surfaces[method].distance, by_degree)(fine)
    well.plot(fine, spline[:, 0], color=COLORS[method], label=method)
    well.plot(fine, spline[:, 1], color=COLORS[method], linestyle="dashed", linewidth=1.4)
well.axhline(0, color=MUTED, linewidth=1)
well.set(xlim=(5, 12), ylim=(-11, 11), xlabel="R [bohr]", title="Well: $V_0$ (solid), $V_2$ (dashed)")
well.legend(frameon=False, labelcolor=INK)
plt.show()
