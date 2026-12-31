# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
# ---

# %% [markdown]
# # H + H2 surface with Hartree-Fock, MP2, CCSD and CCSD(T)
#
# All in aug-cc-pVTZ with H2 fixed at `r` = 1.4 bohr, from `h_h2.json5` (restricted open-shell Hartree-Fock),
# `h_h2_mp2.json5`, `h_h2_ccsd.json5` and `h_h2_ccsd_t.json5` in `example_inputs/`. `README.md` says how to compute
# the data. The Hartree-Fock scan starts at 2 bohr, the others at 3 bohr with more points in the well.
#
# The interaction energy is relative to the largest distance of the scan, at the same angle. It is not
# corrected for the basis set superposition error. As for He + H2 (`he_h2.py`), the angles are Gauss-Legendre
# nodes for the expansion in even Legendre polynomials.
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
from scipy.interpolate import CubicSpline

SCANS = {"Hartree-Fock": "h_h2", "MP2": "h_h2_mp2", "CCSD": "h_h2_ccsd", "CCSD(T)": "h_h2_ccsd_t"}
COLORS = dict(zip(SCANS, [*SERIES, "#b5307a"], strict=True))
DEGREES = [0, 2, 4, 6]

set_plot_style()

surfaces = {method: read_interaction(scan) for method, scan in SCANS.items()}
coefficients = {
    method: legendre_coefficients(surface.energy, surface.theta, surface.theta_weights, DEGREES)[0]
    for method, surface in surfaces.items()
}
for method, surface in surfaces.items():
    surface.print_lowest_point(method)
t1_diagnostic = surfaces["CCSD"].t1_diagnostic
if t1_diagnostic is not None:
    print(f"T₁ diagnostic of CCSD: {t1_diagnostic.min():.4f} to {t1_diagnostic.max():.4f}")

# %% [markdown]
# The repulsive wall with Hartree-Fock. Left: the isotropic part `V_0` and the leading anisotropy `V_2`. Right:
# the energy at three of the computed angles relative to `V_0`. Beyond 3 bohr H is repelled more at the ends of
# H2 than at its side, by an amount that is small beside `V_0`. Closer in, where H is about as far from the
# nearer atom of H2 as the two atoms are from each other, the order of the angles changes.

# %%
hartree_fock = surfaces["Hartree-Fock"]
fig, (expansion, cuts) = plt.subplots(1, 2, figsize=(9.6, 4))
wall = hartree_fock.distance <= 7
distance = hartree_fock.distance[wall]
isotropic = coefficients["Hartree-Fock"][wall, 0]
for color, order in zip(SERIES[:2], range(2), strict=True):
    size = coefficients["Hartree-Fock"][wall, order]
    label = f"$V_{DEGREES[order]}$"
    expansion.plot(distance, size, "o-", color=color, markersize=5, markeredgecolor="white", label=label)
expansion.set(yscale="log", xlabel="R [bohr]", ylabel="$V_l$ [cm⁻¹]", title="H + H$_2$, ROHF/aug-cc-pVTZ")
expansion.legend(frameon=False, labelcolor=INK)
for color, index in zip(SERIES, [0, 1, 3], strict=True):
    ratio = hartree_fock.energy[wall, index] / isotropic
    label = f"θ = {hartree_fock.theta[index]:.1f}°"
    cuts.plot(distance, ratio, "o-", color=color, markersize=5, markeredgecolor="white", label=label)
cuts.axhline(1, color=MUTED, linewidth=1)
cuts.set(xlabel="R [bohr]", ylabel="V / $V_0$", title="Anisotropy")
cuts.legend(frameon=False, labelcolor=INK)
plt.show()

# %% [markdown]
# The van der Waals well, which Hartree-Fock lacks almost completely: `V_0` left and `V_2` right.
# CCSD(T) corrects CCSD for the excitations of three electrons, which add to the dispersion.

# %%
fine = np.linspace(5, 12, 600)
fig, axes = plt.subplots(1, 2, figsize=(9.6, 4))
for order, (ax, limits) in enumerate(zip(axes, [(-16, 20), (-4, 8)], strict=True)):
    for method, surface in surfaces.items():
        shown = (surface.distance >= 5) & (surface.distance <= 12)
        size, color = coefficients[method][:, order], COLORS[method]
        ax.plot(fine, CubicSpline(surface.distance, size)(fine), color=color, label=method)
        ax.plot(surface.distance[shown], size[shown], "o", color=color, markersize=5, markeredgecolor="white")
    ax.axhline(0, color=MUTED, linewidth=1)
    ax.set(xlim=(5, 12), ylim=limits, xlabel="R [bohr]", title=f"$V_{DEGREES[order]}$ in the well")
axes[0].set_ylabel("$V_l$ [cm⁻¹]")
axes[1].legend(frameon=False, labelcolor=INK)
plt.show()
