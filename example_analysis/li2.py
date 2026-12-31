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
# `example_inputs/`, and at the end four methods in aug-cc-pCVTZ, from the inputs with `_mp2` and `_ccsd_t`.
# `README.md` says how to compute the data.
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
    HARTREE_IN_INVERSE_CM,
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

# %% [markdown]
# The singlet and the triplet with Hartree-Fock, MP2, CCSD and CCSD(T) in aug-cc-pCVTZ, all electrons correlated.
# The interaction energy `V` is the energy of Li2 minus those of the atoms, each with the basis functions of both
# (counterpoise correction). The dotted lines are the depths of the wells from experiment, for the singlet Le Roy et al.,
# <https://doi.org/10.1063/1.3264688>, and for the triplet Dattani and Le Roy, <https://arxiv.org/abs/1101.1361>.
#
# The triplet starts from restricted open-shell Hartree-Fock. It has no well without correlation, and MP2 gives only
# a small part of it. The singlet starts from unrestricted Hartree-Fock, so that all its curves go to zero, the energy
# of two atoms, at large `R`. Beyond about 4.75 bohr this solution is a mixture of singlet and triplet. CCSD(T)
# corrects that almost completely, while MP2 doesn't and has a well that is much too shallow.

# %%
EXPERIMENTAL_DEPTHS = {"singlet": 8516.7, "triplet": 333.8}
"""The depths of the wells in cm⁻¹."""
COLORS = dict(zip(["Hartree-Fock", "MP2", "CCSD", "CCSD(T)"], [*SERIES, "#b5307a"], strict=True))


def read_methods(name: str) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Returns the distances in bohr and the interaction energies in cm⁻¹ with each method, from the scans whose
    names are `name` with `_mp2` and `_ccsd_t`."""
    mp2, ccsd_t = read_surface(f"{name}_mp2"), read_surface(f"{name}_ccsd_t")
    assert np.array_equal(mp2.axes["R"], ccsd_t.axes["R"]), "the scans have different distances"
    total, correlation, triples = (
        ccsd_t.interaction_energy,
        ccsd_t.interaction_correlation_energy,
        ccsd_t.interaction_triples_energy,
    )
    assert mp2.interaction_energy is not None and total is not None and correlation is not None and triples is not None
    energies = {
        "Hartree-Fock": total - correlation,
        "MP2": mp2.interaction_energy,
        "CCSD": total - triples,
        "CCSD(T)": total,
    }
    assert all(np.isfinite(energy).all() for energy in energies.values()), f"{name} has points without an energy"
    return ccsd_t.axes["R"], {method: energy * HARTREE_IN_INVERSE_CM for method, energy in energies.items()}


fig, axes = plt.subplots(1, 2, figsize=(9.6, 4))
for ax, state, term, scan, limits in (
    (axes[0], "singlet", "X $^1\\Sigma_g^+$", "li2_scan_uhf", (-9500, 5500)),
    (axes[1], "triplet", "a $^3\\Sigma_u^+$", "li2_triplet_scan", (-420, 600)),
):
    distance, methods = read_methods(scan)
    fine = np.linspace(distance[0], distance[-1], 600)
    for method, energy in methods.items():
        curve = CubicSpline(distance, energy)
        # CCSD and CCSD(T) nearly coincide.
        style = "--" if method == "CCSD(T)" else "-"
        ax.plot(fine, curve(fine), style, color=COLORS[method], label=method)
        ax.plot(distance, energy, "o", color=COLORS[method], markersize=4, markeredgecolor="white")
        stationary = curve.derivative().roots(extrapolate=False)
        r_min = float(stationary[np.argmin(curve(stationary))]) if len(stationary) > 0 else np.inf
        depth = -float(curve(r_min)) if np.isfinite(r_min) else 0.0
        if depth > 1:
            print(f"{state}, {method}: R = {r_min:.3f} bohr = {r_min * BOHR_IN_ANGSTROM:.3f} Å, {depth:.1f} cm⁻¹ deep")
        else:
            print(f"{state}, {method}: no well")
    depth = EXPERIMENTAL_DEPTHS[state]
    print(f"{state}, experiment: {depth} cm⁻¹ deep")
    ax.axhline(0, color=MUTED, linewidth=1)
    ax.axhline(-depth, color=MUTED, linewidth=1, linestyle=":")
    ax.set(xlim=(distance[0], distance[-1]), ylim=limits, xlabel="R [bohr]", title=f"Li$_2$ {state}, {term}")
axes[0].set_ylabel("V [cm⁻¹]")
axes[1].legend(frameon=False, labelcolor=INK)
plt.show()
