# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
# ---

# %% [markdown]
# # He2 curve in the basis-set limit
#
# CCSD in aug-cc-pVTZ and aug-cc-pVQZ, from `he2_scan_avtz.json5` and `he2_scan_avqz.json5` in
# `example_inputs/`, and their extrapolation to a complete basis set by `qc_cli extrapolate`. `README.md` says
# how to compute the data.
#
# The interaction energy `V` is the energy of He2 minus those of the atoms, each with the basis functions of
# both (counterpoise correction). Hartree-Fock gives only repulsion. The attraction is dispersion, which is part
# of the correlation energy and needs large basis sets. CCSD lacks the triple excitations, so the well is too
# shallow even in the limit.
#
# Left: `V`. Right: what is missing in each basis set, `V` minus its limit, for the two parts of the energy. The
# limit is an estimate itself, from the assumed convergence of each part.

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

SCANS = {"aug-cc-pVTZ": "he2_scan_avtz", "aug-cc-pVQZ": "he2_scan_avqz", "limit": "he2_scan_limit"}
"""The directories of the scans by the names of their basis sets."""


def read_parts(name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns the distances of the scan `name` in bohr and the Hartree-Fock and correlation parts of its
    interaction energies in cm⁻¹."""
    surface = read_surface(name)
    total, correlation = surface.interaction_energy, surface.interaction_correlation_energy
    assert total is not None and correlation is not None, "compute the scan with the inputs in `example_inputs/`"
    assert np.isfinite(total).all(), f"{name} has points without an energy"
    return surface.axes["R"], (total - correlation) * HARTREE_IN_INVERSE_CM, correlation * HARTREE_IN_INVERSE_CM


set_plot_style()
curves = {basis: read_parts(name) for basis, name in SCANS.items()}
distance, limit_hartree_fock, limit_correlation = curves["limit"]
fine = np.linspace(distance[0], distance[-1], 400)

fig, (left, right) = plt.subplots(1, 2, figsize=(9.6, 4))
for (basis, (r, hartree_fock, correlation)), color in zip(curves.items(), SERIES, strict=True):
    assert np.array_equal(r, distance), "the scans have different distances"
    curve = CubicSpline(r, hartree_fock + correlation)
    stationary = curve.derivative().roots(extrapolate=False)
    r_min = float(stationary[np.argmin(curve(stationary))])
    print(
        f"{basis}: minimum at R = {r_min:.3f} bohr = {r_min * BOHR_IN_ANGSTROM:.3f} Å, "
        f"{-float(curve(r_min)):.2f} cm⁻¹ deep"
    )
    left.plot(fine, curve(fine), color=color, label=basis)
    left.plot(r, hartree_fock + correlation, "o", color=color, markersize=5, markeredgecolor="white")
    if basis != "limit":
        right.plot(
            r,
            correlation - limit_correlation,
            "o-",
            color=color,
            markersize=5,
            markeredgecolor="white",
            label=f"correlation, {basis}",
        )
        right.plot(
            r,
            hartree_fock - limit_hartree_fock,
            "o--",
            color=color,
            markersize=5,
            markerfacecolor="white",
            label=f"Hartree–Fock, {basis}",
        )

left.axhline(0, color=MUTED, linewidth=1)
left.set(ylim=(-7, 5), xlabel="R [bohr]", ylabel="V [cm$^{-1}$]", title="He$_2$, CCSD")
left.legend(frameon=False, labelcolor=INK)
right.axhline(0, color=MUTED, linewidth=1)
right.set(xlim=(4.4, 8.6), xlabel="R [bohr]", ylabel="V − V$_{limit}$ [cm$^{-1}$]", title="Error of each basis set")
right.legend(frameon=False, labelcolor=INK)
plt.show()
