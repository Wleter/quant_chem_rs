"""Reading the tables of `qc_cli collect`, units and the plot style, shared by the examples."""

import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import eval_legendre

OUTPUTS = Path(__file__).parent / "outputs"
"""The results of the example inputs, computed as described in `README.md`."""

# CODATA 2022.
HARTREE_IN_EV = 27.211386245981
HARTREE_IN_INVERSE_CM = 219474.63136314
BOHR_IN_ANGSTROM = 0.529177210544

INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
SERIES = ["#257de0", "#f47230", "#00b894"]


@dataclass
class Surface:
    """The energies and dipole moments of a scan, from the `surface.json` of `qc_cli collect` or
    `qc_cli extrapolate`."""

    axes: dict[str, np.ndarray]
    """The values of each variable (bohr, degrees), in the order of the dimensions of `energy`."""
    weights: dict[str, np.ndarray]
    """The quadrature weights of the variables that have them."""
    energy: np.ndarray
    """Total energies in hartree, NaN at points without one."""
    correlation_energy: np.ndarray | None
    """The correlation energies that `energy` includes, or None if the scan was computed without them."""
    interaction_energy: np.ndarray | None
    """The interaction energies of the fragments in hartree, or None if the scan was computed without them."""
    interaction_correlation_energy: np.ndarray | None
    """The part of the correlation energies in `interaction_energy`, or None without them."""
    interaction_triples_energy: np.ndarray | None
    """The part of the correction (T) in `interaction_correlation_energy`, or None for other methods than CCSD(T)."""
    t1_diagnostic: np.ndarray | None
    """The T₁ diagnostics of CCSD, or None for other methods."""
    dipole: np.ndarray | None
    """Dipole moments about the origin in e bohr, with the components x, y, z as the last dimension, or None if
    the scan was computed without them."""


def read_surface(name: str) -> Surface:
    """Reads the collected results of the scan in the directory `name` of `OUTPUTS`."""
    path = OUTPUTS / name / "surface.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: compute it as described in example_analysis/README.md")
    data = json.loads(path.read_text())
    for point in data["missing"]:
        print(f"{name}: no energy at {point['variables']} ({point['status']})")
    correlation_energy, t1_diagnostic = data.get("correlation_energy"), data.get("t1_diagnostic")
    dipole = data.get("dipole")
    interaction_energy = data.get("interaction_energy")
    interaction_correlation = data.get("interaction_correlation_energy")
    interaction_triples = data.get("interaction_triples_energy")
    return Surface(
        axes={axis["name"]: np.array(axis["values"]) for axis in data["axes"]},
        weights={axis["name"]: np.array(axis["weights"], dtype=float) for axis in data["axes"] if "weights" in axis},
        energy=np.array(data["energy"], dtype=float),
        correlation_energy=None if correlation_energy is None else np.array(correlation_energy, dtype=float),
        interaction_energy=None if interaction_energy is None else np.array(interaction_energy, dtype=float),
        interaction_correlation_energy=None
        if interaction_correlation is None
        else np.array(interaction_correlation, dtype=float),
        interaction_triples_energy=None if interaction_triples is None else np.array(interaction_triples, dtype=float),
        t1_diagnostic=None if t1_diagnostic is None else np.array(t1_diagnostic, dtype=float),
        dipole=None
        if dipole is None
        else np.stack([np.array(dipole[component], dtype=float) for component in "xyz"], axis=-1),
    )


@dataclass
class Interaction:
    """The interaction energies of an atom and a diatomic molecule of fixed length.

    They are relative to the largest distance, at the same angle. The arrays have one row per distance and one
    column per angle."""

    distance: np.ndarray
    """The distances `R` in bohr at which the energies of all angles are known."""
    theta: np.ndarray
    """The angles in degrees."""
    theta_weights: np.ndarray
    """The quadrature weights of the angles."""
    energy: np.ndarray
    """The interaction energies in cm⁻¹."""
    t1_diagnostic: np.ndarray | None
    """The T₁ diagnostics of CCSD, or None for other methods."""

    def print_lowest_point(self, name: str) -> None:
        """Prints the lowest computed energy with the `name` of the method."""
        row, column = np.unravel_index(np.argmin(self.energy), self.energy.shape)
        print(
            f"{name}: lowest point {self.energy[row, column]:.2f} cm⁻¹ at R = {self.distance[row]:g} bohr, "
            f"theta = {self.theta[column]:.1f}°"
        )


def read_interaction(name: str) -> Interaction:
    """Reads the scan `name` of an atom and a diatomic molecule in Jacobi coordinates, with a single value of `r`."""
    surface = read_surface(name)
    assert list(surface.axes) == ["r", "R", "theta"] and len(surface.axes["r"]) == 1, "not a scan of R and theta"
    energy = surface.energy[0]
    complete = np.isfinite(energy).all(axis=1)
    energy = energy[complete]
    return Interaction(
        distance=surface.axes["R"][complete],
        theta=surface.axes["theta"],
        theta_weights=surface.weights["theta"],
        energy=(energy - energy[-1]) * HARTREE_IN_INVERSE_CM,
        t1_diagnostic=None if surface.t1_diagnostic is None else surface.t1_diagnostic[0][complete],
    )


def legendre_coefficients(
    values: np.ndarray, theta: np.ndarray, weights: np.ndarray, degrees: list[int]
) -> tuple[np.ndarray, np.ndarray]:
    """Returns the coefficients of the expansion of `values` in the Legendre polynomials of the even `degrees`,
    and the polynomials at the angles `theta`, one row per degree.

    `values` has one column per angle. The angles (degrees) and `weights` are a quadrature over `cos(theta)`
    from 0 to 1, half of the range, which is enough because the values are equal at `theta` and `180 - theta`:
    `V_l = (2l + 1) * integral_0^1 V(theta) P_l(x) dx`, `x = cos(theta)`.
    """
    cosine = np.cos(np.radians(theta))
    polynomials = np.array([eval_legendre(degree, cosine) for degree in degrees])
    norms = 2 * np.array(degrees) + 1
    return norms * ((values * weights) @ polynomials.T), polynomials


def set_plot_style() -> None:
    """Sets the style of all plots that follow."""
    plt.rcParams.update(
        {
            "figure.dpi": 120,
            "figure.constrained_layout.use": True,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#c2c2c2",
            "axes.labelcolor": MUTED,
            "axes.titlecolor": INK,
            "axes.titlelocation": "left",
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "lines.linewidth": 2,
        }
    )
