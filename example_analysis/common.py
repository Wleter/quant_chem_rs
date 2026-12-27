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
    """The energies and dipole moments of a scan, from the `surface.json` of `qc_cli collect`."""

    axes: dict[str, np.ndarray]
    """The values of each variable (bohr, degrees), in the order of the dimensions of `energy`."""
    weights: dict[str, np.ndarray]
    """The quadrature weights of the variables that have them."""
    energy: np.ndarray
    """Total energies in hartree, NaN at points without one."""
    correlation_energy: np.ndarray | None
    """The correlation energies that `energy` includes, or None if the scan was computed without them."""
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
    correlation_energy, dipole = data.get("correlation_energy"), data.get("dipole")
    return Surface(
        axes={axis["name"]: np.array(axis["values"]) for axis in data["axes"]},
        weights={axis["name"]: np.array(axis["weights"], dtype=float) for axis in data["axes"] if "weights" in axis},
        energy=np.array(data["energy"], dtype=float),
        correlation_energy=None if correlation_energy is None else np.array(correlation_energy, dtype=float),
        dipole=None
        if dipole is None
        else np.stack([np.array(dipole[component], dtype=float) for component in "xyz"], axis=-1),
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
