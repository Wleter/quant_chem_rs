"""Reading the tables of `qc_cli collect`, units and the plot style, shared by the examples."""

import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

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
    """The energies of a scan, from the `surface.json` of `qc_cli collect`."""

    axes: dict[str, np.ndarray]
    """The values of each variable (bohr, degrees), in the order of the dimensions of `energy`."""
    weights: dict[str, np.ndarray]
    """The quadrature weights of the variables that have them."""
    energy: np.ndarray
    """Total energies in hartree, NaN at points without one."""


def read_surface(name: str) -> Surface:
    """Reads the collected energies of the scan in the directory `name` of `OUTPUTS`."""
    path = OUTPUTS / name / "surface.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: compute it as described in example_analysis/README.md")
    data = json.loads(path.read_text())
    for point in data["missing"]:
        print(f"{name}: no energy at {point['variables']} ({point['status']})")
    return Surface(
        axes={axis["name"]: np.array(axis["values"]) for axis in data["axes"]},
        weights={axis["name"]: np.array(axis["weights"], dtype=float) for axis in data["axes"] if "weights" in axis},
        energy=np.array(data["energy"], dtype=float),
    )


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
