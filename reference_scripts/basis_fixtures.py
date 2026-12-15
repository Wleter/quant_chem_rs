"""Basis Set Exchange JSON fixtures for the `qc_basis` tests.

Writes the BSE "complete" JSON of a few basis sets, restricted to a few elements, into
`crates/qc_basis/test_data/`. The data comes from the `basis_set_exchange` library's bundled
files, so no network is needed.

- `sto-3g_h_o.json`: STO-3G for H and O (O has a fused sp shell, `angular_momentum: [0, 1]`).
- `cc-pvdz_h_o.json`: cc-pVDZ for H and O (general contractions, `gto_spherical` d).
- `def2-svp_h_i.json`: def2-SVP for H and I (I carries an effective core potential).

Usage (from the repository root):
    uv run reference_scripts/basis_fixtures.py
"""

from pathlib import Path

import basis_set_exchange as bse

OUTPUT_DIR = Path("crates/qc_basis/test_data")

FIXTURES = {
    "sto-3g_h_o.json": ("sto-3g", [1, 8]),
    "cc-pvdz_h_o.json": ("cc-pvdz", [1, 8]),
    "def2-svp_h_i.json": ("def2-svp", [1, 53]),
}


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for file_name, (basis, elements) in FIXTURES.items():
        # `get_basis` is untyped: it returns a dict without `fmt` and a str with it.
        text = bse.get_basis(basis, elements=elements, fmt="json")
        if not isinstance(text, str):
            raise TypeError(f"expected JSON text from basis_set_exchange, got {type(text).__name__}")
        (OUTPUT_DIR / file_name).write_text(text if text.endswith("\n") else text + "\n")
        print(f"{file_name}: {basis} for Z = {elements} (basis_set_exchange {bse.__version__})")


if __name__ == "__main__":
    main()
