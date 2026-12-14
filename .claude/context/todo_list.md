# Todo list

Possible logic/numerical errors, unsoundness and style issues found while working on the code.
Missing documentation is not tracked here (for now).

Entry format: `- [ ] **crate** `file:line` — issue. Failing case / why it matters. (found: <commit>)`
Remove an entry once it is fixed (mention the fix in the change summary).

## Logic / numerical / soundness

- [ ] **unit_systems** (`coupled_chan_rs`, rev `448834e`) `crates/unit_systems/src/lib.rs:297` — the
  bohr is derived as `4πε₀ħ²/(mₑe²)` from constants rounded to 11 digits and comes out as
  `0.52917721054435` Å, 6.5e-13 relative above the CODATA 2022 recommended `0.529177210544` Å.
  Within CODATA's 1.6e-10 uncertainty, but a systematic offset vs. codes using the recommended
  value (Å geometries differ at ~1e-12, energies likewise). Possible fix: take `a0` (and `Eₕ`)
  directly from CODATA recommended values. `qc_molecule` tests use tolerance 1e-12 for this.
  (found: 7c45e56)

## Style / structure

