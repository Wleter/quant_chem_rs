# Documentation style (Rust standard library conventions)

Goal: docs that read like `std`'s — terse first line, precise details, runnable examples.
Comment lines wrap at 100 columns (`comment_width` in rustfmt.toml).

## Structure of an item doc

The example is illustrative. Its item names are not the workspace's API.

```rust
/// Returns the converged restricted Hartree–Fock solution for `molecule` in `basis`.
///
/// Uses Roothaan–Hall iterations with Pulay DIIS extrapolation
/// (<https://doi.org/10.1016/0009-2614(80)80396-4>), starting from the core-Hamiltonian guess
/// unless `options.guess` is set. Energies are in hartree and include nuclear repulsion. The
/// density matrix uses the closed-shell convention `P = 2 C_occ C_occᵀ`.
///
/// # Errors
///
/// Returns [`ScfError::NotConverged`] if the energy change and the commutator norm
/// `‖FPS − SPF‖` do not both fall below their thresholds within `options.max_iter` iterations.
///
/// # Panics
///
/// Panics if the molecule has an odd number of electrons.
///
/// # Examples
///
/// ```
/// # use qc_scf::*;
/// let h2 = Molecule::from_bohr(&[("H", [0.0, 0.0, 0.0]), ("H", [0.0, 0.0, 1.4])]);
/// let scf = rhf(&h2, &BasisSet::load("sto-3g", &h2)?, &ScfOptions::default())?;
/// assert!((scf.energy - (-1.1167)).abs() < 1e-4);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn rhf(molecule: &Molecule, basis: &BasisSet, options: &ScfOptions) -> Result<Scf, ScfError> { ... }
```

1. **Summary line**: one sentence, third person, present tense, ends with a period.
   Functions: "Returns …", "Creates …", "Computes …". Types: "A …" / "The …" noun phrase.
   It appears alone in module listings, so it must stand on its own.
2. **Details** (optional): behaviour, method, invariants, complexity if relevant.
3. **Sections**, in this order, only when they apply:
   - `# Errors` — for `Result`-returning functions: when each error occurs.
   - `# Panics` — every reachable panic from valid-looking input.
   - `# Safety` — mandatory for `unsafe fn`: what the caller must uphold.
   - `# Examples` — for public API where usage isn't trivial.

## Conventions

- Refer to items with intra-doc links: [`BasisSet`], [`Self::new`], [`crate::scf::ScfOptions`].
- Code, parameters, and values in backticks: `r`, `None`, `1e-6`.
- Physics/numerics: always state units and conventions (atomic units? bohr or Å input?
  electronic or total energy? density-matrix, ERI-notation and basis-ordering conventions from
  `quantum-chemistry.md`?). Write formulas in plain text or
  backticked ASCII (`(ij|kl)`, `F_m(T)`); cite methods with a DOI link or a book section.
- Doctests must compile. Hide setup with `# ` lines; use `no_run` for expensive computations
  and `ignore` only as a last resort (explain why).
- Module/crate docs use `//!` at the top of `lib.rs`/`mod.rs`: one summary line, then what
  the module provides and how its main pieces fit together.
- Don't restate the signature ("Takes an f64 and returns an f64"). Document what the type
  system can't say.
- Trait docs describe the contract implementors must satisfy; impl blocks for std traits
  usually need no docs.
- Private items: doc comments only where the reason or invariant is non-obvious; plain `//`
  comments explain *why*, not *what*.

## No hidden context

Docs and comments describe the code as it is, to a reader who has never seen its history or the
conversation that produced it.

- Don't write relative to a previous version, a bug that was fixed, or an alternative that was
  considered ("now uses…", "instead of…", "no longer…", "used to stop…"). That belongs in the
  change summary or commit message.
- When code branches between methods, document every branch: which method is used in which
  case, and why it fits that case. Don't explain only the branch that changed.
  - Bad: "For `n <= x` the forward recurrence is stable; the backward recurrence would pick up
    `y_n` there." (Only one case; the reader is left to guess why the other branch exists.)
  - Good: "For `n <= x` the forward recurrence is used, otherwise the backward one. For
    `n <= x` … so forward is stable. For `n > x` … so backward suppresses `y_n`."
- Mentioning a rejected alternative is fine only as the objective reason for the current
  choice ("signs are compared directly because the product can underflow"), never as a story of
  what the code did before.
- Same for test comments: state what the case checks, not which past bug it caught.
