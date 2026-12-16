//! Hermite expansions of products of two contracted shells.

use crate::hermite::{
    HermiteE,
    hermite_index,
    n_hermite,
};
use crate::shell::{
    Shell,
    ShellKind,
    cartesian_components,
};
use crate::spherical::{
    cartesian_to_spherical,
    transform_axis,
};

/// The products `φ_a φ_b` of the functions of two shells, expanded in Hermite Gaussians.
///
/// Every primitive pair has an exponent `p` and a centre `P`, and contributes
/// `Σ_{tuv} c_{tuv} Λ_{tuv}` to each product (see the `hermite` module). The coefficients include
/// the contraction coefficients of both shells, and the transformation to spherical functions where
/// a shell is spherical. Nothing here depends on a second pair, so the data is computed once per
/// geometry and used for all quartets containing the pair.
///
/// Many coefficients vanish (`E_t^{ij} = 0` for `t > i + j`, and every second one if both shells
/// have the same centre), so only the non-zero ones are stored.
#[derive(Debug)]
pub(crate) struct ShellPair {
    l: usize,
    n_functions: usize,
    primitives: Vec<PrimitivePair>,
    /// Non-zero terms, ordered by primitive pair, then by function pair.
    terms: Vec<HermiteTerm>,
    /// The terms of function pair `f` in primitive pair `k` are
    /// `terms[term_starts[k n_functions + f]..term_starts[k n_functions + f + 1]]`.
    term_starts: Vec<usize>,
}

/// Exponent and centre of the product of two primitives.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PrimitivePair {
    /// `p = α + β`.
    pub(crate) exponent: f64,
    /// `P = (α A + β B) / p`.
    pub(crate) center: [f64; 3],
}

/// One term `coefficient · Λ_{tuv}` of a Hermite expansion.
#[derive(Clone, Copy, Debug)]
pub(crate) struct HermiteTerm {
    /// [`hermite_index`] of `(t, u, v)`.
    pub(crate) index: usize,
    pub(crate) coefficient: f64,
}

impl ShellPair {
    pub(crate) fn new(a: &Shell, b: &Shell) -> Self {
        let l = a.l() + b.l();
        let n_functions = a.n_functions() * b.n_functions();
        let n_hermite = n_hermite(l);
        let components = component_pairs(a, b);

        let mut pair = Self {
            l,
            n_functions,
            primitives: Vec::with_capacity(a.exponents().len() * b.exponents().len()),
            terms: Vec::new(),
            term_starts: vec![0],
        };
        let mut e: [HermiteE; 3] = Default::default();
        for (&alpha, &c_a) in a.exponents().iter().zip(a.coefficients()) {
            for (&beta, &c_b) in b.exponents().iter().zip(b.coefficients()) {
                pair.primitives.push(PrimitivePair {
                    exponent: alpha + beta,
                    center: pair_center(alpha, a.center(), beta, b.center()),
                });
                fill_hermite_e(&mut e, a, alpha, b, beta);

                // Row-major, Cartesian component pair × Hermite index.
                let mut expansion = vec![0.0; components.len() * n_hermite];
                for (row, &[comp_a, comp_b]) in expansion.chunks_exact_mut(n_hermite).zip(&components) {
                    for (tuv, value) in hermite_terms(&e, comp_a, comp_b) {
                        row[hermite_index(tuv)] = c_a * c_b * value;
                    }
                }
                let mut dims = [a.n_cartesian(), b.n_cartesian(), n_hermite, 1];
                for (axis, shell) in [a, b].into_iter().enumerate() {
                    if shell.kind() == ShellKind::Spherical && shell.l() >= 2 {
                        expansion = transform_axis(&expansion, dims, axis, &cartesian_to_spherical(shell.l()));
                        dims[axis] = shell.n_functions();
                    }
                }

                for row in expansion.chunks_exact(n_hermite) {
                    let non_zero = row.iter().enumerate().filter(|(_, coefficient)| **coefficient != 0.0);
                    pair.terms
                        .extend(non_zero.map(|(index, &coefficient)| HermiteTerm { index, coefficient }));
                    pair.term_starts.push(pair.terms.len());
                }
            }
        }
        pair
    }

    /// Returns the sum of the angular momenta, the highest order `t + u + v` of the expansions.
    pub(crate) fn l(&self) -> usize {
        self.l
    }

    /// Returns the number of function pairs, all `n_a n_b` of them.
    pub(crate) fn n_functions(&self) -> usize {
        self.n_functions
    }

    /// Returns the primitive pairs.
    pub(crate) fn primitives(&self) -> &[PrimitivePair] {
        &self.primitives
    }

    /// Returns the Hermite expansion of every function pair, `b` running fastest, for the
    /// primitive pair with index `primitive`.
    pub(crate) fn expansions(&self, primitive: usize) -> impl Iterator<Item = &[HermiteTerm]> {
        let starts = &self.term_starts[primitive * self.n_functions..][..self.n_functions + 1];
        starts.array_windows().map(|&[start, end]| &self.terms[start..end])
    }

    /// Returns the number of non-zero expansion terms of all primitive and function pairs.
    pub(crate) fn n_terms(&self) -> usize {
        self.terms.len()
    }
}

/// Returns the pairs of Cartesian components of `a` and `b`, `b` running fastest.
pub(crate) fn component_pairs(a: &Shell, b: &Shell) -> Vec<[[usize; 3]; 2]> {
    cartesian_components(a.l())
        .flat_map(|comp_a| cartesian_components(b.l()).map(move |comp_b| [comp_a, comp_b]))
        .collect()
}

/// Returns the centre `(α A + β B) / (α + β)` of the product of two primitives.
pub(crate) fn pair_center(alpha: f64, center_a: [f64; 3], beta: f64, center_b: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|k| (alpha * center_a[k] + beta * center_b[k]) / (alpha + beta))
}

/// Fills the Hermite coefficients of the primitive pair `(α on a, β on b)` in all directions.
pub(crate) fn fill_hermite_e(e: &mut [HermiteE; 3], a: &Shell, alpha: f64, b: &Shell, beta: f64) {
    let (center_a, center_b) = (a.center(), b.center());
    for (k, e) in e.iter_mut().enumerate() {
        e.compute(a.l(), b.l(), alpha, beta, center_a[k] - center_b[k]);
    }
}

/// Returns the terms `([t, u, v], E_t^x E_u^y E_v^z)` of the Hermite expansion of the product
/// of the Cartesian components `i` and `j`.
pub(crate) fn hermite_terms(e: &[HermiteE; 3], i: [usize; 3], j: [usize; 3]) -> impl Iterator<Item = ([usize; 3], f64)> {
    (0..=i[0] + j[0]).flat_map(move |t| {
        (0..=i[1] + j[1]).flat_map(move |u| {
            (0..=i[2] + j[2]).map(move |v| {
                let value = e[0].get(i[0], j[0], t) * e[1].get(i[1], j[1], u) * e[2].get(i[2], j[2], v);
                ([t, u, v], value)
            })
        })
    })
}
