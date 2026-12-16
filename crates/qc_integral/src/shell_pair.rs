//! Hermite expansions of products of two groups of contracted shells.

use crate::hermite::{
    HermiteE,
    hermite_index,
    n_hermite,
};
use crate::primitive_batches::PrimitiveBatches;
use crate::shell::{
    ShellKind,
    cartesian_components,
    n_cartesian,
};
use crate::shell_group::ShellGroup;
use crate::spherical::{
    cartesian_to_spherical,
    transform_axis,
};

/// The products `φ_a φ_b` of the functions of two [`ShellGroup`]s, expanded in Hermite Gaussians.
///
/// Every primitive pair has an exponent `p` and a centre `P`, and contributes
/// `Σ_{tuv} c_{tuv} Λ_{tuv}` to each product (see the `hermite` module). The coefficients include
/// the contraction coefficients of both shells, and the transformation to spherical functions where
/// a shell is spherical. Nothing here depends on a second pair, so the data is computed once per
/// geometry and used for all quartets containing the pair.
///
/// Many coefficients vanish (`E_t^{ij} = 0` for `t > i + j`, every second one if both groups have
/// the same centre, and those of primitives that a shell of the group doesn't contain), so only the
/// non-zero ones are stored.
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
    /// The same data arranged for the use as a ket.
    batches: PrimitiveBatches,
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
    /// Expands the products of the functions of `a` and `b`.
    ///
    /// If `a` and `b` are the same group, the products of primitives `α, β` and `β, α` have the
    /// same exponent and centre, so they are merged into one primitive pair.
    pub(crate) fn new(a: &ShellGroup, b: &ShellGroup) -> Self {
        let l = a.l() + b.l();
        let n_functions = a.n_functions() * b.n_functions();
        let n_hermite = n_hermite(l);
        let same_group = a == b;

        let mut primitives = Vec::new();
        let mut terms = Vec::new();
        let mut term_starts = vec![0];
        // Row-major, function pair × Hermite index.
        let mut expansions = vec![0.0; n_functions * n_hermite];
        for (i, &alpha) in a.exponents().iter().enumerate() {
            let n_partners = if same_group { i + 1 } else { b.exponents().len() };
            for (j, &beta) in b.exponents()[..n_partners].iter().enumerate() {
                expansions.fill(0.0);
                add_expansions(&mut expansions, a, i, b, j);
                if same_group && i != j {
                    add_expansions(&mut expansions, a, j, b, i);
                }

                primitives.push(PrimitivePair {
                    exponent: alpha + beta,
                    center: pair_center(alpha, a.center(), beta, b.center()),
                });
                for row in expansions.chunks_exact(n_hermite) {
                    let non_zero = row.iter().enumerate().filter(|(_, coefficient)| **coefficient != 0.0);
                    terms.extend(non_zero.map(|(index, &coefficient)| HermiteTerm { index, coefficient }));
                    term_starts.push(terms.len());
                }
            }
        }
        Self::from_expansions(l, n_functions, primitives, terms, term_starts)
    }

    /// Returns the same function pairs with only those primitive pairs for which `keep` returns
    /// true, given their index.
    pub(crate) fn restricted_to(&self, keep: impl Fn(usize) -> bool) -> Self {
        let mut primitives = Vec::new();
        let mut terms = Vec::new();
        let mut term_starts = vec![0];
        for index in (0..self.primitives.len()).filter(|&index| keep(index)) {
            primitives.push(self.primitives[index]);
            for expansion in self.expansions(index) {
                terms.extend_from_slice(expansion);
                term_starts.push(terms.len());
            }
        }
        Self::from_expansions(self.l, self.n_functions, primitives, terms, term_starts)
    }

    /// Creates the pair from the fields of the same names.
    fn from_expansions(
        l: usize,
        n_functions: usize,
        primitives: Vec<PrimitivePair>,
        terms: Vec<HermiteTerm>,
        term_starts: Vec<usize>,
    ) -> Self {
        let batches = PrimitiveBatches::new(l, n_functions, &primitives, |primitive, function| {
            let position = primitive * n_functions + function;
            &terms[term_starts[position]..term_starts[position + 1]]
        });
        Self {
            l,
            n_functions,
            primitives,
            terms,
            term_starts,
            batches,
        }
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

    /// Returns the primitive pairs and expansions in batches, for the use as a ket.
    pub(crate) fn batches(&self) -> &PrimitiveBatches {
        &self.batches
    }

    /// Returns the number of non-zero expansion terms of all primitive and function pairs.
    pub(crate) fn n_terms(&self) -> usize {
        self.terms.len()
    }
}

/// Adds the Hermite expansions of the product of primitive `i` of `a` and primitive `j` of `b`
/// to `expansions`, for all function pairs (one row each, `b` running fastest).
fn add_expansions(expansions: &mut [f64], a: &ShellGroup, i: usize, b: &ShellGroup, j: usize) {
    let n_hermite = n_hermite(a.l() + b.l());
    let mut e: [HermiteE; 3] = Default::default();
    fill_hermite_e(
        &mut e,
        [a.l(), b.l()],
        [a.exponents()[i], b.exponents()[j]],
        [a.center(), b.center()],
    );

    // The expansions for unit contraction coefficients, the same for all shells of the groups.
    let components = component_pairs(a.l(), b.l());
    let mut primitive = vec![0.0; components.len() * n_hermite];
    for (row, &[comp_a, comp_b]) in primitive.chunks_exact_mut(n_hermite).zip(&components) {
        for (tuv, value) in hermite_terms(&e, comp_a, comp_b) {
            row[hermite_index(tuv)] = value;
        }
    }
    let mut dims = [n_cartesian(a.l()), n_cartesian(b.l()), n_hermite, 1];
    for (axis, group) in [a, b].into_iter().enumerate() {
        if group.kind() == ShellKind::Spherical && group.l() >= 2 {
            primitive = transform_axis(&primitive, dims, axis, &cartesian_to_spherical(group.l()));
            dims[axis] = group.n_shell_functions();
        }
    }

    let mut rows = expansions.chunks_exact_mut(n_hermite);
    for contraction_a in a.contractions() {
        for rows_a in primitive.chunks_exact(b.n_shell_functions() * n_hermite) {
            for contraction_b in b.contractions() {
                let coefficient = contraction_a[i] * contraction_b[j];
                // `rows` comes second, so that the end of `rows_a` doesn't consume one of its rows.
                for (source, row) in rows_a.chunks_exact(n_hermite).zip(rows.by_ref()) {
                    for (value, x) in row.iter_mut().zip(source) {
                        *value += coefficient * x;
                    }
                }
            }
        }
    }
}

/// Returns the pairs of Cartesian components of angular momenta `l_a` and `l_b`, the second one
/// running fastest.
pub(crate) fn component_pairs(l_a: usize, l_b: usize) -> Vec<[[usize; 3]; 2]> {
    cartesian_components(l_a)
        .flat_map(|comp_a| cartesian_components(l_b).map(move |comp_b| [comp_a, comp_b]))
        .collect()
}

/// Returns the centre `(α A + β B) / (α + β)` of the product of two primitives.
pub(crate) fn pair_center(alpha: f64, center_a: [f64; 3], beta: f64, center_b: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|k| (alpha * center_a[k] + beta * center_b[k]) / (alpha + beta))
}

/// Fills the Hermite coefficients in all directions for two primitives with the given angular
/// momenta, exponents and centres.
pub(crate) fn fill_hermite_e(
    e: &mut [HermiteE; 3],
    [l_a, l_b]: [usize; 2],
    [alpha, beta]: [f64; 2],
    [center_a, center_b]: [[f64; 3]; 2],
) {
    for (k, e) in e.iter_mut().enumerate() {
        e.compute(l_a, l_b, alpha, beta, center_a[k] - center_b[k]);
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
