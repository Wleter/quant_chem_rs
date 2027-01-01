//! An estimate of the memory of a calculation, for running several at the same time.

use qc_symmetry::SymmetryAdaptedBasis;

use crate::integrals::Integrals;
use crate::{
    Method,
    ResolvedInput,
};

/// Bytes that every calculation takes besides its arrays.
const BASE: f64 = 64.0 * 1024.0 * 1024.0;

/// The number of matrices over the basis functions for which there is always room. They are not
/// counted in the memory budget.
const N_MATRICES: f64 = 100.0;

/// How many Cholesky vectors there are at most for each basis function. At the default threshold
/// there are 7 to 8.
const VECTORS_PER_FUNCTION: f64 = 12.0;

impl ResolvedInput {
    /// Returns about how many bytes the calculation needs, more rather than less.
    ///
    /// The calculations of fragments run one after the other, so the largest one counts. Nothing is
    /// computed but the symmetry-adapted functions.
    pub(crate) fn estimated_memory(&self) -> f64 {
        let n = self.ao_basis().n_functions() as f64;
        let whole = BASE + size_of::<f64>() as f64 * (N_MATRICES * n * n + self.estimated_size());
        let fragments = self
            .fragments()
            .iter()
            .map(|fragment| fragment.calculation.estimated_memory());
        fragments.fold(whole, f64::max)
    }

    /// Returns about how many numbers the large arrays of the molecule have together, those which
    /// are reserved from the memory budget.
    fn estimated_size(&self) -> f64 {
        let n_functions = self.ao_basis().n_functions();
        let n = n_functions as f64;
        let n_pairs = n * (n + 1.0) / 2.0;
        let integrals = match self.integrals() {
            Integrals::Exact { .. } => n_pairs * (n_pairs + 1.0) / 2.0,
            Integrals::Cholesky { .. } => n_pairs * n_pairs.min(VECTORS_PER_FUNCTION * n),
            Integrals::DensityFitting { auxiliary } => n_pairs * auxiliary.n_functions() as f64,
        };
        let is_closed_shell = matches!(self.method(), Method::Rhf { .. });
        let correlation = self.correlation().map_or(0.0, |correlation| {
            correlation.estimated_size(self.molecule(), n_functions, is_closed_shell)
        });

        // Of the elements of an array, those are stored whose indices have irreps with the product
        // 1. Their fraction is at most that of pairs of functions with the same irrep.
        let adapted = SymmetryAdaptedBasis::new(self.symmetry(), self.ao_basis());
        let fractions = adapted.blocks().iter().map(|block| block.functions().len() as f64 / n);
        let stored: f64 = fractions.map(|fraction| fraction * fraction).sum();
        stored * (integrals + correlation)
    }
}

#[cfg(test)]
mod tests {
    use crate::input::tests::{
        crates_dir,
        parse,
        resolve_single_point,
        water_input,
    };
    use crate::run::tests::{
        program,
        run_info,
    };
    use crate::{
        ResolvedInput,
        Status,
    };

    fn resolve(json5_text: &str) -> ResolvedInput {
        resolve_single_point(parse(json5_text).unwrap(), &crates_dir()).unwrap()
    }

    /// Checks that the reserved memory of a calculation is below the estimate, but not far below.
    fn check(name: &str, json5_text: &str) {
        let calculation = resolve(json5_text);
        let output = calculation.run(program(), run_info());
        assert_eq!(output.status, Status::Converged, "{name}: {:?}", output.error);
        let peak = output.peak_memory_bytes.unwrap() as f64;
        let estimate = 8.0 * calculation.estimated_size();
        assert!(peak <= estimate, "{name}: {peak} of {estimate} bytes");
        assert!(estimate < 5.0 * peak, "{name}: {peak} of {estimate} bytes");
    }

    #[test]
    fn test_estimate_is_above_peak() {
        let serial = "parallel: { threads: 1 }, symmetry: 'none'";
        for storage in ["exact", "cholesky", "density_fitting"] {
            for method in ["mp2", "ccsd", "ccsd(t)"] {
                let extra =
                    format!("{serial}, integrals: {{ storage: '{storage}' }}, correlation: {{ method: '{method}' }}");
                check(&format!("H2O, {storage}, {method}"), &water_input(&extra));
            }
            let extra = format!("{serial}, integrals: {{ storage: '{storage}' }}");
            check(&format!("H2O, {storage}"), &water_input(&extra));
        }
    }

    #[test]
    fn test_estimate_for_open_shells() {
        let hydroxyl = |method: &str, correlation: &str| {
            format!(
                "{{ molecule: {{ charge: 0, multiplicity: 2, unit: 'bohr', atoms: [
                        {{ element: 'O', position: [0, 0, 0] }}, {{ element: 'H', position: [0, 0, 1.83] }} ] }},
                    basis: {{ file: 'qc_basis/test_data/cc-pvdz_h_o.json' }}, symmetry: 'none', method: '{method}',
                    parallel: {{ threads: 1 }}, integrals: {{ storage: 'cholesky' }}, correlation: {{ {correlation} }} }}"
            )
        };
        for (method, correlation) in [
            ("uhf", "method: 'mp2'"),
            ("uhf", "method: 'ccsd(t)'"),
            ("rohf", "method: 'ccsd(t)'"),
            ("rohf", "method: 'ccsd(t)', variant: 'rohf_rccsd'"),
        ] {
            check(&format!("OH, {method}, {correlation}"), &hydroxyl(method, correlation));
        }
    }

    #[test]
    fn test_symmetry_and_frozen_core_reduce_estimate() {
        let estimate = |extra: &str| resolve(&water_input(extra)).estimated_memory();
        let all = estimate("symmetry: 'none', correlation: { method: 'ccsd' }");
        assert!(estimate("correlation: { method: 'ccsd' }") < all);
        assert!(estimate("symmetry: 'none', correlation: { method: 'ccsd', frozen_core: 'standard' }") < all);
        assert!(estimate("symmetry: 'none'") < all);
    }
}
