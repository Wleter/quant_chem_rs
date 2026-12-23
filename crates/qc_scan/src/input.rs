//! The description of a [`Grid`] in input files.
//!
//! A grid is either a list of values of one variable (`linear`, `log`, `points`,
//! `gauss_legendre`, `gauss_legendre_cos`) or a combination of other grids:
//!
//! - `cartesian`: every combination of the points of its components.
//! - `line`: the components advance together, the first points of all, then the second ones, …
//! - `sum`: the points of the first component, then those of the second, …
//!
//! ```json5
//! {
//!   type: "cartesian",
//!   components: [
//!     { type: "gauss_legendre_cos", name: "theta", start: 0, end: 180, n: 8, unit: "deg" },
//!     // Dense near the minimum, sparse further out.
//!     { type: "sum", components: [
//!       { type: "linear", name: "R", start: 3, end: 8, n: 21, unit: "bohr" },
//!       { type: "log", name: "R", start: 8, end: 50, n: 15, unit: "bohr" },
//!     ] },
//!   ],
//! }
//! ```
//!
//! Deserialise it with `qc_utils::input::deserialize_validated` to get every schema violation
//! with its location (e.g. `components.1.n`), then call [`GridInput::to_grid`].

use std::num::NonZeroUsize;

use gauss_quad::GaussLegendre;
use qc_molecule::input::{
    length_unit_names,
    length_unit_to_bohr,
};
use qc_utils::input::sections_by_tag;
use schemars::JsonSchema;
use serde::{
    Deserialize,
    Serialize,
};
use thiserror::Error;

use crate::{
    Grid,
    GridValue,
    Quantity,
    Variable,
};

/// A grid of named variables, see the [module documentation](self).
///
/// Ranges run from `start` to `end`, which may be the smaller one. `unit` is a length unit, `deg`
/// or `rad`; without it, the variable is a plain number.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "type", rename_all = "snake_case")]
#[schemars(transform = sections_by_tag, extend("unevaluatedProperties" = false))]
pub enum GridInput {
    /// Every combination of the points of the components. The last component varies fastest.
    Cartesian {
        /// Grids of different variables.
        #[schemars(length(min = 1))]
        components: Vec<GridInput>,
    },
    /// The first points of all components together, then the second ones, and so on.
    Line {
        /// Grids of different variables with equal numbers of points.
        #[schemars(length(min = 1))]
        components: Vec<GridInput>,
    },
    /// The points of the first component, then those of the second, and so on. Points equal to an
    /// earlier one are left out.
    Sum {
        /// Grids of the same variables.
        #[schemars(length(min = 1))]
        components: Vec<GridInput>,
    },
    /// Equally spaced values, `start` and `end` included.
    Linear {
        /// The name of the variable.
        #[schemars(regex(pattern = NAME_PATTERN))]
        name: String,
        /// The first value.
        start: f64,
        /// The last value.
        end: f64,
        /// The number of values.
        #[schemars(range(min = 2))]
        n: usize,
        /// The unit of `start` and `end`.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[schemars(with = "String", extend("enum" = unit_names()))]
        unit: Option<String>,
    },
    /// Values with a constant ratio between neighbours, `start` and `end` included.
    Log {
        /// The name of the variable.
        #[schemars(regex(pattern = NAME_PATTERN))]
        name: String,
        /// The first value (not its logarithm).
        #[schemars(extend("exclusiveMinimum" = 0))]
        start: f64,
        /// The last value (not its logarithm).
        #[schemars(extend("exclusiveMinimum" = 0))]
        end: f64,
        /// The number of values.
        #[schemars(range(min = 2))]
        n: usize,
        /// The unit of `start` and `end`.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[schemars(with = "String", extend("enum" = unit_names()))]
        unit: Option<String>,
    },
    /// The given values, in the given order.
    Points {
        /// The name of the variable.
        #[schemars(regex(pattern = NAME_PATTERN))]
        name: String,
        /// The values.
        #[schemars(length(min = 1))]
        values: Vec<f64>,
        /// The unit of `values`.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[schemars(with = "String", extend("enum" = unit_names()))]
        unit: Option<String>,
    },
    /// The nodes of the Gauss–Legendre rule between `start` and `end`, which are not nodes
    /// themselves. The weights integrate over the variable, exactly for polynomials up to degree
    /// 2n − 1.
    GaussLegendre {
        /// The name of the variable.
        #[schemars(regex(pattern = NAME_PATTERN))]
        name: String,
        /// The end of the interval that the first node is next to.
        start: f64,
        /// The end of the interval that the last node is next to.
        end: f64,
        /// The number of nodes.
        #[schemars(range(min = 1))]
        n: usize,
        /// The unit of `start` and `end`.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[schemars(with = "String", extend("enum" = unit_names()))]
        unit: Option<String>,
    },
    /// Angles whose cosines are the nodes of the Gauss–Legendre rule between the cosines of `start`
    /// and `end`. The weights integrate over the cosine, exactly for polynomials in it up to degree
    /// 2n − 1. From 0 to 180 degrees, this is the rule for the expansion of a potential in Legendre
    /// polynomials of cos(theta).
    GaussLegendreCos {
        /// The name of the variable.
        #[schemars(regex(pattern = NAME_PATTERN))]
        name: String,
        /// The end of the interval that the first node is next to, from 0 to 180 degrees.
        #[schemars(range(min = 0))]
        start: f64,
        /// The end of the interval that the last node is next to, from 0 to 180 degrees.
        #[schemars(range(min = 0))]
        end: f64,
        /// The number of nodes.
        #[schemars(range(min = 1))]
        n: usize,
        /// The unit of `start` and `end`.
        #[schemars(extend("enum" = ANGLE_UNITS))]
        unit: String,
    },
}

/// The names of variables are identifiers, so that they can be used in formulas.
const NAME_PATTERN: &str = "^[A-Za-z_][A-Za-z0-9_]*$";

/// The units of angles.
const ANGLE_UNITS: [&str; 2] = ["deg", "rad"];

/// Error returned by [`GridInput::to_grid`].
#[derive(Clone, Debug, PartialEq, Error)]
#[error("at `{path}`: {kind}")]
pub struct GridInputError {
    /// The location of the invalid grid in the outermost one, e.g. `components.1`, or `(root)` for
    /// the outermost grid itself.
    pub path: String,
    /// What is wrong.
    pub kind: GridInputErrorKind,
}

/// What is wrong with a [`GridInput`].
#[derive(Clone, Debug, PartialEq, Error)]
pub enum GridInputErrorKind {
    /// A combination has no components, or `points` has no values.
    #[error("the grid is empty")]
    Empty,
    /// A range has fewer values than it needs.
    #[error("`n` is {n}, but must be at least {min}")]
    TooFewValues {
        /// The given number.
        n: usize,
        /// The smallest number allowed.
        min: usize,
    },
    /// The ends of a `log` range are not both positive.
    #[error("a `log` range needs positive `start` and `end`")]
    NotPositive,
    /// The ends of a range are equal.
    #[error("`start` and `end` are equal; use `points` for a single value")]
    EqualEnds,
    /// The ends of a `gauss_legendre_cos` range are not both from 0 to 180 degrees.
    #[error("`start` and `end` must be from 0 to 180 degrees")]
    AngleOutOfRange,
    /// The unit is unknown.
    #[error("unknown unit `{0}`; use one of {allowed}", allowed = unit_names().join(", "))]
    UnknownUnit(String),
    /// The unit of a `gauss_legendre_cos` range is not an angle.
    #[error("`{0}` is not a unit of angles")]
    NotAnAngle(String),
    /// Two components of a `cartesian` or `line` have the same variable.
    #[error("the variable `{0}` is in more than one component")]
    RepeatedVariable(String),
    /// The components of a `line` have different numbers of points.
    #[error("the components of a `line` need equal numbers of points, but have {0:?}")]
    DifferentLengths(Vec<usize>),
    /// The components of a `sum` have different variables, or the same ones as different
    /// quantities.
    #[error("the components of a `sum` need the same variables, each a length, an angle or a number in all of them")]
    DifferentVariables,
}

impl GridInput {
    /// Builds the grid, converting lengths to bohr and angles to radians.
    ///
    /// Points that are equal to an earlier one are left out, for example where two ranges of a
    /// `sum` meet. They still count for the lengths of the components of a `line`.
    ///
    /// # Errors
    ///
    /// Returns a [`GridInputError`] with the location of the first invalid part.
    ///
    /// # Examples
    ///
    /// ```
    /// use qc_scan::input::GridInput;
    ///
    /// let linear = |name: &str, start, end, n| GridInput::Linear {
    ///     name: name.to_owned(),
    ///     start,
    ///     end,
    ///     n,
    ///     unit: Some("bohr".to_owned()),
    /// };
    /// let grid = GridInput::Cartesian {
    ///     components: vec![linear("r", 1.0, 2.0, 2), linear("R", 4.0, 6.0, 3)],
    /// }
    /// .to_grid()
    /// .unwrap();
    ///
    /// let points: Vec<_> = grid
    ///     .points()
    ///     .iter()
    ///     .map(|point| [point[0].value, point[1].value])
    ///     .collect();
    /// assert_eq!(
    ///     points,
    ///     [
    ///         [1.0, 4.0],
    ///         [1.0, 5.0],
    ///         [1.0, 6.0],
    ///         [2.0, 4.0],
    ///         [2.0, 5.0],
    ///         [2.0, 6.0]
    ///     ]
    /// );
    /// ```
    pub fn to_grid(&self) -> Result<Grid, GridInputError> {
        let mut grid = self.build("")?;
        grid.remove_repeated_points();
        Ok(grid)
    }

    /// Builds the grid with its repeated points. `path` is its location in the outermost grid,
    /// empty for that grid itself.
    fn build(&self, path: &str) -> Result<Grid, GridInputError> {
        let build_all = |components: &[GridInput]| -> Result<Vec<Grid>, GridInputError> {
            let separator = if path.is_empty() { "" } else { "." };
            components
                .iter()
                .enumerate()
                .map(|(i, component)| component.build(&format!("{path}{separator}components.{i}")))
                .collect()
        };

        match self {
            Self::Cartesian { components } => cartesian(build_all(components)?),
            Self::Line { components } => line(build_all(components)?),
            Self::Sum { components } => sum(build_all(components)?),
            Self::Linear {
                name,
                start,
                end,
                n,
                unit,
            } => linear(*start, *end, *n).and_then(|values| single(name, unit.as_deref(), values)),
            Self::Log {
                name,
                start,
                end,
                n,
                unit,
            } => log(*start, *end, *n).and_then(|values| single(name, unit.as_deref(), values)),
            Self::Points { name, values, unit } => single(name, unit.as_deref(), unweighted(values.iter().copied())),
            Self::GaussLegendre {
                name,
                start,
                end,
                n,
                unit,
            } => gauss_legendre(*start, *end, *n).and_then(|values| single(name, unit.as_deref(), values)),
            Self::GaussLegendreCos {
                name,
                start,
                end,
                n,
                unit,
            } => gauss_legendre_cos(*start, *end, *n, unit).and_then(|values| single(name, Some("rad"), values)),
        }
        .map_err(|kind| GridInputError {
            path: if path.is_empty() {
                "(root)".to_owned()
            } else {
                path.to_owned()
            },
            kind,
        })
    }
}

/// Returns the grid of one variable with the given values in `unit`.
fn single(name: &str, unit: Option<&str>, values: Vec<GridValue>) -> Result<Grid, GridInputErrorKind> {
    if values.is_empty() {
        return Err(GridInputErrorKind::Empty);
    }
    let (quantity, factor) = match unit {
        None => (Quantity::Number, 1.0),
        Some(unit) => match angle_unit_to_radians(unit) {
            Some(factor) => (Quantity::Angle, factor),
            None => {
                let factor = length_unit_to_bohr(unit).map_err(|_| GridInputErrorKind::UnknownUnit(unit.to_owned()))?;
                (Quantity::Length, factor)
            }
        },
    };
    let convert = |x: GridValue| GridValue {
        value: x.value * factor,
        weight: x.weight.map(|weight| weight * factor),
    };
    Ok(Grid {
        variables: vec![Variable {
            name: name.to_owned(),
            quantity,
        }],
        points: values.into_iter().map(|x| vec![convert(x)]).collect(),
    })
}

fn cartesian(components: Vec<Grid>) -> Result<Grid, GridInputErrorKind> {
    let variables = joined_variables(&components)?;
    let points = components.iter().fold(vec![Vec::new()], |points, component| {
        points
            .iter()
            .flat_map(|left| component.points.iter().map(move |right| [left.as_slice(), right].concat()))
            .collect()
    });
    Ok(Grid { variables, points })
}

fn line(components: Vec<Grid>) -> Result<Grid, GridInputErrorKind> {
    let variables = joined_variables(&components)?;
    let lengths: Vec<usize> = components.iter().map(|component| component.points.len()).collect();
    if lengths.iter().any(|&length| length != lengths[0]) {
        return Err(GridInputErrorKind::DifferentLengths(lengths));
    }
    let points = (0..lengths[0])
        .map(|i| {
            components
                .iter()
                .flat_map(|component| component.points[i].iter().copied())
                .collect()
        })
        .collect();
    Ok(Grid { variables, points })
}

/// Returns the variables of all `components`, which must be different.
fn joined_variables(components: &[Grid]) -> Result<Vec<Variable>, GridInputErrorKind> {
    if components.is_empty() {
        return Err(GridInputErrorKind::Empty);
    }
    let mut variables: Vec<Variable> = Vec::new();
    for variable in components.iter().flat_map(|component| &component.variables) {
        if variables.iter().any(|other| other.name == variable.name) {
            return Err(GridInputErrorKind::RepeatedVariable(variable.name.clone()));
        }
        variables.push(variable.clone());
    }
    Ok(variables)
}

/// Joins the points of `components`, with the variables in the order of the first one.
fn sum(components: Vec<Grid>) -> Result<Grid, GridInputErrorKind> {
    let mut components = components.into_iter();
    let mut result = components.next().ok_or(GridInputErrorKind::Empty)?;
    for component in components {
        // The position in `component` of each variable of the result. Names are unique in a grid,
        // so with equal numbers of variables this is a permutation.
        let order: Option<Vec<usize>> = result
            .variables
            .iter()
            .map(|variable| component.variables.iter().position(|other| other == variable))
            .collect();
        let order = order
            .filter(|order| order.len() == component.variables.len())
            .ok_or(GridInputErrorKind::DifferentVariables)?;
        result
            .points
            .extend(component.points.iter().map(|point| order.iter().map(|&i| point[i]).collect()));
    }
    Ok(result)
}

fn linear(start: f64, end: f64, n: usize) -> Result<Vec<GridValue>, GridInputErrorKind> {
    check_range(start, end, n, 2)?;
    Ok(range(start, end, n, |t| start + (end - start) * t))
}

fn log(start: f64, end: f64, n: usize) -> Result<Vec<GridValue>, GridInputErrorKind> {
    check_range(start, end, n, 2)?;
    if start <= 0.0 || end <= 0.0 {
        return Err(GridInputErrorKind::NotPositive);
    }
    Ok(range(start, end, n, |t| start * (end / start).powf(t)))
}

/// Returns `value` at `n` equally spaced arguments from 0 to 1, with exactly `start` and `end` as
/// the first and last value.
fn range(start: f64, end: f64, n: usize, value: impl Fn(f64) -> f64) -> Vec<GridValue> {
    unweighted((0..n).map(|i| match i {
        0 => start,
        i if i == n - 1 => end,
        i => value(i as f64 / (n - 1) as f64),
    }))
}

fn unweighted(values: impl Iterator<Item = f64>) -> Vec<GridValue> {
    values.map(|value| GridValue { value, weight: None }).collect()
}

/// Returns the nodes in the order from `start` to `end`, with positive weights in either direction.
fn gauss_legendre(start: f64, end: f64, n: usize) -> Result<Vec<GridValue>, GridInputErrorKind> {
    check_range(start, end, n, 1)?;
    let degree = NonZeroUsize::new(n).expect("n is at least 1");
    let (center, half_width) = (0.5 * (start + end), 0.5 * (end - start));
    Ok(GaussLegendre::new(degree)
        .iter()
        .map(|&(node, weight)| GridValue {
            value: center + half_width * node,
            weight: Some(half_width.abs() * weight),
        })
        .collect())
}

/// Returns the nodes in radians, for `start` and `end` in `unit`.
fn gauss_legendre_cos(start: f64, end: f64, n: usize, unit: &str) -> Result<Vec<GridValue>, GridInputErrorKind> {
    let factor = angle_unit_to_radians(unit).ok_or_else(|| GridInputErrorKind::NotAnAngle(unit.to_owned()))?;
    check_range(start, end, n, 1)?;
    let (start, end) = (start * factor, end * factor);
    if [start, end].iter().any(|angle| !(0.0..=std::f64::consts::PI).contains(angle)) {
        return Err(GridInputErrorKind::AngleOutOfRange);
    }
    let mut values = gauss_legendre(start.cos(), end.cos(), n)?;
    for x in &mut values {
        x.value = x.value.acos();
    }
    Ok(values)
}

fn check_range(start: f64, end: f64, n: usize, min: usize) -> Result<(), GridInputErrorKind> {
    if n < min {
        return Err(GridInputErrorKind::TooFewValues { n, min });
    }
    if start == end {
        return Err(GridInputErrorKind::EqualEnds);
    }
    Ok(())
}

/// Returns the size of one angle `unit` in radians, or `None` if it isn't a unit of angles.
fn angle_unit_to_radians(unit: &str) -> Option<f64> {
    match unit {
        "deg" => Some(1f64.to_radians()),
        "rad" => Some(1.0),
        _ => None,
    }
}

/// Returns the names of all units a variable can have.
fn unit_names() -> Vec<&'static str> {
    [length_unit_names(), ANGLE_UNITS.to_vec()].concat()
}

#[cfg(test)]
mod tests {
    use std::f64::consts::{
        FRAC_PI_2,
        PI,
    };

    use qc_utils::assert_approx_eq;
    use qc_utils::input::{
        InputError,
        deserialize_validated,
    };

    use super::*;

    fn parse(json5_text: &str) -> Result<GridInput, InputError> {
        deserialize_validated(json5::from_str(json5_text).unwrap())
    }

    fn grid(json5_text: &str) -> Grid {
        parse(json5_text).unwrap().to_grid().unwrap()
    }

    fn grid_error(json5_text: &str) -> (String, GridInputErrorKind) {
        let error = parse(json5_text).unwrap().to_grid().unwrap_err();
        (error.path, error.kind)
    }

    /// Values of all points, without weights.
    fn values(grid: &Grid) -> Vec<Vec<f64>> {
        grid.points()
            .iter()
            .map(|point| point.iter().map(|x| x.value).collect())
            .collect()
    }

    /// Values of the first variable at all points.
    fn first_values(grid: &Grid) -> Vec<f64> {
        grid.points().iter().map(|point| point[0].value).collect()
    }

    /// The quadrature of `f` over the first variable.
    fn integral(grid: &Grid, f: impl Fn(f64) -> f64) -> f64 {
        grid.points()
            .iter()
            .map(|point| point[0].weight.unwrap() * f(point[0].value))
            .sum()
    }

    #[test]
    fn test_linear_and_log() {
        let linear = grid("{ type: 'linear', name: 'x', start: 1, end: 3, n: 5 }");
        assert_eq!(first_values(&linear), [1.0, 1.5, 2.0, 2.5, 3.0]);
        assert_eq!(linear.variables()[0].quantity, Quantity::Number);
        assert!(linear.points().iter().all(|point| point[0].weight.is_none()));

        let descending = grid("{ type: 'linear', name: 'x', start: 3, end: 1, n: 3 }");
        assert_eq!(first_values(&descending), [3.0, 2.0, 1.0]);

        let log = grid("{ type: 'log', name: 'x', start: 0.1, end: 1000, n: 5 }");
        assert_approx_eq!(iter => first_values(&log), [0.1, 1.0, 10.0, 100.0, 1000.0], 1e-14);
        // The ends are exact, so that ranges can meet.
        assert_eq!((log.points()[0][0].value, log.points()[4][0].value), (0.1, 1000.0));
    }

    #[test]
    fn test_units() {
        let angles = grid("{ type: 'points', name: 't', values: [0, 90, 180], unit: 'deg' }");
        assert_eq!(first_values(&angles), [0.0, FRAC_PI_2, PI]);
        assert_eq!(angles.variables()[0].quantity, Quantity::Angle);

        // CODATA 2022 bohr radius; the tolerance is explained in `qc_molecule`.
        let lengths = grid("{ type: 'points', name: 'R', values: [0.529177210544], unit: 'Angstrom' }");
        assert_approx_eq!(first_values(&lengths)[0], 1.0, 1e-12);
        assert_eq!(lengths.variables()[0].quantity, Quantity::Length);

        // Weights have the unit of the variable: they add up to the length of the interval.
        let nodes = grid("{ type: 'gauss_legendre', name: 't', start: 0, end: 180, n: 4, unit: 'deg' }");
        assert_approx_eq!(integral(&nodes, |_| 1.0), PI, 1e-14);
    }

    #[test]
    fn test_gauss_legendre() {
        // Closed form of the 2-point rule: nodes ±1/√3, weights 1.
        let two = grid("{ type: 'gauss_legendre', name: 'x', start: -1, end: 1, n: 2 }");
        assert_approx_eq!(iter => first_values(&two), [-1.0 / 3f64.sqrt(), 1.0 / 3f64.sqrt()], 1e-15);
        assert_approx_eq!(integral(&two, |_| 1.0), 2.0, 1e-15);

        for n in [1, 2, 3, 8, 20] {
            let nodes = |start: f64, end: f64| {
                GridInput::GaussLegendre {
                    name: "x".to_owned(),
                    start,
                    end,
                    n,
                    unit: None,
                }
                .to_grid()
                .unwrap()
            };
            let ascending = nodes(1.0, 2.0);
            for degree in 0..2 * n as i32 {
                let exact = (2f64.powi(degree + 1) - 1.0) / f64::from(degree + 1);
                assert_approx_eq!(
                    integral(&ascending, |x| x.powi(degree)),
                    exact,
                    1e-13,
                    "n {n}, degree {degree}"
                );
            }
            // One degree higher is not exact; for small n the error is far above rounding.
            if n <= 3 {
                let degree = 2 * n as i32;
                let exact = (2f64.powi(degree + 1) - 1.0) / f64::from(degree + 1);
                assert!((integral(&ascending, |x| x.powi(degree)) - exact).abs() > 1e-5);
            }

            // The other direction has the same rule in the opposite order.
            let mut reversed = nodes(2.0, 1.0);
            reversed.points.reverse();
            for (x, y) in ascending.points().iter().zip(reversed.points()) {
                assert_approx_eq!(x[0].value, y[0].value, 1e-15);
                assert_approx_eq!(x[0].weight.unwrap(), y[0].weight.unwrap(), 1e-15);
            }
        }
    }

    #[test]
    fn test_gauss_legendre_cos() {
        let n = 6;
        let theta = grid("{ type: 'gauss_legendre_cos', name: 'theta', start: 0, end: 180, n: 6, unit: 'deg' }");
        let angles = first_values(&theta);
        assert!(angles.is_sorted() && angles[0] > 0.0 && angles[n - 1] < PI);
        for (i, angle) in angles.iter().enumerate() {
            assert_approx_eq!(angle + angles[n - 1 - i], PI, 1e-14);
        }
        // Orthogonality of the Legendre polynomials, ∫ P_k P_l dcosθ = 2/(2k + 1) δ_kl, is exact
        // for k + l ≤ 2n − 1.
        let legendre = |l: usize, x: f64| {
            let (mut previous, mut current) = (0.0, 1.0);
            for k in 0..l {
                let k = k as f64;
                (previous, current) = (current, ((2.0 * k + 1.0) * x * current - k * previous) / (k + 1.0));
            }
            current
        };
        for k in 0..n {
            for l in 0..n {
                let overlap = integral(&theta, |angle| legendre(k, angle.cos()) * legendre(l, angle.cos()));
                let exact = if k == l { 2.0 / (2 * k + 1) as f64 } else { 0.0 };
                assert_approx_eq!(abs => overlap, exact, 1e-14, "{k}, {l}");
            }
        }

        // From 0 to 90 degrees, for the symmetric diatom: ∫₀¹ x² dx.
        let half = grid("{ type: 'gauss_legendre_cos', name: 'theta', start: 0, end: 90, n: 3, unit: 'deg' }");
        assert!(first_values(&half).iter().all(|&angle| angle < FRAC_PI_2));
        assert_approx_eq!(integral(&half, |angle| angle.cos().powi(2)), 1.0 / 3.0, 1e-14);
    }

    #[test]
    fn test_cartesian_varies_last_component_fastest() {
        let product = grid(
            "{ type: 'cartesian', components: [
                { type: 'points', name: 'a', values: [1, 2] },
                { type: 'gauss_legendre', name: 'b', start: 1, end: 3, n: 1 },
                { type: 'points', name: 'c', values: [5, 6, 7] },
            ] }",
        );
        let names: Vec<_> = product.variables().iter().map(|variable| variable.name.as_str()).collect();
        assert_eq!(names, ["a", "b", "c"]);
        assert_eq!(
            values(&product),
            [
                [1.0, 2.0, 5.0],
                [1.0, 2.0, 6.0],
                [1.0, 2.0, 7.0],
                [2.0, 2.0, 5.0],
                [2.0, 2.0, 6.0],
                [2.0, 2.0, 7.0],
            ]
        );
        // Every variable keeps its own weight.
        for point in product.points() {
            assert_eq!((point[0].weight, point[2].weight), (None, None));
            assert_approx_eq!(point[1].weight.unwrap(), 2.0, 1e-15);
        }
    }

    #[test]
    fn test_line_advances_components_together() {
        let line = grid(
            "{ type: 'line', components: [
                { type: 'points', name: 'a', values: [1, 2, 3] },
                { type: 'linear', name: 'b', start: 10, end: 30, n: 3 },
            ] }",
        );
        assert_eq!(values(&line), [[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]]);
    }

    #[test]
    fn test_sum_orders_variables_and_removes_repeated_points() {
        let ranges = grid(
            "{ type: 'sum', components: [
                { type: 'linear', name: 'R', start: 0.3, end: 0.8, n: 2, unit: 'nm' },
                { type: 'log', name: 'R', start: 0.8, end: 3.2, n: 3, unit: 'nm' },
            ] }",
        );
        assert_eq!(ranges.points().len(), 4);

        let swapped = grid(
            "{ type: 'sum', components: [
                { type: 'line', components: [
                    { type: 'points', name: 'a', values: [1, 0] }, { type: 'points', name: 'b', values: [2, 5] },
                ] },
                { type: 'line', components: [
                    { type: 'points', name: 'b', values: [4, 5] }, { type: 'points', name: 'a', values: [3, -0.0] },
                ] },
            ] }",
        );
        assert_eq!(values(&swapped), [[1.0, 2.0], [0.0, 5.0], [3.0, 4.0]]);
    }

    #[test]
    fn test_grid_errors() {
        let root = "(root)".to_owned();
        assert_eq!(
            grid_error(
                "{ type: 'cartesian', components: [
                    { type: 'points', name: 'a', values: [1] },
                    { type: 'line', components: [
                        { type: 'points', name: 'b', values: [1, 2] }, { type: 'points', name: 'c', values: [1] },
                    ] },
                ] }"
            ),
            ("components.1".to_owned(), GridInputErrorKind::DifferentLengths(vec![2, 1]))
        );
        // The path of a grid two levels down.
        assert_eq!(
            grid_error(
                "{ type: 'sum', components: [{ type: 'sum', components: [
                    { type: 'linear', name: 'a', start: 1, end: 1, n: 2 },
                ] }] }"
            ),
            ("components.0.components.0".to_owned(), GridInputErrorKind::EqualEnds)
        );
        assert_eq!(
            grid_error(
                "{ type: 'cartesian', components: [
                    { type: 'points', name: 'a', values: [1] }, { type: 'points', name: 'a', values: [2] },
                ] }"
            ),
            (root.clone(), GridInputErrorKind::RepeatedVariable("a".to_owned()))
        );
        // Another name, another quantity, and an additional variable.
        for second in [
            "{ type: 'points', name: 'b', values: [2] }",
            "{ type: 'points', name: 'a', values: [2], unit: 'deg' }",
            "{ type: 'line', components: [
                { type: 'points', name: 'a', values: [2] }, { type: 'points', name: 'b', values: [2] },
            ] }",
        ] {
            let text = format!("{{ type: 'sum', components: [{{ type: 'points', name: 'a', values: [1] }}, {second}] }}");
            assert_eq!(grid_error(&text), (root.clone(), GridInputErrorKind::DifferentVariables));
        }
        assert_eq!(
            grid_error("{ type: 'gauss_legendre_cos', name: 't', start: 0, end: 181, n: 2, unit: 'deg' }"),
            (root, GridInputErrorKind::AngleOutOfRange)
        );
    }

    #[test]
    fn test_errors_of_grids_not_checked_by_the_schema() {
        let kind = |input: GridInput| input.to_grid().unwrap_err().kind;
        let name = || "x".to_owned();
        assert_eq!(kind(GridInput::Cartesian { components: vec![] }), GridInputErrorKind::Empty);
        assert_eq!(kind(GridInput::Line { components: vec![] }), GridInputErrorKind::Empty);
        assert_eq!(kind(GridInput::Sum { components: vec![] }), GridInputErrorKind::Empty);
        assert_eq!(
            kind(GridInput::Points {
                name: name(),
                values: vec![],
                unit: None
            }),
            GridInputErrorKind::Empty
        );
        assert_eq!(
            kind(GridInput::Linear {
                name: name(),
                start: 0.0,
                end: 1.0,
                n: 1,
                unit: None
            }),
            GridInputErrorKind::TooFewValues { n: 1, min: 2 }
        );
        assert_eq!(
            kind(GridInput::GaussLegendre {
                name: name(),
                start: 0.0,
                end: 1.0,
                n: 0,
                unit: None
            }),
            GridInputErrorKind::TooFewValues { n: 0, min: 1 }
        );
        assert_eq!(
            kind(GridInput::Log {
                name: name(),
                start: 0.0,
                end: 1.0,
                n: 2,
                unit: None
            }),
            GridInputErrorKind::NotPositive
        );
        assert_eq!(
            kind(GridInput::Points {
                name: name(),
                values: vec![1.0],
                unit: Some("mile".to_owned())
            }),
            GridInputErrorKind::UnknownUnit("mile".to_owned())
        );
        assert_eq!(
            kind(GridInput::GaussLegendreCos {
                name: name(),
                start: 0.0,
                end: 1.0,
                n: 2,
                unit: "bohr".to_owned()
            }),
            GridInputErrorKind::NotAnAngle("bohr".to_owned())
        );
    }

    #[test]
    fn test_schema_violations_have_paths() {
        let paths = |json5_text: &str| match parse(json5_text) {
            Err(InputError::Schema(violations)) => {
                violations.into_iter().map(|violation| violation.path).collect::<Vec<_>>()
            }
            other => panic!("expected schema violations, got {other:?}"),
        };
        let nested =
            |component: &str| format!("{{ type: 'sum', components: [{{ type: 'cartesian', components: [{component}] }}] }}");
        let prefix = "components.0.components.0";
        for (component, path) in [
            ("{ type: 'linear', name: 'x', start: 0, end: 1, n: 1 }", ".n"),
            ("{ type: 'log', name: 'x', start: 0, end: 1, n: 2 }", ".start"),
            ("{ type: 'points', name: 'x', values: [] }", ".values"),
            ("{ type: 'points', name: 'x', values: [1, 'a'] }", ".values.1"),
            ("{ type: 'points', name: 'x y', values: [1] }", ".name"),
            ("{ type: 'points', name: 'x', values: [1], unit: 'mile' }", ".unit"),
            (
                "{ type: 'gauss_legendre_cos', name: 'x', start: 0, end: 1, n: 2, unit: 'bohr' }",
                ".unit",
            ),
            ("{ type: 'spline', name: 'x' }", ".type"),
            // An entry of another type, a missing one and an unknown one.
            ("{ type: 'points', name: 'x', values: [1], n: 3 }", ".n"),
            ("{ type: 'points', name: 'x' }", ""),
            ("{ type: 'points', name: 'x', values: [1], colour: 1 }", ""),
            ("{ type: 'line', components: [] }", ".components"),
        ] {
            assert_eq!(paths(&nested(component)), [format!("{prefix}{path}")], "{component}");
        }
    }

    #[test]
    fn test_serialisation_round_trip() {
        let input = parse(
            "{ type: 'cartesian', components: [
                { type: 'gauss_legendre_cos', name: 'theta', start: 0, end: 180, n: 8, unit: 'deg' },
                { type: 'points', name: 'x', values: [0.1] },
            ] }",
        )
        .unwrap();
        let value = serde_json::to_value(&input).unwrap();
        assert_eq!(deserialize_validated::<GridInput>(value).unwrap(), input);
    }
}
