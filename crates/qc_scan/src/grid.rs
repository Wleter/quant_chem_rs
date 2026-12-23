//! Points of named variables.

use std::collections::HashSet;

/// A list of points with a value for each of its named variables.
///
/// Lengths are in bohr and angles in radians, whatever units the grid was given in. The points
/// have a fixed order and no two are equal, so a point can be named by its index. Grids are built
/// by [`GridInput::to_grid`](crate::input::GridInput::to_grid).
#[derive(Clone, Debug, PartialEq)]
pub struct Grid {
    pub(crate) variables: Vec<Variable>,
    /// One value per variable, in the order of `variables`.
    pub(crate) points: Vec<Vec<GridValue>>,
}

/// A variable of a [`Grid`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Variable {
    /// The name, unique in its grid.
    pub name: String,
    /// What the values of the variable are.
    pub quantity: Quantity,
}

/// What the values of a [`Variable`] are.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Quantity {
    /// A length in bohr.
    Length,
    /// An angle in radians.
    Angle,
    /// A number without a unit.
    Number,
}

/// The value of one variable at a point of a [`Grid`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GridValue {
    /// The value, in the unit of its [`Quantity`].
    pub value: f64,
    /// The weight of the value in the quadrature rule it is a node of, or `None` if it isn't one.
    pub weight: Option<f64>,
}

impl Grid {
    /// Returns the variables, in the order of the values of each point.
    pub fn variables(&self) -> &[Variable] {
        &self.variables
    }

    /// Returns the points, each with one value per [variable](Self::variables).
    pub fn points(&self) -> &[Vec<GridValue>] {
        &self.points
    }

    /// Removes every point that is equal to an earlier one, weights included.
    pub(crate) fn remove_repeated_points(&mut self) {
        let mut seen = HashSet::new();
        self.points.retain(|point| {
            // Adding 0 turns -0 into 0, which has other bits but is the same value.
            let key: Vec<_> = point
                .iter()
                .map(|x| ((x.value + 0.0).to_bits(), x.weight.map(f64::to_bits)))
                .collect();
            seen.insert(key)
        });
    }
}
