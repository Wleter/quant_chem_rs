//! Points of named variables.

use std::collections::HashSet;

use serde::{
    Deserialize,
    Serialize,
};

/// A list of points with a value for each of its named variables.
///
/// Lengths are in bohr and angles in radians, whatever units the grid was given in. The points
/// have a fixed order and no two are equal, so a point can be named by its index. Grids are built
/// by [`GridInput::to_grid`](crate::input::GridInput::to_grid).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "UncheckedGrid")]
pub struct Grid {
    pub(crate) variables: Vec<Variable>,
    /// One value per variable, in the order of `variables`.
    pub(crate) points: Vec<Vec<GridValue>>,
}

/// A [`Grid`] as it is read from a file.
#[derive(Deserialize)]
struct UncheckedGrid {
    variables: Vec<Variable>,
    points: Vec<Vec<GridValue>>,
}

impl TryFrom<UncheckedGrid> for Grid {
    type Error = &'static str;

    fn try_from(UncheckedGrid { variables, points }: UncheckedGrid) -> Result<Self, Self::Error> {
        if points.iter().any(|point| point.len() != variables.len()) {
            return Err("a point of the grid doesn't have one value per variable");
        }
        Ok(Self { variables, points })
    }
}

/// A [`Grid`] with every combination of the values of its variables, as made by
/// [`Grid::to_product`].
#[derive(Clone, Debug, PartialEq)]
pub struct GridProduct {
    /// For each variable of the grid, its distinct values in ascending order. Equal values with
    /// different weights are distinct.
    pub axes: Vec<Vec<GridValue>>,
    /// For each point of the grid, the positions of its values in `axes`.
    pub positions: Vec<Vec<usize>>,
}

/// A variable of a [`Grid`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Variable {
    /// The name, unique in its grid.
    pub name: String,
    /// What the values of the variable are.
    pub quantity: Quantity,
}

/// What the values of a [`Variable`] are.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Quantity {
    /// A length in bohr.
    Length,
    /// An angle in radians.
    Angle,
    /// A number without a unit.
    Number,
}

/// The value of one variable at a point of a [`Grid`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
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

    /// Returns the values of each variable and the place of every point among them, or `None` if
    /// the points are not all combinations of these values.
    ///
    /// # Examples
    ///
    /// ```
    /// use qc_scan::input::GridInput;
    ///
    /// let input: GridInput = serde_json::from_value(serde_json::json!({
    ///     "type": "cartesian",
    ///     "components": [
    ///         { "type": "points", "name": "x", "values": [2, 1] },
    ///         { "type": "points", "name": "y", "values": [5, 6, 7] },
    ///     ],
    /// }))
    /// .unwrap();
    /// let product = input.to_grid().unwrap().to_product().unwrap();
    /// assert_eq!(product.axes[0].len(), 2);
    /// // The first point is x = 2, y = 5.
    /// assert_eq!(product.positions[0], [1, 0]);
    /// ```
    pub fn to_product(&self) -> Option<GridProduct> {
        // Adding 0 turns -0 into 0, which is the same value. No weight comes before any weight.
        let order = |a: &GridValue, b: &GridValue| {
            let weight = |x: &GridValue| x.weight.unwrap_or(f64::NEG_INFINITY);
            (a.value + 0.0)
                .total_cmp(&(b.value + 0.0))
                .then(weight(a).total_cmp(&weight(b)))
        };
        let axes: Vec<Vec<GridValue>> = (0..self.variables.len())
            .map(|variable| {
                let mut values: Vec<GridValue> = self.points.iter().map(|point| point[variable]).collect();
                values.sort_by(order);
                values.dedup_by(|a, b| order(a, b).is_eq());
                values
            })
            .collect();
        // No two points are equal, so there are as many as combinations only if each is there.
        let n_combinations = axes
            .iter()
            .try_fold(1usize, |product, values| product.checked_mul(values.len()));
        if n_combinations != Some(self.points.len()) {
            return None;
        }
        let position = |(x, values): (&GridValue, &Vec<GridValue>)| values.partition_point(|value| order(value, x).is_lt());
        let positions = self
            .points
            .iter()
            .map(|point| point.iter().zip(&axes).map(position).collect())
            .collect();
        Some(GridProduct { axes, positions })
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

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::input::GridInput;

    fn grid(value: serde_json::Value) -> Grid {
        serde_json::from_value::<GridInput>(value).unwrap().to_grid().unwrap()
    }

    fn points(name: &str, values: &[f64]) -> serde_json::Value {
        json!({ "type": "points", "name": name, "values": values })
    }

    #[test]
    fn test_product_of_joined_ranges() {
        // The ranges of x meet in 2, where the points are removed once.
        let x = json!({ "type": "sum", "components": [points("x", &[2.0, 3.0]), points("x", &[-1.0, 2.0])] });
        let grid = grid(json!({ "type": "cartesian", "components": [points("y", &[7.0, 6.0]), x] }));
        let product = grid.to_product().unwrap();
        let values = |variable: usize| product.axes[variable].iter().map(|x| x.value).collect::<Vec<_>>();
        assert_eq!((values(0), values(1)), (vec![6.0, 7.0], vec![-1.0, 2.0, 3.0]));
        // Every point is found at its place.
        for (point, position) in grid.points().iter().zip(&product.positions) {
            for (variable, x) in point.iter().enumerate() {
                assert_eq!(product.axes[variable][position[variable]], *x);
            }
        }
    }

    #[test]
    fn test_no_product() {
        let line = json!({ "type": "line", "components": [points("x", &[1.0, 2.0]), points("y", &[1.0, 2.0])] });
        assert_eq!(grid(line).to_product(), None);
        // As many points as combinations of two values each, but with three values of x.
        let part = |x: &[f64], y: &[f64]| json!({ "type": "cartesian", "components": [points("x", x), points("y", y)] });
        let sum = json!({ "type": "sum", "components": [part(&[1.0, 2.0], &[1.0]), part(&[1.0, 3.0], &[2.0])] });
        assert_eq!(grid(sum).to_product(), None);
    }

    #[test]
    fn test_serialisation_round_trip() {
        let grid =
            grid(json!({ "type": "gauss_legendre_cos", "name": "theta", "start": 0, "end": 180, "n": 3, "unit": "deg" }));
        let mut value = serde_json::to_value(&grid).unwrap();
        assert_eq!(serde_json::from_value::<Grid>(value.clone()).unwrap(), grid);
        value["points"][1] = json!([]);
        let error = serde_json::from_value::<Grid>(value).unwrap_err();
        assert!(error.to_string().contains("one value per variable"), "{error}");
    }
}
