//! Rotations for the tests.

use crate::polynomial::Frame;

/// Returns the matrix of the rotation by `angle` about the unit vector `axis` (Rodrigues).
pub(crate) fn rotation(axis: [f64; 3], angle: f64) -> [[f64; 3]; 3] {
    let (sin, cos) = angle.sin_cos();
    let [x, y, z] = axis;
    let c = 1.0 - cos;
    [
        [cos + x * x * c, x * y * c - z * sin, x * z * c + y * sin],
        [y * x * c + z * sin, cos + y * y * c, y * z * c - x * sin],
        [z * x * c - y * sin, z * y * c + x * sin, cos + z * z * c],
    ]
}

/// Returns `r · v`.
pub(crate) fn rotate(r: &[[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    r.map(|row| row[0] * v[0] + row[1] * v[1] + row[2] * v[2])
}

/// A frame in general orientation: the axes of the molecule rotated by 1.1 about `(1, 2, 3)/√14`.
pub(crate) fn tilted_frame() -> Frame {
    let norm = 14.0_f64.sqrt();
    let r = rotation([1.0 / norm, 2.0 / norm, 3.0 / norm], 1.1);
    [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]].map(|e| rotate(&r, e))
}

/// Returns `frame` turned by `angle` about its third axis: `e₁′ = cos e₁ + sin e₂`,
/// `e₂′ = −sin e₁ + cos e₂`.
pub(crate) fn rotated_frame(frame: &Frame, angle: f64) -> Frame {
    let (sin, cos) = angle.sin_cos();
    let [e1, e2, e3] = *frame;
    [
        std::array::from_fn(|k| cos * e1[k] + sin * e2[k]),
        std::array::from_fn(|k| -sin * e1[k] + cos * e2[k]),
        e3,
    ]
}
