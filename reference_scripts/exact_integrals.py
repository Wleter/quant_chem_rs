"""Nuclear-attraction, electron-repulsion and Gaussian-potential integrals in high precision with
mpmath, to measure the rounding errors of `qc_integral` and of PySCF.

Method for the first two, deliberately different from the McMurchie-Davidson scheme of `qc_integral`. With

    1 / r = 2 / sqrt(pi) int_0^inf exp(-u^2 r^2) du

the integrand of a primitive integral is, for fixed u, a Gaussian in the electron coordinates
and factorises into x, y and z. Substituting s = t^2 = u^2 / (rho + u^2), where rho is the exponent
p of the pair for a point charge and p q / (p + q) for two pairs, each direction becomes the mean
of a polynomial under a normal distribution whose means and covariances are linear in s, hence a
polynomial in s. The product of the three directions, sum_m c_m s^m, integrates to
sum_m c_m F_m(T) with the Boys function F_m. This is the integral behind Rys quadrature (Dupuis,
Rys, King, https://doi.org/10.1063/1.432807), done exactly instead of by quadrature.

Functions use the normalisation of `qc_integral`: Cartesian components with unit norm of x^l,
normalised real solid harmonics in the order m = -l..l (p as x, y, z).

This module is imported by other scripts and has no output of its own.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cache, lru_cache
from math import comb, factorial

from mpmath import mp, mpf

from boys_reference import boys
from dawson_reference import dawson_function

# Working precision in significant digits. The cancellation in the sums over m and over primitives
# loses far fewer than the 24 digits beyond f64 precision.
mp.dps = 40

type Polynomial = list[mpf]
type Powers = tuple[int, int, int]
type Vector = tuple[mpf, mpf, mpf]


@dataclass(frozen=True)
class Shell:
    """A contracted shell. `coefficients` multiply the unnormalised primitives and include all
    normalisation, so that x^l has unit norm."""

    center: Vector
    l: int
    exponents: tuple[mpf, ...]
    coefficients: tuple[mpf, ...]


@dataclass(frozen=True)
class Function:
    """A basis function: a shell's radial contraction times a polynomial, given as pairs of
    powers (i, j, k) and coefficients."""

    shell: Shell
    terms: tuple[tuple[Powers, mpf], ...]


def double_factorial(n: int) -> int:
    """(2n - 1)!!, with (-1)!! = 1."""
    return factorial(2 * n) // (2**n * factorial(n))


def make_shell(center: Sequence[float], l: int, exponents: Sequence[float], coefficients: Sequence[float]) -> Shell:
    """Builds a shell from coefficients for normalised primitives, taking every float as exact."""

    def axial_norm(total_exponent: mpf) -> mpf:
        return double_factorial(l) / (2 * total_exponent) ** l * (mp.pi / total_exponent) ** mpf(1.5)

    alphas = [mpf(a) for a in exponents]
    scaled = [mpf(c) / mp.sqrt(axial_norm(2 * a)) for a, c in zip(alphas, coefficients, strict=True)]
    norm = mp.sqrt(sum(c * d * axial_norm(a + b) for a, c in zip(alphas, scaled) for b, d in zip(alphas, scaled)))
    x, y, z = (mpf(x) for x in center)
    return Shell((x, y, z), l, tuple(alphas), tuple(c / norm for c in scaled))


def cartesian_powers(l: int) -> list[Powers]:
    return [(i, j, l - i - j) for i in range(l, -1, -1) for j in range(l - i, -1, -1)]


def solid_harmonic(l: int, m: int) -> tuple[tuple[Powers, mpf], ...]:
    """Normalised real solid harmonic: the real (m >= 0) or imaginary (m < 0) part of
    (x + i y)^|m| times the |m|-th derivative of the Legendre polynomial P_l, made homogeneous
    with powers of r^2."""
    order = abs(m)
    terms: dict[Powers, mpf] = {}
    for k in range((l - order) // 2 + 1):
        power_z = l - 2 * k - order
        legendre = mpf((-1) ** k * comb(l, k) * comb(2 * l - 2 * k, l) * factorial(l - 2 * k)) / factorial(power_z)
        for w in range(int(m < 0), order + 1, 2):
            azimuthal = (-1) ** (w // 2) * comb(order, w)
            # r^(2k) = sum over a + b + c = k of k! / (a! b! c!) x^(2a) y^(2b) z^(2c).
            for a in range(k + 1):
                for b in range(k - a + 1):
                    powers = (order - w + 2 * a, w + 2 * b, power_z + 2 * (k - a - b))
                    terms[powers] = terms.get(powers, mpf(0)) + legendre * azimuthal * comb(k, a) * comb(k - a, b)

    def overlap(a: Powers, b: Powers) -> mpf:
        sums = [i + j for i, j in zip(a, b)]
        if any(n % 2 for n in sums):
            return mpf(0)
        value = mpf(1) / double_factorial(l)
        for n in sums:
            value *= double_factorial(n // 2)
        return value

    norm = mp.sqrt(sum(c * d * overlap(a, b) for a, c in terms.items() for b, d in terms.items()))
    return tuple((powers, c / norm) for powers, c in terms.items())


def functions(shell: Shell, cartesian: bool) -> list[Function]:
    """The functions of `shell` in the order of `qc_integral` (and PySCF)."""
    if cartesian or shell.l <= 1:
        return [Function(shell, ((powers, mpf(1)),)) for powers in cartesian_powers(shell.l)]
    return [Function(shell, solid_harmonic(shell.l, m)) for m in range(-shell.l, shell.l + 1)]


def multiply(a: Polynomial, b: Polynomial) -> Polynomial:
    product = [mpf(0)] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            product[i + j] += x * y
    return product


def add(a: Polynomial, b: Polynomial) -> Polynomial:
    if len(a) < len(b):
        a, b = b, a
    return [x + (b[i] if i < len(b) else 0) for i, x in enumerate(a)]


def power(a: Polynomial, n: int) -> Polynomial:
    result = [mpf(1)]
    for _ in range(n):
        result = multiply(result, a)
    return result


def shifted_product(mean: Polynomial, a: mpf, i: int, b: mpf, j: int) -> list[Polynomial]:
    """Coefficients, by powers of y, of (x - a)^i (x - b)^j with x = mean + y."""
    result = [[mpf(0)] for _ in range(i + j + 1)]
    for m in range(i + 1):
        for n in range(j + 1):
            from_a = power(add(mean, [-a]), i - m)
            from_b = power(add(mean, [-b]), j - n)
            count = mpf(comb(i, m) * comb(j, n))
            result[m + n] = add(result[m + n], multiply([count], multiply(from_a, from_b)))
    return result


def mean_product(
    first: list[Polynomial], second: list[Polynomial], var1: Polynomial, var2: Polynomial, cov: Polynomial
) -> Polynomial:
    """Mean of first(y1) second(y2) for centred normal variables y1, y2 with the given
    variances and covariance."""
    result = [mpf(0)]
    for m, a in enumerate(first):
        for n, b in enumerate(second):
            if (m + n) % 2:
                continue
            # Isserlis: k pairs (y1, y2), the rest paired among themselves.
            moment = [mpf(0)]
            for k in range(m % 2, min(m, n) + 1, 2):
                count = comb(m, k) * comb(n, k) * factorial(k)
                count *= double_factorial((m - k) // 2) * double_factorial((n - k) // 2)
                term = multiply(power(cov, k), multiply(power(var1, (m - k) // 2), power(var2, (n - k) // 2)))
                moment = add(moment, multiply([mpf(count)], term))
            result = add(result, multiply(multiply(a, b), moment))
    return result


@lru_cache(maxsize=None)
def boys_values(m_max: int, t: mpf) -> tuple[mpf, ...]:
    return tuple(boys(m, t) for m in range(m_max + 1))


@lru_cache(maxsize=None)
def dawson_values(m_max: int, t: mpf) -> tuple[mpf, ...]:
    return tuple(dawson_function(m, t) for m in range(m_max + 1))


def squared_distance(a: Vector, b: Vector) -> mpf:
    return sum(((x - y) ** 2 for x, y in zip(a, b)), mpf(0))


def product_center(alpha: mpf, a: Vector, beta: mpf, b: Vector) -> Vector:
    x, y, z = ((alpha * s + beta * t) / (alpha + beta) for s, t in zip(a, b))
    return (x, y, z)


def integrate(
    directions: list[Polynomial], t: mpf, function_values: Callable[[int, mpf], tuple[mpf, ...]] = boys_values
) -> mpf:
    """sum_m c_m F_m(t) for the product sum_m c_m s^m of `directions`, or with other functions than F_m."""
    x, y, z = directions
    product = multiply(multiply(x, y), z)
    return sum((c * f for c, f in zip(product, function_values(len(product) - 1, t))), mpf(0))


@lru_cache(maxsize=None)
def cartesian_attraction(a: Shell, i: Powers, b: Shell, j: Powers, position: Vector) -> mpf:
    """<a_i| 1 / |r - position| |b_j> for Cartesian components i, j."""
    total = mpf(0)
    for alpha, c_a in zip(a.exponents, a.coefficients):
        for beta, c_b in zip(b.exponents, b.coefficients):
            p = alpha + beta
            center = product_center(alpha, a.center, beta, b.center)
            directions = []
            for k in range(3):
                mean = [center[k], position[k] - center[k]]
                pair = shifted_product(mean, a.center[k], i[k], b.center[k], j[k])
                variance = multiply([mpf(1) / (2 * p)], [mpf(1), mpf(-1)])
                directions.append(mean_product(pair, [[mpf(1)]], variance, [mpf(0)], [mpf(0)]))
            overlap = mp.exp(-alpha * beta / p * squared_distance(a.center, b.center))
            value = integrate(directions, p * squared_distance(center, position))
            total += c_a * c_b * 2 * mp.pi / p * overlap * value
    return total


@cache
def cartesian_gaussian(
    a: Shell, i: Powers, b: Shell, j: Powers, distance_power: int, exponent: mpf, position: Vector
) -> mpf:
    """<a_i| R^distance_power exp(-exponent R^2) |b_j>, R = |r - position|, for Cartesian components i, j.

    The product of the three Gaussians is a Gaussian with an exponent q, under which each direction is the
    mean of a polynomial. For 1 / R see the head of the module, with q for rho. Likewise
    1 / R^2 = int_0^inf exp(-t R^2) dt, and with s = t / (q + t) the integral of s^m is the function G_m."""
    total = mpf(0)
    for alpha, c_a in zip(a.exponents, a.coefficients, strict=True):
        for beta, c_b in zip(b.exponents, b.coefficients, strict=True):
            p = alpha + beta
            q = p + exponent
            pair_center = product_center(alpha, a.center, beta, b.center)
            center = product_center(p, pair_center, exponent, position)
            value = mp.exp(-alpha * beta / p * squared_distance(a.center, b.center))
            value *= mp.exp(-p * exponent / q * squared_distance(pair_center, position))
            directions = []
            for k in range(3):
                mean = [center[k], position[k] - center[k]]
                pair = shifted_product(mean, a.center[k], i[k], b.center[k], j[k])
                variance = [1 / (2 * q), -1 / (2 * q)]
                directions.append(mean_product(pair, [[mpf(1)]], variance, [mpf(0)], [mpf(0)]))
            t = q * squared_distance(center, position)
            if distance_power == 0:
                value *= (mp.pi / q) ** mpf(1.5) * mp.fprod(direction[0] for direction in directions)
            elif distance_power == -1:
                value *= 2 * mp.pi / q * integrate(directions, t, boys_values)
            else:
                assert distance_power == -2, f"no integrals for R^{distance_power}"
                value *= 2 * mp.pi ** mpf(1.5) / mp.sqrt(q) * integrate(directions, t, dawson_values)
            total += c_a * c_b * value
    return total


@lru_cache(maxsize=None)
def cartesian_repulsion(shells: tuple[Shell, Shell, Shell, Shell], powers: tuple[Powers, Powers, Powers, Powers]) -> mpf:
    """(ab|cd) for Cartesian components of four shells."""
    a, b, c, d = shells
    i, j, k, l = powers
    total = mpf(0)
    for alpha, c_a in zip(a.exponents, a.coefficients):
        for beta, c_b in zip(b.exponents, b.coefficients):
            p = alpha + beta
            center_p = product_center(alpha, a.center, beta, b.center)
            overlap_ab = mp.exp(-alpha * beta / p * squared_distance(a.center, b.center))
            for gamma, c_c in zip(c.exponents, c.coefficients):
                for delta, c_d in zip(d.exponents, d.coefficients):
                    q = gamma + delta
                    center_q = product_center(gamma, c.center, delta, d.center)
                    overlap_cd = mp.exp(-gamma * delta / q * squared_distance(c.center, d.center))
                    var1 = [1 / (2 * p), -q / (2 * p * (p + q))]
                    var2 = [1 / (2 * q), -p / (2 * q * (p + q))]
                    cov = [mpf(0), 1 / (2 * (p + q))]
                    directions = []
                    for x in range(3):
                        separation = center_p[x] - center_q[x]
                        mean1 = [center_p[x], -q / (p + q) * separation]
                        mean2 = [center_q[x], p / (p + q) * separation]
                        bra = shifted_product(mean1, a.center[x], i[x], b.center[x], j[x])
                        ket = shifted_product(mean2, c.center[x], k[x], d.center[x], l[x])
                        directions.append(mean_product(bra, ket, var1, var2, cov))
                    prefactor = 2 * mp.pi ** mpf(2.5) / (p * q * mp.sqrt(p + q)) * overlap_ab * overlap_cd
                    value = integrate(directions, p * q / (p + q) * squared_distance(center_p, center_q))
                    total += c_a * c_b * c_c * c_d * prefactor * value
    return total


def potential(a: Function, b: Function, charges: Sequence[tuple[float, Sequence[float]]]) -> mpf:
    """-sum_C Z_C <a| 1 / |r - C| |b> for `charges` given as (Z_C, position)."""
    total = mpf(0)
    for charge, position in charges:
        x, y, z = (mpf(x) for x in position)
        for i, c in a.terms:
            for j, d in b.terms:
                total -= mpf(charge) * c * d * cartesian_attraction(a.shell, i, b.shell, j, (x, y, z))
    return total


def gaussian_potential(
    a: Function, b: Function, terms: Sequence[tuple[int, float, float]], position: Sequence[float]
) -> mpf:
    """<a| sum_k c_k R^n_k exp(-zeta_k R^2) |b>, R = |r - position|, for `terms` given as (n_k, zeta_k, c_k),
    with n_k = -2, -1 or 0."""
    x, y, z = (mpf(x) for x in position)
    values = (
        mpf(coefficient) * c * d * cartesian_gaussian(a.shell, i, b.shell, j, n, mpf(exponent), (x, y, z))
        for n, exponent, coefficient in terms
        for i, c in a.terms
        for j, d in b.terms
    )
    return sum(values, mpf(0))


def repulsion(a: Function, b: Function, c: Function, d: Function) -> mpf:
    """(ab|cd) in chemists' notation."""
    shells = (a.shell, b.shell, c.shell, d.shell)
    values = (
        x * y * z * w * cartesian_repulsion(shells, (i, j, k, l))
        for i, x in a.terms
        for j, y in b.terms
        for k, z in c.terms
        for l, w in d.terms
    )
    return sum(values, mpf(0))
