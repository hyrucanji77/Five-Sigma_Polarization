"""Deterministic checks for the constitutive reduction of cosmic birefringence.

Run with Python 3 and NumPy. The script prints a report and reads no files.
The fixtures test identities and conditional predictions. A final conversion uses the printed angle summary. No catalogue rows are used.
Use ordered exterior bases and the orientation (normal, x, y, u).
"""
from fractions import Fraction
from itertools import combinations
from math import log, pi

import numpy as np

TOL = 2e-11
FSTAR = 1.25  # Non-unit scale checks both normalization powers.


def check(got, expected, atol=TOL):
    np.testing.assert_allclose(got, expected, rtol=TOL, atol=atol)


def basis(n, k):
    return list(combinations(range(n), k))


def wedge(a, b, n, p, q):
    """Exterior product on an oriented n-chart in lexicographic order."""
    out_basis = basis(n, p + q)
    out = np.zeros(len(out_basis), dtype=np.result_type(a, b, float))
    for x, I in zip(a, basis(n, p)):
        for y, J in zip(b, basis(n, q)):
            if set(I).isdisjoint(J):
                swaps = sum(i > j for i in I for j in J)
                out[out_basis.index(tuple(sorted(I + J)))] += (-1)**swaps * x * y
    return out


def hodge(g, k):
    """Solve W * = sqrt(|det g|) G_k using the exterior Gram matrix G_k."""
    n = len(g)
    I = basis(n, k)
    inv = np.linalg.inv(g)
    gram = np.array([[np.linalg.det(inv[np.ix_(a, b)]) for b in I] for a in I])
    e = np.eye(len(I))
    W = np.array([[wedge(a, b, n, k, n - k)[0] for b in e] for a in e])
    return np.linalg.solve(W, np.sqrt(abs(np.linalg.det(g))) * gram)


def exterior_derivative(form, point, degree):
    """Differentiate analytic component functions by the complex-step method."""
    n = len(point)
    h = 1e-20
    return sum(wedge(dx, np.imag(form(*(point + 1j*h*dx))) / h, n, 1, degree)
               for dx in np.eye(n))


def top(F):
    return wedge(F, F, 4, 2, 2)[0]


I6 = np.eye(6)
STAR_E = hodge(np.eye(4), 2)
STAR_L = hodge(np.diag([-1., 1., 1., 1.]), 2)
STAR_3 = hodge(np.eye(3), 2)


def check_optics():
    # Also check a chart where the metric has off-diagonal terms.
    shear = np.array([[1., .2, 0., .1], [0., 1., .3, 0.],
                      [0., 0., 1., .25], [0., 0., 0., 1.]])
    for sign in [+1, -1]:
        g = np.diag([sign, 1., 1., 1.])
        for M in [np.eye(4), shear]:
            S = hodge(M.T @ g @ M, 2)
            check(S @ S, sign * I6)
            check(np.trace(S), 0.)
    print("Two-form Hodge stars in orthonormal and sheared charts")
    print("  Euclidean square +I, Lorentzian square -I, both traces zero")

    theta0, xi = 0.375, -0.625

    def p(x, y):
        F = x*I6[0] + y*I6[5]
        return top(F) / FSTAR**2

    def trace_K(x, y):
        K = STAR_L + (theta0 + xi*p(x, y))*I6
        check(p(x, y), 2*x*y/FSTAR**2)
        check(np.trace(K)/6, theta0 + xi*p(x, y))
        return np.trace(K)

    a, b = (1., -.25), (-.75, 2.)
    secant = (trace_K(*b)-trace_K(*a)) / (6*(p(*b)-p(*a)))
    # Symmetric mixed difference is exact for the bilinear fixture.
    x, y, h, k = .25, -.5, .125, .25
    mixed = sum(i*j*trace_K(x+i*h, y+j*k) for i in (-1, 1)
                for j in (-1, 1)) / (4*h*k)
    recovered = FSTAR**2 * mixed / 12
    check(secant, xi)
    check(recovered, xi)
    print(f"  xi input {xi:g}, trace secant {secant:g}, mixed derivative {recovered:g}")


def check_boundary():
    # F = dr wedge e + B, with B = star_3 b. Include sharp and zero cases.
    rng = np.random.default_rng(2601)
    b0 = np.array([1., 2., -1.])
    cases = [(b0, b0), (-b0, b0), (np.zeros(3), b0), (b0, np.zeros(3)),
             (np.array([2., -1., 0.]), b0)]
    cases += [(rng.normal(size=3), rng.normal(size=3)) for _ in range(128)]
    for i, (J, b) in enumerate(cases):
        chi, alpha_A = rng.uniform(.25, 3.), (-1)**i * rng.uniform(.1, 2.)
        e = np.linalg.solve(chi*np.eye(3), -alpha_A*J)
        F = np.r_[e, STAR_3 @ b]
        P = top(F)/FSTAR**2
        L = -alpha_A*(e @ J)
        check(chi*e + alpha_A*J, np.zeros(3))
        check(P, -2*alpha_A*(J @ b)/(chi*FSTAR**2))
        check(L, chi*(e @ e))
        bound = 4*L*(b @ b)/(chi*FSTAR**4)
        if P**2 > bound + TOL*max(1., bound):
            raise AssertionError("Boundary bound violated")
        if i < 4:
            check(P**2, bound)
        if i == 4:
            check(P, 0.)
    print(f"Boundary relation, sign, energy and squared bound verified on {len(cases)} cases")
    print("  Parallel and antiparallel saturation, zero and perpendicular controls passed")


def alpha(x, y, u):
    return np.array([np.cos(u), np.sin(u), 0.])


def dalpha(u):
    # In the three-dimensional basis (dx dy, dx du, dy du).
    return np.array([0., np.sin(u), -np.cos(u)])


def check_product(name, f, fp, target):
    """Integrate on [0, log(2)] x T^3, with each period equal to 2 pi."""
    end = log(2.)
    volume = (2*pi)**3
    angles = np.arange(8)*2*pi/8
    for u in angles:
        da = exterior_derivative(alpha, np.array([0., 0., u]), 1)
        check(da, dalpha(u))
        check(STAR_3 @ da, -alpha(0., 0., u))

    def potential(r, x, y, u):
        return np.r_[0., f(r)*alpha(x, y, u)]

    def field(r, x, y, u):
        return np.r_[fp(r)*alpha(x, y, u), f(r)*dalpha(u)]

    def dual(*point):
        return STAR_E @ field(*point)

    def helicity(r):
        # The integrands are independent of x and y. Periodic quadrature in u
        # integrates these low Fourier modes exactly up to roundoff.
        return volume*np.mean([wedge(potential(r, 0., 0., u)[1:],
                                     field(r, 0., 0., u)[3:], 3, 1, 2)[0]
                               for u in angles])

    def flux(r):
        return volume*np.mean([top(field(r, 0., 0., u)) for u in angles])

    for r in np.linspace(0., end, 7):
        for u in angles:
            point = np.array([r, .37, -.19, u])
            F = field(*point)
            check(exterior_derivative(potential, point, 1), F)
            check(exterior_derivative(field, point, 2), np.zeros(4))
            check(exterior_derivative(dual, point, 2), np.zeros(4))
            check(top(F)/FSTAR**2, -2*f(r)*fp(r)/FSTAR**2)
        check(helicity(r)/volume, -f(r)**2)
        h = 1e-20
        check(np.imag(helicity(r+1j*h))/h, flux(r))
    nodes, weights = np.polynomial.legendre.leggauss(12)
    integral = end/2 * sum(w*flux(end*(1+t)/2) for t, w in zip(nodes, weights))
    check(integral, helicity(end)-helicity(0.))
    p0, pm, p1 = [flux(r)/(volume*FSTAR**2) for r in [0., end/2, end]]
    contrast = (pm-p0)/(p1-p0)
    check(contrast, float(target))
    print(f"Torus {name} profile, dF = d(star F) = 0 and integrated helicity checked")
    print(f"  [H(log 2)-H(0)]/Vol(T^3) = {integral/volume:.12g}")
    print(f"  Normalized midpoint contrast = {contrast:.12g} ({target})")


def check_conformal():
    # An exact local closed fixture: F_01 = C/chi(r), F_23 = 1.
    # star on 2-forms is unchanged under G = a(r)^2 I in dimension four.
    C = -.75

    def chi(r):
        return 1. + r*r

    def field(r, x, y, u):
        return C/chi(r)*I6[0]+I6[5]

    def excitation(r, x, y, u):
        return chi(r)*STAR_E @ field(r, x, y, u)

    for r in [0., .125, .5, 1.]:
        a = 1./(1.+r)
        G = a*a*np.eye(4)
        check(hodge(G, 2), STAR_E)
        point = np.array([r, 0., 0., 0.])
        check(exterior_derivative(field, point, 2), np.zeros(4))
        check(exterior_derivative(excitation, point, 2), np.zeros(4))
        P = top(field(*point))/(FSTAR**2*np.sqrt(np.linalg.det(G)))
        check(P, 2*C/(FSTAR**2*chi(r)*a**4))

    # Distinct illustrative subcase: constant chi=1 and a(z)=1/(1+z).
    def q(z):
        return (1+z)**4

    ratio = (q(0)-q(Fraction(1, 2)))/(q(0)-q(Fraction(1100)))
    check(float(ratio), 2.764675081048316e-12, atol=1e-25)
    print("Conformal two-form star and q = 1/(chi a^4) verified")
    print(f"  [1-(1+0.5)^4]/[1-(1+1100)^4] = {ratio} = {float(ratio):.15g}")

    # Exact arithmetic. det[1, q, angle] removes a common offset and amplitude.
    Q = [q(z) for z in (Fraction(1, 4), Fraction(1, 2), Fraction(1))]
    angle = [Fraction(1, 3) + Fraction(1, 16)*(1-qi) for qi in Q]

    def determinant(y):
        return (Q[1]-Q[0])*(y[2]-y[0]) - (Q[2]-Q[0])*(y[1]-y[0])

    shifted = [a + Fraction(2, 3) for a in angle]
    drift = shifted.copy()
    drift[2] += Fraction(1, 8)
    if determinant(angle) or determinant(shifted) or determinant(drift) != (Q[1]-Q[0])/8:
        raise AssertionError("Three-bin determinant check failed")
    print(f"  Three-bin determinant 0, with common shift 0, with final-bin drift {determinant(drift)}")


def check_registration_and_trace():
    """Check measured-angle unit conversion and alternatives to a redshift assignment."""
    angle_and_width = np.array([0.2801, 0.0566])
    trace_and_width = 12 * np.deg2rad(angle_and_width)
    check(np.round(trace_and_width, 5), [0.05866, 0.01185])
    x = np.linspace(0, 1, 257)
    profile = x + x*x*(1-x)**2
    deriv = 1 + 2*x*(1-x)*(1-2*x)
    check(profile[[0, 128, -1]], [0, 9/16, 1])
    check(deriv[[0, -1]], [1, 1])
    if np.any(deriv < 0.5) or np.any(np.diff(profile) <= 0):
        raise AssertionError("Invalid redshift assignment")
    print("Monotone registration controls agree at endpoints and differ at the midpoint")
    print(f"Conditional trace difference {trace_and_width[0]:.5f} +/- {trace_and_width[1]:.5f}")


if __name__ == "__main__":
    print("Constitutive closure checks (synthetic fixtures and angle conversion)")
    print(f"F_star = {FSTAR}, default absolute and relative tolerance {TOL:g}")
    check_optics()
    check_boundary()
    check_product("cosh(r)", np.cosh, np.sinh, Fraction(2, 5))
    check_product("exp(r)", np.exp, np.exp, Fraction(1, 3))
    check_conformal()
    check_registration_and_trace()
    print("All constitutive checks passed.")
