"""Independent algebra checks for the local electromagnetic readout.

Use Python 3 and NumPy. The tests use synthetic inputs only and read no files.
Conventions in the ordered (E,B) frame are
    W(E,B) = (B,E),  J(E,B) = (B,-E),  WJ = diag(-I,I).
A and B in check_factorization are the two physical derivative blocks.
No coefficient in these tests is inferred from a cosmological measurement.
"""
import numpy as np

TOL = 2e-11
EYE = np.eye(3)
ZERO = np.zeros((3, 3))
I = np.eye(6)
W = np.block([[ZERO, EYE], [EYE, ZERO]])
J = np.block([[ZERO, EYE], [-EYE, ZERO]])


def check(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=TOL, atol=TOL)


def rank(matrix):
    return int(np.count_nonzero(np.linalg.svd(matrix, compute_uv=False) > TOL))


def inertia(matrix):
    check(matrix.T, matrix)
    eig = np.linalg.eigvalsh(matrix)
    npos = np.count_nonzero(eig > TOL)
    nneg = np.count_nonzero(eig < -TOL)
    return int(npos), int(nneg), int(eig.size - npos - nneg)


def require(test, message):
    if not test:
        raise AssertionError(message)


def factor(A, B, Y):
    """Construct a normalized extension only when ker A is in ker B."""
    Aplus = np.linalg.pinv(A, rcond=TOL)
    invisible = np.eye(A.shape[1]) - Aplus @ A
    if np.linalg.norm(B @ invisible) > TOL:
        raise ValueError("No common local field-to-excitation map")
    return B @ Aplus / Y, I - A @ Aplus


def check_factorization():
    # Redundant probes test consistency beyond merely fitting a square matrix.
    rng = np.random.default_rng(42026)
    Y = 1.75
    # No response ansatz is imposed for the unrestricted factorization.
    K = rng.normal(size=(6, 6))
    A = np.hstack([I, rng.normal(size=(6, 4))])
    B = Y * K @ A
    K_full, missing = factor(A, B, Y)
    check(rank(A), 6)
    check(missing, np.zeros((6, 6)))
    check(K_full, K)
    # A second right inverse, independent of the Moore-Penrose choice.
    R = np.vstack([I, np.zeros((4, 6))])
    check(A @ R, I)
    check(B @ R / Y, K_full)
    # Hide two field directions while preserving the kernel condition.
    A = A.copy()
    A[4:] = 0.
    B = Y * K @ A
    K_min, missing = factor(A, B, Y)
    check(rank(A), 4)
    check(rank(missing), 2)
    check(missing @ A, np.zeros_like(A))
    check(Y * K_min @ A, B)
    # Multiple extensions have the same action on all accessible probes.
    other = K_min + 2.5 * missing
    check(Y * other @ A, B)
    check(np.trace(other) - np.trace(K_min), 5.)
    # An excitation response on a variation with zero field cannot factor.
    bad = B.copy()
    bad[0, 4] += 1.
    check(A[:, 4], np.zeros(6))
    check(bad[:, 4], I[:, 0])
    try:
        factor(A, bad, Y)
    except ValueError:
        pass
    else:
        raise AssertionError("Incompatible kernel went undetected")
    print("Physical derivative blocks: ranks 6 and 4 verified")
    print("  Distinct rank-4 extensions differ in trace by 5")
    print("  Nonzero response on a zero-field direction correctly rejected")


def project(a, b):
    """Recover unnormalized coefficients in b = Y J a + alpha a."""
    norm_sq = a @ a
    if norm_sq <= TOL:
        raise ValueError("Zero field direction")
    Y = (J @ a) @ b / norm_sq
    alpha = a @ b / norm_sq
    return Y, alpha, b - Y * J @ a - alpha * a


def check_calibration():
    rng = np.random.default_rng(324)
    A = rng.normal(size=(6, 9))
    Y = 1.75
    xi = -0.625
    p = np.array([-.25, .5, 1.25])
    # Compare opposite signed profiles in a fixed detector frame.
    measured = []
    for source in p:
        theta = xi * source
        B = Y * (J + theta * I) @ A
        alternative = Y * (J - theta * I) @ A
        L = np.vstack([A, B])
        L_alt = np.vstack([A, alternative])
        check(L.T @ L, L_alt.T @ L_alt)
        check(L.T @ L, (1. + Y**2 * (1. + theta**2)) * A.T @ A)
        check((A.T @ B + B.T @ A) / 2., Y * theta * A.T @ A)
        for a, b in zip(A.T, B.T):
            y, alpha, residual = project(a, b)
            check(y, Y)
            check(alpha, Y * theta)
            check(residual, np.zeros(6))
        measured.append(alpha / y)
    check(np.diff(measured) / np.diff(p), xi * np.ones(2))
    # A plane residual is needed even when the projected values match.
    a = I[:, 0]
    b = Y * (J @ a + xi * a) + I[:, 2]
    y, alpha, residual = project(a, b)
    check([y, alpha / y], [Y, xi])
    check(residual, I[:, 2])
    print("Single-probe projection: 27 fixtures and an off-plane control")
    print(f"  Synthetic admittance {Y:g}, synthetic slope {xi:g}")
    print("  L^T L is unchanged by sign reversal, mixed Gram matrix changes sign")


def check_waves():
    """Build the polarization constraints with no ansatz for the 36 entries."""
    constraints = []
    for n in np.vstack([EYE, -EYE]):
        # k wedge h = 0 means h_B = R_n h_E in this chart.
        R = np.cross(n, EYE).T
        for e in EYE:
            if n @ e:
                continue
            f = np.r_[e, np.cross(n, e)]
            # Build columns for each elementary input K directly.
            equations = []
            for element in np.eye(36):
                h = element.reshape(6, 6) @ f
                equations.append(h[3:] - R @ h[:3])
            constraints.append(np.column_stack(equations))
    M = np.vstack(constraints)
    require(M.shape == (36, 36), "Expected twelve three-component tests")
    check(rank(M), 34)
    expected = np.stack([I.ravel(), J.ravel()]) / np.sqrt(6.)
    _, _, basis = np.linalg.svd(M)
    check(basis[-2:].T @ basis[-2:], expected.T @ expected)
    for y in (-2., 0., 1.75):
        for alpha in (0., -.625, .4):
            check(M @ (y * J + alpha * I).ravel(), np.zeros(36))
    # The wave condition itself does not fix the sign or exclude y = 0.
    print("Six signed axial directions, two transverse polarizations each")
    print("  36 x 36 wave-constraint matrix: rank 34, kernel span{I, J}")
    print("  Positive, negative and zero star coefficients all satisfy the inclusion")


def check_elimination():
    check(W @ J, np.diag([-1.] * 3 + [1.] * 3))
    check(J.T, -J)
    check(J @ J, -I)
    rng = np.random.default_rng(180521)
    for delta_y, delta_alpha in [(1., 0.), (0., -.5), (.75, -1.), (-1., 2.)]:
        target = W @ (delta_y * J + delta_alpha * I)
        rho = np.hypot(delta_y, delta_alpha)
        check(target @ target, rho**2 * I)
        check(np.linalg.eigvalsh(target), rho * np.array([-1.] * 3 + [1.] * 3))
        require(inertia(target) == (3, 3, 0), "Nontrivial shift must be indefinite")
        check(rank(target), 6)
        # Sharpness: an indefinite hidden Hessian with inertia (3,3,0)
        # can realize this target. This is a witness, not a model fit.
        D = -target / rho**2
        C = I.copy()
        check(-C.T @ np.linalg.solve(D, C), target)
        require(inertia(D) == (3, 3, 0), "Incorrect indefinite witness")
    # Build both definite signs, and a rank-deficient mixing control.
    for m in (1, 5, 6, 9):
        T = rng.normal(size=(m, m))
        D = T.T @ T + np.eye(m)
        C = rng.normal(size=(m, 6))
        for sign in (-1., 1.):
            Q = -C.T @ np.linalg.solve(sign * D, C)
            check(rank(Q), rank(C))
            pos, neg, _ = inertia(Q)
            require((pos if sign > 0 else neg) == 0, "Wrong semidefinite sign")
            require(pos + neg > 0, "Nonzero coupling must change the Hessian")
            check(-np.zeros_like(C).T @ np.linalg.solve(sign * D, C), np.zeros((6, 6)))
    # Sufficient rank alone does not suffice when the hidden inertia is wrong.
    D = np.diag([1., 1., 1., 1., -1., -1.])
    C = np.eye(6)
    wrong_inertia = -C.T @ np.linalg.solve(D, C)
    check(rank(wrong_inertia), 6)
    require(inertia(wrong_inertia) == (2, 4, 0), "Incorrect inertia control")
    print("Stationary elimination: all nonzero metric/identity shifts have inertia (3,3,0)")
    print("  Both definite signs, insufficient rank and full-rank wrong inertia checked")
    print("  An indefinite six-direction witness realizes each of four target shifts")


def check_optical_cone():
    """Check both signs of definite stationary elimination and its sharp bound."""
    rng = np.random.default_rng(31052026)
    ntests = 0
    # Reference admittance has no role in the arbitrary scale chosen for a test.
    for sign in (-1., 1.):  # sign of the hidden block
        for _ in range(256):
            Y0 = rng.uniform(.25, 2.)
            p, q = -sign * Y0 * rng.uniform(.0001, .95, size=2)
            da = rng.uniform(-1., 1.) * np.sqrt(p*q)
            X = np.array([[p, da], [da, q]])
            C = np.kron(np.linalg.cholesky(-sign*X).T, EYE)
            correction = -sign*C.T@C
            check(correction, np.kron(X, EYE))
            K = Y0*J + W@correction
            eps, m = Y0-p, Y0+q
            r, Y1 = np.sqrt(m/eps), np.sqrt(m*eps)
            s = da/Y1
            check((K-da*I)@(K-da*I), -Y1**2*I)
            check(p*q, .25*(m-eps)**2 - (Y0-.5*(m+eps))**2)
            require(sign*(1-r) >= -TOL, "Wrong speed branch")
            require(abs(r-1/r) >= 2*abs(s)-TOL, "Speed-shift bound")
            require(abs(r-1) >= 1+abs(s)-np.hypot(1, s)-TOL, "Endpoint bound")
            # Independent principal-wave equation at the shifted speed.
            n = rng.normal(size=3)
            n /= np.linalg.norm(n)
            e = np.cross(n, rng.normal(size=3))
            h, b = np.split(K @ np.r_[e, np.cross(n,e)/r], 2)
            check(b, np.cross(n,h)/r)
            ntests += 1
        for s in (-1., -np.deg2rad(.28), 0., .10, 1.):
            # Both endpoints may saturate with opposite signs of the trace.
            Y1 = 1.
            r = np.hypot(1,s) - sign*abs(s)
            eps, m = Y1/r, Y1*r
            Y0 = .5*(eps+m)
            X = np.array([[Y0-eps, s*Y1],[s*Y1, m-Y0]])
            check(np.linalg.det(X), 0.)
            require(np.min(np.linalg.eigvalsh(-sign*X)) >= -TOL, "Semidefinite sign")
            check(abs(r-1/r)/2, abs(s))
            if sign > 0:
                check(abs(r-1), 1+abs(s)-np.hypot(1,s))
    print(f"Isotropic elimination: {ntests} wave and speed checks plus 10 equality cases")
    beta = np.deg2rad(.28)
    lower = 1+beta-np.hypot(1,beta)
    check(2*beta, .009773843811168246)
    check(lower, .004874980974021392)
    require(lower < beta, "First-order approximation must not replace exact bound")
    print(f"0.28 deg: endpoint contrast {2*beta:.10f}, exact lower bound {100*lower:.7f}%")
    # Exact anisotropic counterexample for waves along either axis orientation.
    n = np.array([1.,-2.,2.])/3
    t = .27
    C = np.sqrt(t)*np.r_[n,n][None,:]
    delta = -W@C.T@C
    check(np.trace(delta)/6, -t/3)
    for e in [np.cross(n,u) for u in EYE]:
        for sign in (-1.,1.):
            f = np.r_[e,sign*np.cross(n,e)]
            check(delta@f, np.zeros(6))
    print("Anisotropic rank-one example leaves the selected sightline unchanged")


if __name__ == "__main__":
    print("Local response checks (synthetic data only)")
    check_factorization()
    check_calibration()
    check_waves()
    check_elimination()
    check_optical_cone()
    print("All local response checks passed.")
