"""Reproduce the reciprocal boundary solves in the cosmic birefringence paper.

Run with Python 3 and NumPy. No files, sky measurements or fitted constants are
inputs. The simplicial fixtures use the matrix and potential in Section 12.6
of Conservative Discrete Source-to-Readout Maps in Four Dimensions, V10.16.
The added Dirichlet and flux experiments test mathematical consequences of
explicit data. K_r below acts on Riemannian source two-forms.
"""
from itertools import combinations, product
from math import factorial, log

import numpy as np


TOL = 2e-11
AFFINE = np.array([[1, .15, -.08, .05], [0, .92, .12, -.07],
                   [0, 0, 1.08, .11], [0, 0, 0, .95]], dtype=float)
SIGNS = np.array(list(product((-1, 1), repeat=4)))
PAIRS = list(combinations(range(4), 2))
UNIT6 = np.eye(6)
F0 = UNIT6[0] + 2*UNIT6[5]  # dx1 wedge dx2 + 2 dx3 wedge dx4


def check(x, y, tol=TOL):
    np.testing.assert_allclose(x, y, rtol=tol, atol=tol)


def need(test, message):
    if not test:
        raise AssertionError(message)


def exterior(u, v):
    """Six coefficients of the exterior product of two one-forms."""
    return np.array([u[i]*v[j] - u[j]*v[i] for i, j in PAIRS])


def pairing():
    """Q takes the wedge of two 2-forms to the oriented coordinate volume."""
    Q = np.zeros((6, 6))
    for i, a in enumerate(PAIRS):
        for j, b in enumerate(PAIRS):
            p = a + b
            if len(set(p)) == 4:
                Q[i, j] = (-1)**sum(x > y for x, y in combinations(p, 2))
    return Q


Q = pairing()


def metric_mass(g):
    """Middle-form mass per coordinate volume in a given metric."""
    inv = np.linalg.inv(g)
    return np.sqrt(np.linalg.det(g)) * np.array([
        [np.linalg.det(inv[np.ix_(i, j)]) for j in PAIRS] for i in PAIRS
    ])


def complex_from_top(cells):
    """All orientations use increasing vertex labels."""
    faces = [sorted({s for cell in cells for s in combinations(cell, k)})
             for k in range(1, len(cells[0])+1)]
    cob = []
    for low, high in zip(faces, faces[1:]):
        pos = {f: i for i, f in enumerate(low)}
        D = np.zeros((len(high), len(low)), dtype=int)
        for i, f in enumerate(high):
            for j in range(len(f)):
                D[i, pos[f[:j]+f[j+1:]]] = (-1)**j
        cob.append(D)
    for a, b in zip(cob, cob[1:]):
        need(not np.any(b @ a), "Nonzero coboundary composition")
    ranks = [0] + [int(np.linalg.matrix_rank(m)) for m in cob] + [0]
    betti = tuple(len(f) - ranks[k] - ranks[k+1] for k, f in enumerate(faces))
    return faces, cob, betti


def mesh(A):
    pts = np.vstack([np.zeros(4)] + [s*A[:, j] for j in range(4) for s in (-1, 1)])
    facets = [tuple(1+2*j+int(s > 0) for j, s in enumerate(signs)) for signs in SIGNS]
    cells = [(0,)+face for face in facets]
    faces, D, betti = complex_from_top(cells)
    bd, Db, bd_betti = complex_from_top(facets)
    need(tuple(map(len, faces)) == (9, 32, 56, 48, 16), "Bad domain counts")
    need(tuple(map(len, bd)) == (8, 24, 32, 16), "Bad boundary counts")
    need(betti == (1, 0, 0, 0, 0) and bd_betti == (1, 0, 0, 1),
         "Unexpected Betti numbers")
    ids = [[faces[k].index(f) for f in s] for k, s in enumerate(bd)]
    for k, m in enumerate(Db):
        check(m, D[k][np.ix_(ids[k+1], ids[k])])
    return pts, faces, D, ids[1]


def assemble(pts, faces, D):
    """Compare exact Whitney two-form mass assembly with direct edge derivatives."""
    edges, triangles = faces[1:3]
    h_edge = np.zeros((len(edges), len(edges)))
    m_face = np.zeros((len(triangles), len(triangles)))
    derivatives = []
    total_volume = 0.
    for cell in faces[4]:
        X = pts[list(cell)]
        vol = abs(np.linalg.det(X[1:] - X[0])) / factorial(4)
        total_volume += vol
        # lambda_i(X_j)=delta_ij defines the five affine barycentric functions.
        grad = np.linalg.inv(np.column_stack((np.ones(5), X)))[1:].T
        dW = np.zeros((6, len(edges)))
        for i, j in combinations(range(5), 2):
            col = edges.index((cell[i], cell[j]))
            dW[:, col] = 2*exterior(grad[i], grad[j])
        h_edge += vol*dW.T @ dW
        derivatives.append(dW)
        # A Whitney triangle is linear in lambda, with these five coefficients.
        W = np.zeros((5, 6, 10))
        idx = []
        for t, (i, j, k) in enumerate(combinations(range(5), 3)):
            idx.append(triangles.index((cell[i], cell[j], cell[k])))
            for a, b, c in ((i, j, k), (j, k, i), (k, i, j)):
                W[a, :, t] = 2*exterior(grad[b], grad[c])
        moments = vol*(np.ones((5, 5))+np.eye(5))/30
        m_face[np.ix_(idx, idx)] += np.einsum("ab,aki,bkj->ij", moments, W, W)
    h_face = D[1].T @ m_face @ D[1]
    check(h_edge, h_face)
    need(np.linalg.eigvalsh(m_face)[0] > 0, "Indefinite Hodge mass")
    return h_edge, h_face, derivatives, total_volume


def solve(H, bd, trace):
    """Free the radial edges, imposing zero sum only to remove the vertex gauge."""
    rad = sorted(set(range(len(H))) - set(bd))
    R = H[np.ix_(rad, rad)]
    cross = H[np.ix_(rad, bd)]
    check(R @ np.ones(8), np.zeros(8))
    eig = np.linalg.eigvalsh(R)
    need(abs(eig[0]) < TOL and eig[1] > TOL, "Wrong radial nullity")
    aug = np.block([[R, np.ones((8, 1))], [np.ones((1, 8)), np.zeros((1, 1))]])
    rhs = np.vstack((-cross @ trace, np.zeros((1, trace.shape[1]))))
    sol = np.linalg.solve(aug, rhs)
    check(sol, np.zeros_like(sol))
    coeff = np.zeros((len(H), trace.shape[1]))
    coeff[bd] = trace
    coeff[rad] = sol[:-1]
    check((H @ coeff)[rad], np.zeros_like(sol[:-1]))
    # Compare with a Schur complement formed without a gauge multiplier.
    S = H[np.ix_(bd, bd)] - cross.T @ np.linalg.pinv(R, hermitian=True) @ cross
    check(trace.T @ S @ trace, coeff.T @ H @ coeff)
    return coeff, R, eig, S


def check_mesh(name, A):
    pts, faces, D, bd = mesh(A)
    H, H2, dW, volume = assemble(pts, faces, D)
    check(volume, 16*abs(np.linalg.det(A))/24)
    # The six columns are boundary integrals of (x^i dx^j - x^j dx^i)/2.
    # The seventh uses the explicit potential of the published fixture.
    bdy = []
    for idx in bd:
        i, j = faces[1][idx]
        x, y = pts[i], pts[j]
        m = (x+y)/2
        A0 = np.array([-m[1]/2, m[0]/2, -m[3], m[2]])
        bdy.append(np.r_[.5*exterior(x, y), A0 @ (y-x)])
    bdy = np.array(bdy)
    coeff, R, eig, S = solve(H, bd, bdy)
    coeff2, _, _, _ = solve(H2, bd, bdy)
    check(coeff2, coeff)
    if name == "unit":
        # Complete four-partite graph, two signed radial edges per axis.
        axes = np.repeat(np.arange(4), 2)
        graph = (axes[:, None] != axes[None, :]).astype(float)
        check(R, (2/3)*(6*np.eye(8) - graph))
        check(eig, [0]+[4]*4+[16/3]*3)
    targets = np.column_stack((UNIT6, F0))
    for M in dW:
        check(M @ coeff, targets)
    curv = D[1] @ coeff
    check(D[2] @ curv, np.zeros((48, 7)))
    for row, (i, j, k) in zip(curv, faces[2]):
        check(row, .5*exterior(pts[j]-pts[i], pts[k]-pts[i]) @ targets)
    energy = .5*(coeff[:, 6] @ H @ coeff[:, 6])
    check(energy, 2.5*volume)
    # The Hessian is pulled back by the boundary matrix, per coordinate volume.
    P = bdy[:, :6]
    reduced = P.T @ S @ P / volume
    check(reduced, UNIT6)
    K_r = np.linalg.solve(Q, reduced)
    check(K_r, Q)
    check(np.trace(K_r), 0.)
    check(K_r @ K_r, UNIT6)
    defect = np.linalg.norm(K_r @ K_r + UNIT6, "fro")
    check(defect, np.sqrt(24.))
    print(f"{name}: domain and boundary b2=0; gauge-fixed radial rank 7")
    print("  Radial Hessian eigenvalues", " ".join(f"{z:.9f}" for z in np.where(abs(eig)<TOL, 0, eig)))
    print(f"  Euclidean volume {volume:.10f}, integrated energy {energy:.10f}")
    print("  All six basis problems and the published potential recover the imposed curvatures")
    print(f"  Normalized Hessian I, K_r=star_E, trace zero, ||K_r^2+I||_F={defect:.10f}")


def check_conformal(name, A):
    # y uses unskewed coordinates; each boundary facet has one vanishing factor.
    def a(x):
        y = np.linalg.solve(A, x)
        return 1+np.prod(1-SIGNS @ y)**2

    def grad(x):
        return np.array([a(x+1j*1e-20*v).imag/1e-20 for v in np.eye(4)])

    for s in SIGNS:
        for weights in ([.25]*4, [.1, .2, .3, .4], [.5, .5, 0, 0], [0, 1, 0, 0]):
            x = A @ (s*weights)
            check(a(x), 1.)
            check(grad(x), np.zeros(4))
    for s in SIGNS:
        for t in (0., .1, .4, .9):
            x = A @ (s*t/4)
            mass = metric_mass(a(x)**2*np.eye(4))
            check(mass, UNIT6)
            check(.5*F0 @ mass @ F0, 2.5)
    centre = np.zeros(4)
    check(a(centre), 2.)
    p = [F0 @ Q @ F0 / c**4 for c in (1., a(centre))]
    check(p, [4., .25])
    print(f"{name}: boundary values and gradients agree on all 16 sampled facets")
    print("  Conformal coordinate energy density unchanged, F_star^2 P at center 4 and 1/4")


def transfer(r, chi, lam, steps=256):
    """Fourth-order Runge-Kutta integration of the two fundamental solutions."""
    def rhs(t, Y):
        w = chi(t)
        return np.array([[0., 1/w], [w*lam**2, 0.]]) @ Y

    h = r/steps
    T = np.eye(2)
    for i in range(steps):
        t = i*h
        a = rhs(t, T)
        b = rhs(t+h/2, T+h*a/2)
        c = rhs(t+h/2, T+h*b/2)
        d = rhs(t+h, T+h*c)
        T += (h/6)*(a+2*b+2*c+d)
    check(np.linalg.det(T), 1.)
    return T


def check_curl(name, chi, g0, gL, expected, lam=-1.):
    L = log(2.)
    T = transfer(L, chi, lam)
    need(T[1, 0] > 0, "Failed transfer positivity")
    start = np.array([(gL+T[1, 1]*g0)/T[1, 0], -g0])
    check((T @ start)[1], gL)
    r = np.linspace(0, L, 17)
    values = np.array([transfer(t, chi, lam) @ start for t in r])
    f, flux = values.T
    f_expected, fp = expected(r)
    check(f, f_expected)
    check(flux, chi(r)*fp)
    if name != "variable":
        k = abs(lam)
        closed = (g0*np.cosh(k*(L-r)) + gL*np.cosh(k*r))/(chi(0)*k*np.sinh(k*L))
        check(f, closed)
        drop = 2*lam*(f[0]*flux[0]-f[-1]*flux[-1])/chi(0)
        check(drop, -2*np.sign(lam)*((g0*g0+gL*gL)*np.cosh(k*L)+2*g0*gL)
              /(chi(0)**2*np.sinh(k*L)))
    q = 2*lam*f*flux  # chi a^4 F_star^2 P for a unit spatial eigenform
    need(np.all(lam*np.diff(q) > 0), "Weighted helicity failed monotonicity")
    print(f"curl {name}: g0={g0:g}, gL={gL:g}, recovered f(0)={start[0]:.9f}, f(L)={f[-1]:.9f}")


if __name__ == "__main__":
    print("Reciprocal boundary-value checks at chi=1 unless specified, tolerance 2e-11")
    for name, matrix in (("unit", np.eye(4)), ("affine", AFFINE)):
        check_mesh(name, matrix)
        check_conformal(name, matrix)
    check_curl("cosh", lambda r: 1., 0., .75, lambda r: (np.cosh(r), np.sinh(r)))
    check_curl("exp", lambda r: 1., -1., 2., lambda r: (np.exp(r), np.exp(r)))
    # With chi=exp(3r/2), f=exp(r/2) has derivative flux exp(2r)/2.
    check_curl("variable", lambda r: np.exp(1.5*r), -.5, 2.,
               lambda r: (np.exp(r/2), np.exp(r/2)/2))
    print("All reciprocal boundary-value checks passed.")
