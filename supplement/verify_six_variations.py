"""Independent algebraic checks for Sections 8.9, 9.9 and Appendix F.

Run with Python 3.12 and SymPy 1.14. All examples are exact controls.
The script uses no sky angle and does not estimate a physical coupling.
"""
from itertools import combinations
from pathlib import Path
import csv
import sympy as s

I = s.eye(3)
O = s.zeros(3)
Id = s.eye(6)


def block(a, b, c, d):
    return a.row_join(b).col_join(c.row_join(d))


J = block(O, I, -I, O)
W = block(O, I, I, O)
N = block(O, I, O, O)
pairs = [(0, 1), (0, 2), (0, 3), (2, 3), (3, 1), (1, 2)]
triples = list(combinations(range(4), 3))


def sign(t):
    if len(set(t)) < len(t):
        return 0
    return (-1)**sum(a > b for j, a in enumerate(t) for b in t[j+1:])


def wedge(v):
    # Matrix of f -> v wedge f in the indicated, oriented bases.
    def entry(i, j):
        return sum(sign((k, *pairs[j])) * v[k] for k in range(4)
                   if tuple(sorted((k, *pairs[j]))) == triples[i])
    return s.Matrix(4, 6, entry)


def contract(L):
    out = s.zeros(4, 1)
    for k in range(4):
        for j, ab in enumerate(pairs):
            t = (k, *ab)
            if sign(t):
                out[k] += sign(t)*L[triples.index(tuple(sorted(t))), j]/3
    return out


def zero(M):
    return all(s.simplify(x) == 0 for x in M)


def two_leaf_slope(X0, X1, p0, p1):
    """Exact constant-Y, homogeneous, same six columns and fixed coordinates.

    The return value is a candidate. Independent leaves are needed to test
    global affine transfer. Use exact SymPy inputs, not rounded measurements.
    """
    left, right = s.Matrix(X0), s.Matrix(X1)
    if left.shape != (6, 6) or right.shape != (6, 6):
        raise ValueError("Both field matrices must be 6 by 6")
    if s.simplify(left.det()).is_zero is not False:
        raise ValueError("The reference field matrix must be invertible")
    dp = s.simplify(p1-p0)
    if dp.is_zero is not False:
        raise ValueError("Need demonstrably distinct signed source values")
    T = right*left.inv()
    slope = s.cancel(T[:3, 3:].trace()/(3*dp))
    if not zero(T-Id-slope*dp*N):
        raise ValueError("Full field transfer fails the constant-admittance test")
    return slope


def derivative_slope(X, R, dp):
    """Exact local fixed-admittance reconstruction with known nonzero dp.

    Rows of X use pairs, rows of R=-d(J f_i) use triples. Columns must be
    on-shell closed field variations in the same order. Columns of X and R
    are registered independently of a proposed coefficient.
    """
    X, R, dp = s.Matrix(X), s.Matrix(R), s.Matrix(dp)
    if X.shape != (6, 6) or R.shape != (4, 6) or dp.shape != (4, 1):
        raise ValueError("Expected X[6,6], R[4,6] and dp[4,1]")
    if s.simplify(X.det()).is_zero is not False:
        raise ValueError("Rank six must be established")
    i = next((n for n in range(4) if s.simplify(dp[n]).is_zero is False), None)
    if i is None:
        raise ValueError("A certified nonzero component of dp is required")
    L = R*X.inv()
    slope = s.cancel(contract(L)[i]/dp[i])
    if not zero(L-slope*wedge(dp)):
        raise ValueError("Three-form residuals do not vanish")
    return slope


def rejection_checks():
    dp = s.Matrix([1, 0, 0, 0])
    defect = s.zeros(4, 6)
    defect[0, 3] = 1
    # A traceless anisotropic perturbation keeps the apparent slope.
    bad = Id+N+block(O, s.diag(1, -1, 0), O, O)
    for fun, args in [
        (two_leaf_slope, (Id, bad, 0, 1)),
        (two_leaf_slope, (Id, Id, 3, 3)),
        (two_leaf_slope, (W+Id, Id, 0, 1)),
        (derivative_slope, (Id, wedge(dp)+defect, dp)),
        (derivative_slope, (Id, wedge(dp), 0*dp))]:
        try:
            fun(*args)
        except ValueError:
            continue
        raise AssertionError("Incompatible control passed")
    print("Rejected five singular, degenerate or incompatible inputs")



def jets():
    a = s.Matrix(s.symbols("a:4"))
    b = s.Matrix(s.symbols("b:4"))
    L = wedge(a)*J + wedge(b)
    assert contract(L) == b and -contract(L*J) == a
    # Eight independent observable coefficients in a 24-component map.
    design = L.reshape(24, 1).jacobian([*a, *b])
    assert design.rank() == 8
    # A scalar projection can miss a nonzero residual.
    defect = s.zeros(4, 6)
    defect[0, 3] = 1  # 012 lacks 3, while the field index is 23.
    assert contract(defect) == s.zeros(4, 1)
    assert not zero(defect-wedge(contract(defect))-wedge(-contract(defect*J))*J)
    assert s.simplify((wedge(a).T*wedge(a)).trace()-3*a.dot(a)) == 0
    print("First derivatives: exact contraction identities, rank 8/24, residual control passed")


def transport():
    t, xi = s.symbols("t xi", real=True)
    p = 4/(1+t)
    theta = xi*(p-4)
    # A single fixed nonsingular change of the six input directions.
    M = block(I, s.diag(1, -1, 2), O, I)*block(I, O, I, I)
    assert M.det() == 1
    X = (Id+theta*N)*M
    H = (J+theta*Id)*X
    dt = wedge(s.Matrix([1, 0, 0, 0]))
    assert zero(dt*X.diff(t)) and zero(dt*H.diff(t))
    R = -dt*(J*X).diff(t)
    L = R*X.inv()
    assert zero(L-theta.diff(t)*dt)
    assert s.simplify(contract(L)[0]/p.diff(t)-xi) == 0
    assert zero(H.subs(t, 0)-J*M)
    assert zero(X.subs(t, 0)-M)
    assert zero(X[3:, :]-M[3:, :])
    K = (H*X.inv()).applyfunc(s.cancel)
    assert zero(K-J-theta*Id)
    Tp = (X.subs(t, 1)*M.inv()).applyfunc(s.cancel)
    assert Tp.det() == 1
    assert zero(Tp-Id+2*xi*N)
    slope = Tp[:3, 3:].trace()/(3*(p.subs(t, 1)-p.subs(t, 0)))
    assert s.simplify(slope-xi) == 0
    assert two_leaf_slope(M,X.subs(t, 1),4,2) == xi
    assert derivative_slope(X.subs(t, 0),R.subs(t, 0),[-4,0,0,0]) == xi
    assert zero(Tp.T*W*Tp-W-block(O, O, O, -4*xi*I))
    assert (Tp.subs(xi, 1)-Id).rank() == 3
    # Literal source transport with varying w has an electric residual,
    # independent of the value of the signed coefficient.
    Xlift = block((1+t)*I, O, O, I)
    residual = dt*((J+theta*Id)*Xlift).diff(t)
    assert residual[:, :3].rank() == 3
    assert zero(residual[:, 3:].subs(xi, 0))
    # Variable admittance control: the two spatial rows must be conserved.
    Y = 1+t
    alpha = 2*t
    Xvar = block(I/Y, alpha*I/Y, O, I)
    assert zero(dt*Xvar.diff(t)) and zero(dt*((Y*J+alpha*Id)*Xvar).diff(t))
    rows = []
    for x in (0, 1):
        T = Tp.subs(xi, x)
        Kd = K.subs({t: 1, xi: x})-K.subs({t: 0, xi: x})
        assert Kd.trace()/(-12) == x
        rows.append((x, 4, 2, T.det(), T[:3, 3:].trace(), Kd.trace(),
                     slope.subs(xi, x), (T-Id).rank()))
    out = Path(__file__).resolve().parent/"results"
    out.mkdir(exist_ok=True)
    with (out/"six_variation_controls.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(("prescribed_slope", "p0", "p1", "det_T", "trace_EB",
                    "trace_change_K", "recovered_slope", "rank_T_minus_I"))
        w.writerows(rows)
    print("Homogeneous slab: (input, p0, p1, det T, tr EB, delta tr K, output, rank)")
    for row in rows:
        print(" ", row)
    print("Varying weight and admittance controls passed")


def curl():
    r, q = s.symbols("r q")
    P, Q, gamma, alpha = [s.Function(x)(r) for x in ("P", "Q", "gamma", "alpha")]
    f = s.Function("f")(r)
    dd = q**2*f-gamma*s.diff(f, r)
    for helicity in (-1, 0, 1):
        # Diagonalize R. The zero eigenvalue includes longitudinal mixing.
        for order in (0, 1, 2, 3):
            a = [s.Function(f"A{j}")(r) for j in range(1, order+2)]
            b = [s.Function(f"B{j}")(r) for j in range(order+1)]
            A = sum(u*q**(j+1) for j, u in enumerate(a))
            B = sum(u*q**j for j, u in enumerate(b))
            z = A*f+B*f.diff(r)
            expr = (P*z.diff(r)).diff(r)+(Q*q**2*helicity**2-alpha.diff(r)*q*helicity)*z
            expr = expr.subs(f.diff(r, 3), dd.diff(r)).subs(f.diff(r, 2), dd).expand()
            F = s.Poly(expr.coeff(f), q)
            V = s.Poly(expr.coeff(f.diff(r)), q)
            assert F.nth(0) == 0
            assert F.degree() == order+3 and V.degree() == order+2
            assert s.expand(F.LC()-(P+Q*helicity**2)*a[-1]) == 0
            assert s.expand(V.LC()-(P+Q*helicity**2)*b[-1]) == 0
            nodes = range(1, order+4)
            assert s.Matrix([[x**j for j in range(order+3)] for x in nodes]).det() != 0
    # Direct evaluation of the three harmonics in each of six controls.
    data = s.zeros(6)
    for j in range(3):
        for ell in (1, 2, 3):
            for col, g in enumerate((s.cosh(ell*r), s.sinh(ell*r)/ell)):
                assert s.simplify(g.diff(r, 2)-ell**2*g) == 0
                data[j, 3*col+j] += g.diff(r).subs(r, 0)
                data[3+j, 3*col+j] += ell*g.subs(r, 0)
    assert abs(data.det()) == 5832 and data.rank() == 6
    print("Curl controls: source rank 6, absolute determinant 5832")
    print("Polynomial orders 0 to 3: leading coefficients verified on all three eigenspaces")


def force_and_graph():
    t, xi, Y = s.symbols("t xi Y", positive=True)
    v = s.Matrix(s.symbols("v:6"))
    p = 4/(1+t)
    Jt = block(O, I/(1+t), -(1+t)*I, O)
    assert zero(Jt*Jt+Id)
    density = -(Y/2)*(v.T*W*(Jt+xi*p*Id)*v)[0]
    D = s.hessian(-density.diff(t), v)
    out = []
    for i in range(3):
        for sign_value in (1, -1):
            u = (Id[:, i]+sign_value*Id[:, 3+i])/s.sqrt(2)
            out.append((u.T*D*u)[0])
    six = sum(out[i]-out[i+1] for i in (0, 2, 4))
    assert s.simplify(six-(W*D).trace()) == 0
    assert s.simplify(six/(6*Y*p.diff(t))-xi) == 0
    # Same-field derivative has the extra rank-one term, generically.
    pp = (v.T*W*v)[0]
    H = J*v+pp*v
    assert zero(H.jacobian(v)-J-pp*Id-2*v*v.T*W)
    assert (2*v*v.T*W).subs(dict(zip(v, [1, 0, 0, 2, 0, 0]))).rank() == 1
    # Projected Hessian symmetry on the three-dimensional +i eigenspace.
    coeffs = s.Matrix(s.symbols("c:3"))
    residuals = s.Matrix.vstack(*[coeffs[i]*I[:, j]-coeffs[j]*I[:, i]
                                  for i, j in combinations(range(3), 2)])
    assert residuals.jacobian(coeffs).rank() == 3
    print("Mixed force: six directional derivatives recover the symbolic input slope")
    print("Same-field graph: projected symmetry rank 3, nonlinear extra term verified")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable Python assertions")
    jets()
    rejection_checks()
    transport()
    curl()
    force_and_graph()
    print("All checks passed. The controls do not assign a physical nonzero coupling.")

