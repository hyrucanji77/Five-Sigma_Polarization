"""Exact Taylor tests for the regular mesh with a continuous affine phase.

Run with Python and SymPy. The polynomial laws below test identities only.
The two routes use the centered four-coordinate system and the original
seven-coordinate elimination, respectively. No astronomical input is used.
"""
from itertools import combinations, product
import sympy as sp

R = range(4)
pairs = list(combinations(R, 2))
W = sp.Matrix(6, 6, lambda i, j: sp.LeviCivita(*pairs[i], *pairs[j]))
u, v, w, q, t = sp.symbols('u v w q t')
c0, d0 = (0, 1, 2, 3), (1, 2, 2, 3)


def delta(c, d):
    return sp.prod(d)*sp.Matrix([[1, x, y*y, x*y*y] for x, y in zip(c, d)]).det()


def coefficient(u, v, w, q):
    return (u*u-v)*(4*u*u*(u*u-v)*q - 8*u**3*v*w + 4*u*u*v**3
                      + 5*u*u*w*w - 2*u*v*v*w + v**4)/81


def centered(c, d):
    # Only d-degree eight and c-degree two are needed. Symmetric factors drop
    # out by alternation. The variable t here counts c-degree alone.
    m = sp.Matrix([y*(u+t*v*x+t*t*w*x*x) for x, y in zip(c, d)])
    M = sp.Matrix(4, 4, lambda i, j: 0 if i == j else d[i]*d[j]*(
        v+t*w*(c[i]+c[j])+t*t*q*(c[i]**2+c[i]*c[j]+c[j]**2)))
    H = M - m*m.T + 4*sp.diag(*[x*x for x in m])
    H2 = H*H
    total = 0
    for i, j in product(R, repeat=2):
        if i == j:
            continue
        a, b = [k for k in R if k not in (i, j)]
        sign = sp.LeviCivita(i, a, j, b)
        GG = sign*m[i]*m[j]*(M[a, i]*M[b, j]-M[b, i]*M[a, j])
        FG = sign*m[j]*(m[a]*M[b, j]-m[b]*M[a, j])
        total += -H[i, j]*GG/54 + H2[i, j]*FG/81
    return sp.expand(total).coeff(t, 2)/delta(c, d)


def direct(law, c, d, z, order=10):
    # law[k] multiplies the kth power of the increment in chi/chi_0.
    # Integrate the phase on each simplex, then solve in the original gauge.
    n = len(law)
    gram, load = [sp.zeros(7) for _ in law], [sp.zeros(6, 7) for _ in law]
    for sig in product((-1, 1), repeat=4):
        h = [1]+[0]*(n-1)
        for node in [z]+[x+s*y for x, y, s in zip(c, d, sig)]:
            for k in range(1, n):
                h[k] += node*h[k-1]
        D = sp.zeros(6, 8)
        for row, (i, j) in enumerate(pairs):
            D[row, 2*i+int(sig[i] > 0)] = 2*sig[i]*sig[j]
            D[row, 2*j+int(sig[j] > 0)] = -2*sig[i]*sig[j]
        D = D[:, :7]
        for k in range(n):
            weight = law[k]*h[k]/sp.binomial(k+4, 4)
            gram[k] += weight*(D.T*D)
            load[k] += weight*D
    X, theta, inv = [], [], gram[0].inv()
    for k in range(order+1):
        rhs = load[k].T if k < n else sp.zeros(7, 6)
        for j in range(1, min(n, k+1)):
            rhs -= gram[j]*X[k-j]
        X.append(inv*rhs)
        Q = -sum((load[j]*X[k-j] for j in range(min(n, k+1))), sp.zeros(6))
        theta.append(sp.trace(W*Q)/96)
    expected = coefficient(*[(law[k] if k < n else 0)/sp.binomial(k+4, 4)
                             for k in range(1, 5)])*delta(c, d)
    assert theta[:11] == [0]*10 + [expected]
    return theta[order]


if __name__ == '__main__':
    assert delta(c0, d0) == -540
    assert sp.expand(centered(c0, d0)-coefficient(u, v, w, q)) == 0
    print('Symbolic coefficient verified. Determinant factor =', delta(c0, d0))
    onset = direct([1, 1, sp.Rational(1, 2)], c0, d0, 1)
    assert onset == -sp.Rational(29, 91125000)
    print('Seven-coordinate solve for (1+phi^2)/2 at phi=1, orders 0 to 9 zero.')
    print('Coefficient of order 10 =', onset)
    for law in ([1, 0, 1], [1, 2, 3, 4, 5, 6], [1]+list(range(1, 11))):
        for c, d in ((c0, d0), ((-2, 6, 8, 0), (3, -1, 2, 4)), (c0, (1, 1, 1, 1))):
            a = direct(law, c, d, -3)
            assert direct(law, c, (-d[0], *d[1:]), 3) == -a
    print('18 further direct tests passed, including reflections and degeneracies.')
    half = sp.Rational(1, 2)
    values = []
    for z in range(7):
        # chi / chi_0 = 1 + phi^2. Here phi_0 = 0 and chi_0 = 1/2.
        values.append(half*direct([1, 0, 1], (half, -half, 0, 0),
                                  (half, half, half, 1), z, 12))
    # The coefficient is odd in z and has degree <=12, so 0, +/-1,...,+/-6 suffice.
    assert values == [sp.Rational(z, 104976000000) for z in range(7)]
    print('Scaled phase control, coefficient of order 11 in central derivative =', values[1])
