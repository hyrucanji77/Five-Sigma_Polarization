"""Exact six-column closure test on the regular four-dimensional mesh.

The imposed flux is a two-form. In the order (01,02,03,12,13,23), its
self-dual and anti-self-dual bases are 01 +/- 23, 02 -/+ 13, 03 +/- 12.
All entries share a positive denominator for a positive weight ratio t.
Only the unaveraged quadratic boundary response under the stated partial
Legendre identification is tested. No individual masks are fitted to data.
"""
from itertools import combinations, permutations, product
from math import gcd
from pathlib import Path
import csv
import sympy as sp

t = sp.symbols("t")
PAIRS = list(combinations(range(4), 2))
SIGNS = list(product((-1, 1), repeat=4))
NPAIRS = 6


def mask_classes():
    # Permute the four axes and independently change their signs. Exchanging
    # the two material values maps t to 1/t and rescales the whole energy.
    orders = [[SIGNS.index(tuple(v[i] for i in p)) for v in SIGNS]
              for p in permutations(range(4))]
    actions = [[1 << (j ^ k) for j in order] for order in orders for k in range(16)]
    left = set(range(1 << 16))
    for m in range(9):
        for subset in combinations(range(16), m):
            key = sum(1 << i for i in subset)
            if key not in left:
                continue
            images = {sum(row[i] for i in subset) for row in actions}
            orbit = images | {65535 ^ k for k in images}
            assert orbit <= left
            left -= orbit
            yield subset, len(orbit)
    assert not left


def radial(v):
    # Drop the last radial column to fix the exact gauge.
    B = sp.zeros(6, 8)
    for i, sign in enumerate(v):
        for row, (j, k) in enumerate(PAIRS):
            B[row, 2*i + int(sign > 0)] = 2*sign*(v[k]*(j == i) - v[j]*(k == i))
    assert B * sp.ones(8, 1) == sp.zeros(6, 1)
    return B[:, :7]


def adjugate_solve(A, B):
    # Fraction-free elimination gives det(A) and adj(A) B^T. B has six rows.
    rows = [row + [v[i] for v in B] for i, row in enumerate(A)]
    previous = 1
    for k in range(7):
        pivot_row = rows[k]
        pivot = pivot_row[k]
        assert pivot > 0
        for i, row in enumerate(rows):
            if i == k:
                continue
            for j in range(k+1, 13):
                z = pivot*row[j] - row[k]*pivot_row[j]
                row[j], rem = divmod(z, previous)
                assert not rem
        previous = pivot
    return previous, [row[7:] for row in rows]


def int_rows(M):
    return [[int(e) for e in row] for row in M.tolist()]


def six_columns():
    blocks = [radial(v) for v in SIGNS]
    gram = [b.T*b for b in blocks]
    all_gram = sum(gram, sp.zeros(7))
    assert sum(blocks, sp.zeros(6, 7)) == sp.zeros(6, 7)
    # For H(t)=16 det(A) Q(t), the two terms in the Schur reduction have
    # degree at most 1+7 and 2+6. Use nine points and verify at a tenth.
    V = sp.Matrix(9, 9, lambda i, j: (i+1)**j).inv()
    W = sp.Matrix(6, 6, lambda i, j: sp.LeviCivita(*PAIRS[i], *PAIRS[j]))
    I = sp.eye(6)[:, :3]
    bases = [int_rows((I + sign*W*I).T) for sign in (1, -1)]
    assert (I.T * W * I).is_zero_matrix

    def get_coefficients(subset):
        active = sum((gram[i] for i in subset), sp.zeros(7))
        A0, A1 = int_rows(all_gram - active), int_rows(active)
        B = int_rows(sum((blocks[i] for i in subset), sp.zeros(6, 7)))
        values = []
        for r in range(1, 11):
            A = [[A0[i][j] + r*A1[i][j] for j in range(7)] for i in range(7)]
            det, Z = adjugate_solve(A, B)
            h = (16 + len(subset)*(r-1))*det
            H = [[(h if i == j else 0) - (r-1)**2*sum(B[i][k]*Z[k][j] for k in range(7))
                  for j in range(6)] for i in range(6)]
            assert all(H[i][j] == H[j][i] for i, j in PAIRS6)
            # Restrict 16 det(A) Q to the two unnormalized bases.
            data = []
            for basis in bases:
                for i, j in SYM3:
                    data.append(sum(u*v*H[a][b] for a, u in enumerate(basis[i]) if u
                                    for b, v in enumerate(basis[j]) if v))
            values.append(data)
        if all(sum(row[:3]) == sum(row[6:9]) for row in values):
            return None  # Degree <= 8, identically zero signed projection.
        coeff = (V * sp.Matrix(values[:9])).T
        assert all(e.is_Integer for e in coeff)
        rows = int_rows(coeff)
        assert [sum(v*10**k for k, v in enumerate(row)) for row in rows] == values[9]
        common = gcd(*(v for row in rows for v in row))
        return [sp.Poly.from_list([v//common for v in row[::-1]], gens=t, domain=sp.ZZ)
                for row in rows]

    return get_coefficients


PAIRS6 = list(combinations(range(6), 2))
SYM3 = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]


def invariants(entries):
    a, b, c, d, e, f = entries
    return (a+b+c, a*a+b*b+c*c+2*(d*d+e*e+f*f),
            a*b*c + 2*d*e*f - a*f*f - b*e*e - c*d*d)


def check_binary_closure(out=None):
    if not __debug__:
        raise RuntimeError("Enable assertions for the certificate checks.")
    matrix = six_columns()
    rows = []
    for subset, size in mask_classes():
        polys = matrix(subset)
        label = " ".join(map(str, subset))
        if polys is None:
            rows.append([label, size, 0, "", "", "", "", "", ""])
            continue
        a, b, c = invariants(polys[:6])
        h, j, k = invariants(polys[6:])
        signed = a - h
        assert not signed.is_zero
        square = b*h*h - j*a*a
        volume = c*h*h*h - k*a*a*a
        both = sp.gcd(square, volume)
        assert not both.is_zero
        remaining = both.primitive()[1]
        while True:
            divisor = sp.gcd(remaining, signed)
            if divisor.degree() == 0:
                break
            remaining = remaining.exquo(divisor)
        assert all(x > 0 for x in remaining.all_coeffs())
        roots = remaining.count_roots(0, sp.oo)
        assert roots == 0
        coeff = " ".join(str(x) for x in remaining.all_coeffs()[::-1])
        rows.append([label, size, 1, signed.degree(), both.degree(), remaining.degree(),
                     roots, coeff, " ".join(str(z) for z in signed.all_coeffs()[::-1])])
    signed_rows = [row for row in rows if row[2]]
    assert (len(rows), sum(r[1] for r in rows)) == (222, 65536)
    assert (len(signed_rows), sum(r[1] for r in signed_rows)) == (47, 26688)
    if out is not None:
        file = Path(out)
        file.parent.mkdir(exist_ok=True, parents=True)
        with file.open("w", encoding="utf-8", newline="") as fp:
            writer = csv.writer(fp, lineterminator="\n")
            writer.writerow(["selected", "class_size", "signed_active", "signed_degree",
                             "gcd_degree", "remaining_degree", "nonnegative_roots",
                             "remaining_coefficients_ascending", "signed_coefficients_ascending"])
            writer.writerows(rows)
    print("Raw binary response: 65536 assignments in 222 classes, 26688 in 47 signed classes.")
    print("All 47 exact common-root tests exclude nonzero signed response under optical closure.")
    return rows


def optical_example():
    S = (0,1,2,5)
    d = [radial(v) for v in SIGNS]
    weights = [1 + int(i in S) for i in range(16)]
    gram = sum((w*D.T*D for w,D in zip(weights,d)), sp.zeros(7))
    B = sum((w*D for w,D in zip(weights,d)), sp.zeros(6,7))
    Q = (sum(weights)*sp.eye(6) - B*gram.inv()*B.T)/16
    I = sp.eye(6)[:, :3]
    W = sp.Matrix(6, 6, lambda i,j: sp.LeviCivita(*PAIRS[i], *PAIRS[j]))
    P = I.row_join(W*I)
    T = P.T*Q*P
    assert (W*Q).trace()/6 == sp.Rational(7,5931770)
    A, N, C = T[:3,:3], T[:3,3:], T[3:,3:]
    inv = A.inv()
    K = (N.T*inv).row_join(C - N.T*inv*N).col_join((-inv).row_join(inv*N))
    assert K.trace()/6 == -sp.Rational(151583,30030563563)
    assert N.trace()/A.trace() == sp.Rational(168,174892153)
    U, V = [(I+j*W*I).T*Q*(I+j*W*I) for j in (1,-1)]
    gap = (U*U).trace()/U.trace()**2 - (V*V).trace()/V.trace()**2
    assert gap == sp.Rational(405376663363182921617534795,119187615746380287101630423782688)
    assert all(v.is_Integer for v in (189816640*T))
    assert (K - K.trace()*sp.eye(6)/6)**2 != (((K - K.trace()*sp.eye(6)/6)**2).trace()/6)*sp.eye(6)
    # For the conserved homogeneous assignment, the fixed reference is a0=1.
    K_flux = sp.zeros(3).row_join(C - N.T*inv*N).col_join((-A).row_join(sp.zeros(3)))
    assert K_flux.trace() == 0 and K_flux**2 != (K_flux**2).trace()*sp.eye(6)/6
    print("Four selected cells at ratio 2: raw trace/6 =", K.trace()/6,
          "closure would require", N.trace()/A.trace())
    return T, K, K_flux


def multilevel_test():
    V=sp.Matrix([2,-3,4,-2,5,-1,2,3,1,-3,2,3,-1,4,0,-2])
    V=V-sp.ones(16,1)*sum(V)/16
    m=sp.Matrix(SIGNS).T*V/16
    M=sp.Matrix(SIGNS).T*sp.diag(*V)*sp.Matrix(SIGNS)/16
    assert all(M[i,i]==0 for i in range(4))
    U=sp.eye(4)
    def wedge(u,v):
        return sp.Matrix([u[i]*v[j]-u[j]*v[i] for i,j in PAIRS])
    E=sp.Matrix.hstack(*[wedge(U[:,i],M[:,i]) for i in range(4)])
    F=sp.Matrix.hstack(*[wedge(U[:,i],m) for i in range(4)])
    W=sp.Matrix(6,6,lambda i,j: sp.LeviCivita(*PAIRS[i],*PAIRS[j]))
    assert E*sp.ones(4,1)==sp.zeros(6,1)
    assert (F.T*W*F).is_zero_matrix
    assert ((F*M).T*W*E).diagonal().is_zero_matrix
    for x in [sp.Rational(1,8),sp.Rational(-1,7)]:
        weights=[1+x*z for z in V]
        assert min(weights)>0
        D=[radial(v) for v in SIGNS]
        G=sum((w*d.T*d for w,d in zip(weights,D)),sp.zeros(7))/16
        H=sum((w*d for w,d in zip(weights,D)),sp.zeros(6,7))/16
        L=3*U-x*M+x*x*(m*m.T-4*sp.diag(*[v*v for v in m]))
        B=x*F-x*x*E*sp.diag(*m)
        Q=sp.eye(6)-x*x*E*E.T/4-B*L.inv()*B.T
        assert Q==sp.eye(6)-H*G.inv()*H.T
        R=max(weights)/min(weights)
        r=(sp.sqrt(R)-1)/(sp.sqrt(R)+1)
        assert 0<abs((W*Q).trace()/Q.trace())<2*r**5/(1+r**10)
    import math
    r=(math.sqrt(2)-1)/(math.sqrt(2)+1)
    req=math.tan(math.radians(.28)/2)**.2
    print("Regular multilevel reduction passed. Contrast 2 gives %.9f degrees. Required ratio %.9f."
          % (math.degrees(2*math.atan(r**5)),((1+req)/(1-req))**2))

def six_work(out):
    subset = {0,1,2,5}
    d = [radial(v) for v in SIGNS]
    weights = [1 + int(i in subset) for i in range(16)]
    gram = sum((w*D.T*D for w,D in zip(weights,d)), sp.zeros(7))
    B = sum((w*D for w,D in zip(weights,d)), sp.zeros(6,7))
    I = sp.eye(6)[:, :3]
    W = sp.Matrix(6,6,lambda i,j:sp.LeviCivita(*PAIRS[i],*PAIRS[j]))
    F = [sp.eye(6)-D*gram.inv()*B.T for D in d]
    assert sum((w*D.T*c for w,D,c in zip(weights,d,F)),sp.zeros(7,6)).is_zero_matrix
    rows = []
    for reflection in (1,-1):
        for i,(w,c) in enumerate(zip(weights,F)):
            pair = []
            for sign in (1,-1):
                U = I + sign*reflection*W*I
                V = c*U
                pair.append(w*(V.T*V).trace()/192)  # 16 cells, 2 copies, 3 inputs, 2 for squared length
            rows.append([reflection,i,sp.Rational(reflection*int(i in subset),w),*pair])
    a,b = [sum(row[j] for row in rows) for j in (3,4)]
    assert a==b==sp.Rational(43930919,35590620)
    for row in rows:
        row.extend([row[3]/a,row[4]/b])
    slope = sum(row[2]*(row[5]-row[6])/2 for row in rows)
    assert slope == sp.Rational(1908167289,521176214793260)
    print("Paired six-column work derivative per unit material contrast =",slope)
    with (out/"six_work_fractions.csv").open("w",encoding="utf-8",newline="") as fp:
        writer=csv.writer(fp,lineterminator="\n")
        writer.writerow(["orientation","cell","dlog_weight_d_delta","d_plus","d_minus","pi_plus","pi_minus"])
        writer.writerows(rows)



if __name__ == "__main__":
    from collections import Counter
    out = Path(__file__).resolve().parent/"results"
    rows = check_binary_closure(out/"binary_closure.csv")
    counts=Counter(row[5] for row in rows if row[2])
    assert counts == {4:5,5:4,6:12,7:21,8:5}
    print("Degrees of residual polynomials", sorted(counts.items()))
    T, K, K_flux = optical_example()
    with (out/"optical_mesh_columns.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f,lineterminator="\n")
        writer.writerow(["matrix", "column", "01", "02", "03", "23", "31", "12"])
        for name,M in [("Q",T),("K_direct",K),("K_conserved",K_flux)]:
            for i in range(6):
                writer.writerow([name,i+1,*M[:,i]])
    multilevel_test()
    six_work(out)
