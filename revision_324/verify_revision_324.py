"""Checks added for What Does a Five-Sigma Polarization Rotation Identify? v3.24.

Run with Python 3.12 and SymPy 1.14. Writes profile_radio.csv beside this file.
The ratios use fixed inputs from the 47-program verification bundle. The
symbolic checks rebuild the radial system and simplex moments from the text.
"""
import csv
from decimal import Decimal as D, localcontext
from itertools import permutations, product
from math import factorial, prod
from pathlib import Path
import sympy as sp

if not __debug__:
    raise RuntimeError("Run with assertions enabled.")


def radio():
    c, sc, example = map(D, ('0.277', '0.057', '0.28'))
    radio_inputs = [
        ('POSSUM', '0.48', '0.35', '0.30', '1.563'),
        ('SPICE-RACS equal', '-0.15', '0.20', '0', '0.161'),
        ('SPICE-RACS weighted', '0.09', '0.16', '0', '0.639'),
    ]
    planes = [D('0.5'), D(1), D(3)]
    def response(z):
        return ((1+z)**4-1) / (1101**4-1)
    cap = response(planes[-1])
    print("Section 5. Example beta(1100)=0.28 deg, fixed conversion and weight.")
    for z in planes:
        f = response(z)
        print(f"z={str(z):>3} f={f:.12e} beta_deg={f*example:.12e}")
    assert f"{response(D(1))*example:.4e}" == '2.8582e-12'
    assert f"{cap*example:.4e}" == '4.8590e-11'
    print("Profile likelihood with free amplitude, c=0.277 +/- 0.057 deg.")
    rows, changes = [], []
    for name, r, sr, tau, reported in radio_inputs:
        r, sr, tau = map(D, (r, sr, tau))
        u2 = sr**2 + tau**2

        def fit(f):
            variance = u2+f**2*sc**2
            residual = (r-f*c)/variance.sqrt()
            q = (r-f*c)**2/variance
            b = (c*u2+f*r*sc**2)/variance
            assert abs((c-b)**2/sc**2+(r-f*b)**2/u2-q) < D('1e-45')
            return b, residual, q

        q0, q1 = fit(D(0))[2], fit(D(1))[2]
        lr0 = ((q0-q1)/2).exp()
        # Q'(f) = -2 (r-fc)(cu^2+fr s_C^2) / (u^2+f^2 s_C^2)^2.
        # Both affine factors retain their signs on [0, f(3)].
        assert r*(r-cap*c) > 0 and c*u2 > 0 and c*u2+cap*r*sc**2 > 0
        for z in planes:
            f = response(z)
            b, residual, q = fit(f)
            lr = ((q-q1)/2).exp()
            assert round(lr, 3) == round(lr0, 3) == D(reported)
            rows.append((name, r, sr, tau, u2.sqrt(), c, sc, z, f,
                         example*f, b, residual, q, q1, lr, lr-lr0))
        if name == 'POSSUM':
            assert round(residual, 2) == D('1.04')
        changes.append(abs(lr-lr0))
        print(f"{name}, tau={tau}, residual(f3)={residual:.10f}, "
              f"L1/L0={lr0:.12f}, L1/Lf3={lr:.12f}")
    assert max(changes) < D('1.7e-10')
    print(f"Max |L1/Lf - L1/L0| on [0,f(3)]: {max(changes):.12e}")
    print("The redshift cap is illustrative and is not an inferred survey bound.")
    with Path(__file__).with_name('profile_radio.csv').open('w', encoding='utf-8', newline='') as out:
        writer = csv.writer(out, lineterminator='\n')
        writer.writerow(('radio', 'r_deg', 's_R_deg', 'tau_deg', 'u_deg', 'c_deg',
                         's_C_deg', 'z', 'f', 'beta_deg_if_rec_0p28', 'b_hat_deg',
                         'standardized_residual', 'Q_f', 'Q_1', 'L1_over_Lf',
                         'L1_over_Lf_minus_L1_over_L0'))
        for row in rows:
            writer.writerow([row[0]] + [format(x, '.16g') for x in row[1:]])


# Transcribed from supplement/results/affine_response.csv, in field-level order.
# Each tuple is (clamped kappa1, clamped kappa10, free kappa1, free kappa10).
SLOPES = (
    (
        '3.668681992225464629456598266472755694197e-23',
        '3.415385484581029988936572710992510550992e-23',
        '7.907434930869330093763203543301966004950e-14',
        '1.232618354746629746603184934787771038161e-14',
    ),
    (
        '5.273430288369454224682355053422230252936e-17',
        '4.911212879674866672983581613131882281897e-17',
        '-4.127976980897360678671223806438374786196e-13',
        '-2.946981916513827756608165414770950897803e-14',
    ),
    (
        '-5.980146562170926141162376608083705386260e-16',
        '-5.569688503754200746724282513204696605322e-16',
        '-0.0000000001264421038631287259656067809505272690235',
        '-0.000000000006392699449908818902439380857244904574746',
    ),
)


def strength():
    print("\nSection X.6. Four coordinates. Ratios are kappa(10)/kappa(1).")
    for i, row in enumerate(SLOPES):
        c1, c10, f1, f10 = map(D, row)
        assert (c1 > 0) == (i != 2)
        assert round(f10/f1, 3) == D(('0.156', '0.071', '0.051')[i])
        print(f"level {i}: clamped kappa(1)={c1:.5e}, clamped ratio={c10/c1:.8f}, "
              f"free ratio={f10/f1:.8f}")
    print("X.7 uses a separate twenty-coordinate radial experiment.")


def cell():
    print("\nProposition X.3A. Exact algebra.")
    R = sp.Rational
    pairs = [(0,1),(0,2),(0,3),(2,3),(3,1),(1,2)]
    identity = sp.eye(6)
    W = identity[[3,4,5,0,1,2], :]
    z = sp.Symbol("z")
    signs = list(product((-1,1), repeat=4))
    L = sp.zeros(7,6)
    mean_D = sp.zeros(6,7)
    moment = 0
    for sig in signs:
        a,b,c,d = sig
        nodes = [z,R(a+1,2),R(b-1,2),R(c,2),d]
        chi = R(1,2) + (sum(nodes)**2 + sum(x*x for x in nodes))/60
        radial = sp.zeros(6,8)
        for k,(i,j) in enumerate(pairs):
            radial[k,2*i+int(sig[i]>0)] = 2*sig[i]*sig[j]
            radial[k,2*j+int(sig[j]>0)] = -2*sig[i]*sig[j]
        assert radial*sp.ones(8,1) == sp.zeros(6,1)
        radial = radial[:,:7]
        assert radial.T*W*radial == sp.zeros(7)
        mean_D += radial/16
        L += 120*chi*radial.T/16
        moment += chi*c*d/16
        for e in (-1,1):
            U = identity[:,0]+e*identity[:,3]
            rows = radial.T*U
            assert rows[4]+rows[5] == 2*e*c*d
    assert mean_D == sp.zeros(6,7)
    L = L.applyfunc(sp.expand)
    v = sp.Matrix([0,2,-1,2,1,2])
    assert L*v == sp.zeros(7,1) and v.dot(W*v) == 0
    minors = [sp.factor(L[[0,1,k,4,5],:5].det()) for k in (2,3)]
    assert sp.expand(minors[0]+32*(2*z-1)) == 0
    assert sp.expand(minors[1]-32*(2*z+1)) == 0
    assert sp.expand(sum(minors)) == 64
    print("Radial mean and wedge identities verified. L(z) minors:", *minors)
    print("Rank 5 for every z. Null vector (0,2,-1,2,1,2) has zero wedge square.")

    # Check the proper signed permutation average on all matrix units.
    maps = [[sp.zeros(6) for j in range(6)] for i in range(6)]
    count = 0
    for perm in permutations(range(4)):
        parity = (-1)**sum(perm[i]>perm[j] for i in range(4) for j in range(i+1,4))
        for sig in signs:
            if parity*prod(sig)!=1:
                continue
            count += 1
            M = sp.zeros(6)
            idx = []
            for k,(i,j) in enumerate(pairs):
                pair = (perm[i],perm[j])
                sign = sig[i]*sig[j]
                if pair not in pairs:
                    pair,sign = pair[::-1],-sign
                row = pairs.index(pair)
                M[row,k] = sign
                idx.append((row,sign))
            assert M.T*W*M == W and M.T*M == identity
            for i,(a,sa) in enumerate(idx):
                for j,(b,sb) in enumerate(idx):
                    maps[i][j][a,b] += sa*sb
    assert count == 192
    for i in range(6):
        for j in range(6):
            assert maps[i][j]/count == (identity[i,j]*identity+W[i,j]*W)/6
    print("192 proper rotations, 36 matrix units: mean(U U^T)=(s I+p W)/6.")

    # Normalized simplex moments of b=5^5 product(lambda_i).
    def mean(powers):
        return R(24*prod(factorial(i) for i in powers),factorial(4+sum(powers)))

    q = 5**5*mean([1]*5)
    h = 5**10*mean([2]*5)
    # The barycentric gradients sum to zero. Their squared lengths sum to 8.
    g = 8*5**10*(mean([0,2,2,2,2])-mean([1,1,2,2,2]))
    assert g == R(64*24*5**10,factorial(12)) and g > h
    assert q == R(625,3024) and h == R(32*24*5**10,factorial(14))
    bound = 5*q/(g-h)
    change = bound*q+h*bound**2/2
    moment = sp.expand(moment)
    assert bound == R(91,2750)
    assert change == R(47515,6899904) < R(7,1000) < moment == R(1,60)
    print("Bubble moments q, h, g_b:",q,h,g)
    print("Bound on |u_j|:",bound,"and on the change in chi_j:",change)
    print("Affine moment <chi sigma_3 sigma_4> =",moment,"> 0.007.")


if __name__ == "__main__":
    with localcontext() as context:
        context.prec = 50
        radio()
        strength()
    cell()
