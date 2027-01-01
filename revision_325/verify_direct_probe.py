"""Exact checks for Appendix Y of the v3.25 polarization paper.
Python 3.12, SymPy 1.14. Run without -O. All cases are mathematical controls.
No observed angle, sky data or adjustable parameter is used.
"""
from itertools import combinations, product
from pathlib import Path
import csv
import sympy as sp

if not __debug__:
    raise RuntimeError("Assertions must be enabled")
I = sp.eye(3)
O = sp.zeros(3)
W = O.row_join(I).col_join(I.row_join(O))
J = O.row_join(I).col_join((-I).row_join(O))
f = sp.Matrix(sp.symbols("E0:3 B0:3"))
E, B = f[:3, :], f[3:, :]

def tf(x, y):
    """Symmetric traceless tensor."""
    return (x*y.T+y*x.T)/2 - x.dot(y)*I/3

def matrices(u):
    """Construct all eleven independent simultaneous reflection invariants."""
    e, b = u[:3, :], u[3:, :]
    forms = []
    for x in (e, b):
        for z in (E, B):
            forms += [x.dot(x)*z.dot(z), sp.trace(tf(x,x)*tf(z,z))]
    forms += [e.dot(b)*E.dot(B), sp.trace(tf(e,b)*tf(E,B)), e.cross(b).dot(E.cross(B))]
    return [-W*sp.hessian(g, list(f)) for g in forms]

def sample(n):
    cols = [sp.eye(n)[:, i] for i in range(n)]
    return cols + [v+w for v,w in combinations(cols, 2)]

def rank_test(preparations, expected):
    raw, transverse, admittance = [], [], []
    for u in preparations:
        qs = matrices(u)
        raw.append(sp.Matrix.hstack(*(q.reshape(36,1) for q in qs)))
        admittance.append(sp.Matrix([[sp.trace(q[:3,3:])/3 for q in qs]]))
        for i,j,sign in product(range(3), range(3), (-1,1)):
            if i == j:
                continue
            n, e = I[:,i], I[:,j]
            field = e.col_join(sign*n.cross(e))
            values = [q*field for q in qs]
            transverse.append(sp.Matrix.hstack(
                *(v[3:,:]-sign*n.cross(v[:3,:]) for v in values)))
    R = sp.Matrix.vstack(*raw)
    T = sp.Matrix.vstack(*transverse)
    U = sp.Matrix.vstack(T, *admittance)
    ranks = tuple(a.rank() for a in (R,T,U))
    assert ranks == expected
    assert U[:,8].is_zero_matrix and not R[:,8].is_zero_matrix
    assert T[:,0] == T[:,2] and T[:,4] == T[:,6]
    a,b,c = ranks
    print(f"Source preparations {len(preparations)}. Ranks {ranks}. Dimensions {a} -> {a-b} -> {a-c}")

rank_test(sample(6), (11,8,10))
rank_test([v.col_join(s*v) for v in sample(3) for s in (-1,1)], (6,4,5))

# Assemble the exact curvatures from derivatives of compact potentials in the overlap.
def cross_matrix(v):
    return sp.Matrix.hstack(*(v.cross(I[:,i]) for i in range(3)))

def controls(d):
    t = d[0]
    cross = cross_matrix(sp.Matrix(d[1:]))
    return [(s,(s*t*I[:,i]).col_join(I[:,i]+s*cross[:,i])) for s in (1,-1) for i in range(3)]

def signed_dyads(ctrl):
    return sum((s*v*v.T for s,v in ctrl), sp.zeros(6))/4

dh = sp.symbols("h0:4")
dk = sp.symbols("k0:4")
F, G = controls(dh), controls(dk)
assert sp.simplify(signed_dyads(F)-dh[0]*W/2).is_zero_matrix
X = sp.Matrix.hstack(*(f0 for _,f0 in F))
assert sp.factor(X.det()) == 8*dh[0]**3
Q = sp.zeros(6)
for i in range(6):
    for j in range(i,6):
        Q[i,j] = Q[j,i] = sp.Symbol(f"q{i}{j}")
assert sp.expand(sum(s*v.dot(Q*v) for s,v in F)/4-dh[0]*sp.trace(W*Q)/2)==0
print("Compact controls: det X = 8 h0^3. All 21 symmetric Hessian components checked.")

# Differentiate the actual density along the 36 pairs, with independent amplitudes.
Y, Fstar, vol = sp.symbols("Y Fstar vol", positive=True)
kappa = sp.symbols("kappa", real=True)
a,b = sp.symbols("a b")
def mixed(u, v):
    # Source u and optical v are raw components, in one oriented chart.
    p = (u.dot(W*u))/(Fstar**2*vol)
    return -Y*kappa*p*v.dot(W*v)/2

direct = 0
for s,u in F:
    for t,v in G:
        direct += s*t*sp.diff(mixed(a*u,b*v),a,2,b,2)/16
assert sp.simplify(direct+18*Y*kappa*dh[0]*dk[0]/(Fstar**2*vol)) == 0
print("Mixed derivative: -18 Y kappa h0 k0 / (Fstar^2 vol). All 36 pairs checked.")
# Displayed separable response, with no field in the omitted sectors.
u = sp.Matrix(sp.symbols('u0:6'))
chi = sp.Symbol('chi')
separate = chi*a*a*u.dot(u)/2-Y*b*b*f.dot(W*J*f)/2
assert sp.diff(separate,a,2,b,2)==0
print("Held reciprocal norm plus metric vacuum: direct mixed derivative 0.")

x = sp.symbols('x', real=True)
q = 140*x**3*(1-x)**3
m = lambda g: sp.integrate(sp.expand(g),(x,0,1))
assert m(q)==1
p0 = 2*(1+x)**4
assert m(q*sp.diff(p0,x))==28
assert -3*m(sp.diff(q,x)*p0)==84
weight = m(sp.diff(q,x)**2)*m(q**2)**3
print("Flat mixed test integral:",weight,". Homogeneous compact test: 84 Y kappa.")
# A longitudinal solve for Y = b = 1. The end potentials are equal.
mean = lambda g: sp.integrate(sp.expand(g),(x,-1,1))/2
p = 2+x
rows = []
for c in (-1,0,1):
    theta = c*p
    # Flux conservation makes D independent of x. Determine D by the voltage boundary data.
    D = sp.symbols('D')
    d0 = sp.solve(mean(D+theta),D)[0]
    e = d0+theta
    H = 1+theta*e
    voltage = sp.integrate(e,(x,0,1))-sp.integrate(e,(x,-1,0))
    K = mean(H)
    assert mean(e)==0 and sp.diff(e-theta,x)==0
    assert voltage==c and K==1+sp.Rational(c*c,3) and K==mean(1+e**2)
    # Reverse the normal part of the reciprocal form at fixed tangential trace.
    # A nonzero common intercept drops out of the right-face flux contrast.
    th0, area, mag, cal = sp.symbols("th0 area mag cal", nonzero=True)
    flux = []
    for side in (1,-1):
        angle = th0+side*c*p
        electric = mag*(angle-mean(angle))
        displacement = sp.expand(Y*(electric-mag*angle))
        assert sp.diff(displacement,x)==0 and mean(electric)==0
        assert sp.simplify(mean(mag+angle*electric)/mag-K)==0
        flux.append(area*displacement)
    difference = sp.simplify(flux[0]-flux[1])
    calibration = area*Y*cal
    assert sp.simplify(-cal*difference/(4*mag*calibration)-c)==0
    assert sp.simplify(difference**2/(48*(Y*area*mag)**2)+1-K)==0
    result = (c,84*c,voltage,str(K),int(sp.cancel(difference/(Y*area*mag))))
    rows.append(result)
    print("Trial, compact work, half-integral contrast, magnetic stiffness, normalized flux difference:",result)

# Reduced quadratic work, a finite-dimensional consistency check of the flux minimum.
# Use an independent four-dimensional orthogonal decomposition to allow redistribution.
P = sp.diag(1,1,0,0)
A = P*sp.Matrix([[3,0,1,2],[0,4,1,0],[1,1,4,1],[2,0,1,5]])
B0, N = sp.eye(4)[:,3], sp.eye(4)[:,2]
assert P*B0==P*N==sp.zeros(4,1) and B0.dot(N)==0
old = 0
for s in (0,sp.Rational(1,4),1,4,16):
    r = -s*(A*N).dot(A*B0)/(1+s*(A*N).dot(A*N))
    Bt = B0+r*N
    assert (Bt+s*A.T*A*Bt).dot(N)==0
    value = Bt.dot(Bt)+s*(A*Bt).dot(A*Bt)
    assert value>old and value-1==r*r+s*(A*Bt).dot(A*Bt)
    old = value
    for sign in (-1,1):
        coupling = sign*sp.sqrt(s)
        g = A*B0
        field = coupling*A*Bt
        assert value-1 == coupling*field.dot(g)
        assert field == coupling*(sp.eye(4)+s*(A*N)*(A*N).T).inv()*g
print("Constrained quadratic control: strict increase for all five test strengths.")
with Path(__file__).with_name("direct_probe.csv").open('w',newline='',encoding='utf-8') as handle:
    wr = csv.writer(handle,lineterminator='\n')
    wr.writerow(['trial_kappa','homogeneous_work_over_Y','static_half_contrast_over_b','static_K_over_Y','delta_Q_over_YbA'])
    wr.writerows(rows)
