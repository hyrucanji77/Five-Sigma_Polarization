"""Appendix S. Full signed response of the nonlinear central phase control in Q.3.

The boundary values, well, scalar law and common proper average are fixed as
in that control. No cosmological angle enters this calculation. All assertions
except displayed decimal approximations use exact rational arithmetic.
"""
from itertools import combinations, product
from pathlib import Path
import csv
import sympy as sp

if not __debug__:
    raise RuntimeError("Keep assertions enabled.")
z = sp.symbols("z", real=True)
q = sp.Rational
out = Path(__file__).resolve().parent / "results"
pairs = list(combinations(range(4), 2))
cells = list(product((-1, 1), repeat=4))
star = sp.Matrix(6, 6, lambda i,j: sp.LeviCivita(*pairs[i], *pairs[j]))
J = sp.eye(6)[:, :3]
bases = [J+star*J, J-star*J]  # columns have squared norm 2
I = sp.eye(6)


def radial(sig):
    # Overall factor 2 absorbed into radial variables; last column fixed.
    D = sp.zeros(6,8)
    for row,(i,j) in enumerate(pairs):
        D[row,2*i+int(sig[i]>0)] = sig[i]*sig[j]
        D[row,2*j+int(sig[j]>0)] = -sig[i]*sig[j]
    return D[:,:7]


def data(sig):
    a,b,c,d = sig
    r = [q(1+a,2), q(b-1,2), q(c,2), sp.Integer(d)]
    h = [sp.S.One]+[sp.S.Zero]*4
    for t in [z,*r]:
        for i in range(1,5):
            h[i] += t*h[i-1]
    chi = sp.expand((1+h[2]/15)/2)
    assert sp.expand(sp.diff(chi,z)-(2*z+sum(r))/30) == 0
    cost = sum((z-x)**2 for x in r)/2 + (h[4]/70-2*h[2]/15+1)/4
    return sum(r), chi, sp.expand(cost)


D = [radial(sig) for sig in cells]
R,chi,cost = zip(*(data(sig) for sig in cells))
V = sp.expand(sum(cost)/16)
stiff = q(829,210)
assert V-V.subs(z,0) == stiff*z*z/2+z**4/280
M = sum((w*r.T*r for w,r in zip(chi,D)),sp.zeros(7)).applyfunc(sp.expand)
B = sum((w*r for w,r in zip(chi,D)),sp.zeros(6,7)).applyfunc(sp.expand)
mean = sp.expand(sum(chi)/16)


def sample(k):
    m,b = M.subs(z,k),B.subs(z,k)
    Q = mean.subs(z,k)*I-b*m.inv()*b.T/16
    d = m.det()
    return [d, d*Q.trace()/6, d*(star*Q).trace()/6]


def get_polys():
    # det M has degree <=14, the two unscaled numerators degree <=16.
    mat = sp.Matrix(17,17,lambda i,j: (i-8)**j)
    coefficients = mat.inv()*sp.Matrix([sample(i) for i in range(-8,9)])
    raw = [sp.Poly.from_list(v[::-1],z) for v in coefficients.T.tolist()]
    assert sample(q(1,3)) == [v.eval(q(1,3)) for v in raw]
    k = q(1417000739492,raw[0].eval(0))
    return [v.mul_ground(k) for v in raw]


den,F,G = get_polys()
assert [v.degree() for v in (den,F,G)] == [14,16,5]
assert G.as_expr() == sp.expand(z*(3530-131*z*z-20*z**4)/480)
def deriv(f):
    g = f.diff()*den-f*den.diff()
    return g, g.diff()*den-2*g*den.diff()


f1,f2 = deriv(F)
g1,g2 = deriv(G)
a = F.eval(0)/den.eval(0)
c = g1.eval(0)/den.eval(0)**2
a2 = f2.eval(0)/den.eval(0)**3
assert a == q(27741015234702083,48971545556843520)
assert c == q(353,68016035495616)
assert a2 == q(2276091220013332213185532171,34696358134056717380664145920)
assert -c**2/(2*stiff*a) == -q(196259175,32587193415418470638038279562044)


def positive_even(f):
    coeff = f.all_coeffs()[::-1]
    assert all(x == 0 for x in coeff[1::2]) and all(x>0 for x in coeff[::2])


def global_test():
    delta = f2-q(13,200)*den**3
    for h in [den,F,delta,delta**2-g2**2,(2*F*(F-F.eval(0))-3*G**2).exquo(sp.Poly(z*z,z))]:
        positive_even(h)
    # Root of q_+'(-r)=0 with q_+ = A+Theta. Strict convexity gives uniqueness.
    left,right = q(791147,10**16),q(791148,10**16)
    Z = f1+g1
    assert Z.eval(-left)>0>Z.eval(-right)
    U = F*G.diff()-G*F.diff()
    for h in [U,g1]:
        assert h.eval(0) > sum(abs(h.nth(i))*right**i for i in range(1,h.degree()+1))
    for i in range(48):
        mid = (left+right)/2
        if Z.eval(-mid)>0:
            left = mid
        else:
            right = mid
    # Endpoint angular supremum. Use radians and only then convert to degrees.
    r = (left+right)/2
    angle = sp.asin(G.eval(r)/F.eval(r))*180/sp.pi
    print("All real loads: q+ and q- second derivatives exceed 13/200.")
    print("Limiting central magnitude, held angle supremum in degrees:",r.evalf(14),angle.evalf(14))
    print("Weak signed phase, optical slope, normalized hardening:",
          (-c/(2*stiff)).evalf(13),(-c**2/(2*stiff*a)).evalf(13),(a2/(2*stiff)).evalf(13))


def equilibrium(t,s,p):
    # Verify stationarity, perform the 42-coordinate radial relaxation by six
    # 7x7 solves, and differentiate the reduced phase equation directly.
    assert s>=abs(p)
    m,l = M.subs(z,t), B.subs(z,t)
    m_inv = m.inv()
    L = [I-r*m_inv*l.T for r in D]
    W = [w.subs(z,t) for w in chi]
    wp = [(2*t+v)/30 for v in R]
    assert sum((w*r.T*f for w,r,f in zip(W,D,L)),sp.zeros(7,6)).is_zero_matrix
    fracs, vals, grads = [], [], []
    first = stiff*t+t**3/70
    K = stiff+3*t**2/70
    for sign,base in zip((1,-1),bases):
        H = [f*base for f in L]
        norms = [(h.T*h).trace() for h in H]
        work = [w*r/96 for w,r in zip(W,norms)]
        avg = sum(work)
        pi = [r/avg for r in work]
        d = sum(v*r/96 for v,r in zip(wp,norms))
        residual = sum((v*r.T*h for v,r,h in zip(wp,D,H)),sp.zeros(7,3))
        dd = (sum(norms)/15-2*(residual.T*m_inv*residual).trace())/96
        assert avg == (F+sign*G).eval(t)/den.eval(t)
        assert d == (f1+sign*g1).eval(t)/den.eval(t)**2
        assert dd == (f2+sign*g2).eval(t)/den.eval(t)**3
        first += (s+sign*p)*d/4
        K += (s+sign*p)*dd/4
        fracs.append(pi)
        vals.append(avg)
        grads.append(d)
    assert first==0 and K>=stiff+13*s/400
    zp = -(grads[0]-grads[1])/(4*K)
    logs = [zp*v/w for w,v in zip(W,wp)]
    h = (F*G.diff()-G*F.diff()).eval(t)/F.eval(t)**2
    w = G.eval(t)/F.eval(t)
    # Remove sqrt(1-w^2) on both sides before comparing rational numbers.
    T = sum((x-y)*r/2 for x,y,r in zip(*fracs,logs))
    assert (1-w*w)*T == h*zp
    assert (h*zp)**2 <= (1-w*w)**3*(c*c/(2*a*(stiff+13*s/400)))**2
    if t==p==0:
        assert K==stiff+s*a2/2
        assert zp == -c/(2*K) and T == -c**2/(2*K*a)
    return [(i,R[i],W[i],wp[i],fracs[0][i],fracs[1][i],logs[i],
             (fracs[0][i]-fracs[1][i])*logs[i]/2) for i in range(16)]


def main():
    global_test()
    out.mkdir(exist_ok=True)
    with (out/"phase_logweights.csv").open("w",encoding="utf-8",newline="") as f:
        writer=csv.writer(f,lineterminator="\n")
        writer.writerow(["s","cell","sum_outer","chi","chi_z","pi_plus","pi_minus","dlogchi_dp","held_term"])
        for s in map(sp.Integer,[0,1,10,100]):
            for row in equilibrium(sp.S.Zero,s,sp.S.Zero):
                writer.writerow([s,*row])
    # Fixed intensity one. Select a rational evaluation mark, solve the stationarity
    # equation for its signed pairing, then check it using the original cell equations.
    t = -q(1,3*10**12)
    p = -(2*(stiff*t+t**3/70)*den.eval(t)**2+f1.eval(t))/g1.eval(t)
    assert 0<p<1
    x = equilibrium(t,sp.S.One,p)
    y = equilibrium(-t,sp.S.One,-p)
    for i,sig in enumerate(cells):
        a1,b1,c1,d1=sig
        j=cells.index((-b1,-a1,-c1,-d1))
        assert x[i][6] == -y[j][6]
    print("Direct six-channel relaxation and all 16 log derivatives verified at s=0,1,10,100.")
    print("Finite interior signed pair at s=1 passed in both signs. Positive p =",p.evalf(13))


if __name__ == "__main__":
    main()

