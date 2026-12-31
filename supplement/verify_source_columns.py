"""Appendix T. Source fields, conjugate two-forms and signed derivatives.

Run with Python and SymPy. All identities use rational arithmetic. Printed
decimals are for inspection. The CSV contains the weak-load transverse limit,
with input columns and output components in order (01,02,03,23,31,12).
The conjugate is the cell mean of the source Hodge excitation. Its jumps
are tested separately from the weak radial equations.
"""
from itertools import permutations, product
from pathlib import Path
import csv
import sympy as sp

if not __debug__:
    raise RuntimeError("Enable assertions.")

R = sp.Rational
pairs = [(0,1),(0,2),(0,3),(2,3),(3,1),(1,2)]
names = ["%d%d" % pair for pair in pairs]
cells = list(product((-1,1),repeat=4))
I = sp.eye(6)
W = I[[3,4,5,0,1,2], :]
z = sp.Symbol("z")
out = Path(__file__).resolve().parent/"results"


def radial(sig):
    D = sp.zeros(6,8)
    for row,(i,j) in enumerate(pairs):
        D[row,2*i+int(sig[i]>0)] = 2*sig[i]*sig[j]
        D[row,2*j+int(sig[j]>0)] = -2*sig[i]*sig[j]
    return D


def weight(sig):
    a,b,c,d = sig
    r = [R(a+1,2),R(b-1,2),R(c,2),d]
    return sp.expand(R(1,2)+((z+sum(r))**2+z*z+sum(u*u for u in r))/60)


D8 = [radial(sig) for sig in cells]
chi = [weight(sig) for sig in cells]
base = [w.subs(z,0) for w in chi]
gradient = [w.diff(z).subs(z,0) for w in chi]


def mean(L):
    return sum(L,sp.zeros(6))/16


def gauge(drop):
    D = [d[:,[k for k in range(8) if k!=drop]] for d in D8]
    B = sum((w*d for w,d in zip(chi,D)),sp.zeros(6,7)).applyfunc(sp.expand)
    P = sum((w*d.T*d for w,d in zip(chi,D)),sp.zeros(7)).applyfunc(sp.expand)
    inv = P.subs(z,0).inv()
    Y = -inv*B.subs(z,0).T
    F = [I+d*Y for d in D]
    G = sum((g*d.T*f for g,d,f in zip(gradient,D,F)),sp.zeros(7,6))
    Yz = -inv*G
    Fz = [d*Yz for d in D]
    return F,Fz,B,P


def solve():
    F,Fz,B,P = gauge(7)
    assert (F,Fz) == gauge(0)[:2]
    assert mean(F)==I and mean(Fz).is_zero_matrix
    assert all(f.det()>0 for f in F)
    Q = mean([w*f.T*f for w,f in zip(base,F)])
    Qz = mean([g*f.T*f for g,f in zip(gradient,F)])
    a = sp.trace(Q)/6
    c = sp.trace(W*Qz)/6
    assert sp.trace(W*Q)==sp.trace(Qz)==0
    assert a==R(27741015234702083,48971545556843520)
    assert c==R(353,68016035495616)
    zp = -c/(2*R(829,210))
    chip = [g*zp for g in gradient]
    Fp = [f*zp for f in Fz]
    H = [w*W*f for w,f in zip(base,F)]
    Hp = [W*(dw*f+w*df) for w,dw,f,df in zip(base,chip,F,Fp)]
    # Include the redundant eighth row in both weak residuals.
    for V in (H,Hp):
        assert sum((d.T*W*h for d,h in zip(D8,V)),sp.zeros(8,6)).is_zero_matrix
    Qp = Qz*zp
    assert W*mean(H)==Q and W*mean(Hp)==Qp
    assert Qp == mean([fp.T*W*h+f.T*W*hp for f,fp,h,hp in zip(F,Fp,H,Hp)])
    assert Qp == -c*Qz/(2*R(829,210))
    print("Both radial gauges and the six work columns agree.")
    print("z_p and signed work derivative:",zp.evalf(13),(sp.trace(W*Qp)/6).evalf(13))
    print("Largest absolute field and excitation derivatives:",
          *(max(abs(x) for v in V for x in v).evalf(13) for V in (Fp,Hp)))
    return F,Fp,H,Hp,chip,B,P,Q,Qp


def face_test(F,Fp,H,Hp):
    for idx,V in enumerate([F,Fp,H,Hp]):
        jumps = []
        for j,sig in enumerate(cells):
            for k in range(4):
                if sig[k]>0:
                    continue
                other = j+2**(3-k)
                tangent = [r for r,pair in enumerate(pairs) if k not in pair]
                jumps.append((V[j]-V[other])[tangent,:])
        assert len(jumps)==32
        assert all(t.rank()==(3 if idx>=2 else 0) for t in jumps)
        assert sp.Matrix.vstack(*jumps).rank()==(6 if idx>=2 else 0)
    print("32 internal faces: F and F_p match. H and H_p each have stacked jump rank 6.")


def restrictions(Q):
    J = I[:,:3]
    plus,minus = J+W*J,J-W*J
    return plus.T*Q*plus,minus.T*Q*minus,plus.T*Q*minus


def closure_test(B,P,Q,Qp):
    # Reconstruct the degree <=16 matrix polynomial det(P)*Q via interpolation.
    def sample(k):
        b,p = B.subs(z,k),P.subs(z,k)
        d = p.det()
        m = sum(chi).subs(z,k)/16
        return d*(m*I-b*p.inv()*b.T/16),d

    vals = [sample(i) for i in range(-8,9)]
    inv = sp.Matrix(17,17,lambda i,j:(i-8)**j).inv()

    def fit(data):
        return sp.Poly.from_list((inv*sp.Matrix(data))[::-1],z)

    M = sp.Matrix(6,6,lambda i,j:fit([t[i,j] for t,d in vals]).as_expr())
    det = fit([d for t,d in vals])
    assert (M.subs(z,R(1,3)),det.eval(R(1,3))) == sample(R(1,3))
    assert det.degree()==14 and M.subs(z,0)==det.eval(0)*Q
    h,j,_ = restrictions(M)
    u,v = (sp.Poly(x.trace(),z) for x in (h,j))
    d2 = sp.Poly((h*h).trace(),z)*v**2-sp.Poly((j*j).trace(),z)*u**2
    d3 = sp.Poly(h.det(method="domain-ge"),z)*v**3-sp.Poly(j.det(method="domain-ge"),z)*u**3
    assert (d2.degree(),d3.degree())==(53,85)
    assert sp.gcd(d2,d3).monic()==(det*z).monic()
    assert all(det.nth(k)>0 if k%2==0 else det.nth(k)==0 for k in range(15))
    # Invariant cross-block test on the only remaining real mark.
    h,j,k = restrictions(Q)
    gram = h.inv()*k*j.inv()*k.T
    x = sp.Symbol("x")
    disc = sp.discriminant(gram.charpoly(x).as_expr(),x)
    assert disc>0
    print("Closure polynomials of degrees 53 and 85 have gcd proportional to z det(P).")
    print("Cross-block discriminant at zero:",disc.evalf(13))
    A,N = Q[:3,:3],Q[:3,3:]
    Ap,Np = Qp[:3,:3],Qp[:3,3:]
    U = A.inv()
    trace = (U*N).trace()/3
    deriv = (U*Np-U*Ap*U*N).trace()/3
    assert N.trace()==0 and trace!=0
    print("Inadmissible raw optical projection and derivative:",trace.evalf(13),deriv.evalf(13))


def proper_average(Q,Qp):
    # Pair action of all 192 orientation-preserving signed 4D permutations.
    total,tp = sp.zeros(6),sp.zeros(6)
    count = 0
    for perm in permutations(range(4)):
        for sig in cells:
            if sp.LeviCivita(*perm)*sp.prod(sig)!=1:
                continue
            count += 1
            L = sp.zeros(6)
            for col,(i,j) in enumerate(pairs):
                order = (perm[i],perm[j])
                if order in pairs:
                    L[pairs.index(order),col] = sig[i]*sig[j]
                else:
                    L[pairs.index(order[::-1]),col] = -sig[i]*sig[j]
            assert L.T*W*L==W
            total += L.T*Q*L
            tp += L.T*Qp*L
    assert count==192
    a,np = Q.trace()/6,(W*Qp).trace()/6
    assert total==count*a*I and tp==count*np*W
    # Direct held columns, with D and B fixed during preparation change.
    J = sp.eye(3)
    O = sp.zeros(3)
    X = sp.Matrix([[a*J,O],[O,J]])
    Z = sp.Matrix([[O,a*J],[-J,O]])
    Xp = sp.Matrix([[O,np*J],[O,O]])
    Zp = sp.Matrix([[np*J,O],[O,O]])
    K = Z*X.inv()
    assert K*K == -I
    assert (Zp-K*Xp)*X.inv()==np/a*I
    assert np/a == -R(196259175,32587193415418470638038279562044)
    print("192 rotations. Held matrix derivative per diagonal entry:",(np/a).evalf(13))


def export(F,Fp,H,Hp,chip):
    out.mkdir(exist_ok=True)
    with (out/"source_columns.csv").open("w",encoding="utf-8",newline="") as file:
        writer = csv.writer(file,lineterminator="\n")
        writer.writerow(["cell","input","chi","chi_p"]+
                        [t+"_"+n for t in ("F","F_p","H","H_p") for n in names])
        for j in range(16):
            for col,name in enumerate(names):
                writer.writerow([j,name,base[j],chip[j]]+
                                [x for V in (F,Fp,H,Hp) for x in V[j][:,col]])


if __name__ == "__main__":
    F,Fp,H,Hp,chip,B,P,Q,Qp = solve()
    face_test(F,Fp,H,Hp)
    closure_test(B,P,Q,Qp)
    proper_average(Q,Qp)
    export(F,Fp,H,Hp,chip)
