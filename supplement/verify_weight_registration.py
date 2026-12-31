"""Appendix S. Exact constrained derivatives, optical columns and symmetry checks.

Run with Python and SymPy with assertions enabled. No sky measurements or
new fitted parameters are used. The optional CSV check uses the output of
verify_phase_response.py if present alongside the other verification data.
"""
from pathlib import Path
import csv
import sympy as sp

if not __debug__:
    raise RuntimeError("Enable assertions.")

R, M = sp.Rational, sp.Matrix
I = sp.eye(3)
Z = sp.zeros(3)


def zero(X):
    assert all(sp.cancel(x) == 0 for x in X)


def block(a,b,c,d):
    return M([[a*I,b*I],[c*I,d*I]])


def check_equilibrium():
    # Algebraic test of a bordered solve. Test integers specify no material fit.
    B = M([[1,0,2],[1,2,1],[-1,2,0],[3,1,-1]])
    H = M([[4,-1,0],[-1,5,-1],[0,-1,3]])
    L = M([[1,-1,2]])
    T = M.hstack(*L.nullspace())
    S = T*(T.T*H*T).inv()*T.T
    Lam = B*S*B.T
    K = H.row_join(L.T).col_join(L.row_join(sp.zeros(1)))
    for qp,qm in [(sp.Integer(2),sp.Integer(2)),(sp.Integer(4),sp.Integer(1))]:
        a,w = (qp+qm)/2,(qp-qm)/(qp+qm)
        pp,pm = M([2,1,4,3])/10,M([3,2,1,4])/10
        r,t,b = qp*pp-qm*pm,qp*pp+qm*pm,pp-pm
        load = M.hstack(r,t)
        sol = K.inv()*(-B.T*load/4).col_join(sp.zeros(1,2))
        ell = B*sol[:3,:]
        zero(ell+Lam*load/4)
        diff = ell[:,0]-w*ell[:,1]
        zero(diff+a*(1-w**2)*Lam*b/4)
        # Direct work changes, including variation of the denominator.
        dq1,dq2 = qp*pp.dot(diff),qm*pm.dot(diff)
        dw = ((dq1-dq2)-w*(dq1+dq2))/(2*a)
        gram = b.dot(Lam*b)
        assert dw == -a*(1-w**2)**2*gram/8
        assert dw/sp.sqrt(1-w**2) == -a*(1-w**2)**R(3,2)*gram/8
        assert dw/(1-w**2)**R(3,2) == -a*sp.sqrt(1-w**2)*gram/8
        assert dw < 0
        if w == 0:
            assert dw == b.dot(ell[:,0])/2
        # Adding a pure constraint reaction leaves the response unchanged.
        sol2 = K.inv()*(-B.T*load/4+L.T*M([[3,-1]])).col_join(sp.zeros(1,2))
        zero(sol[:3,:]-sol2[:3,:])
    r = (sp.sqrt(2)-1)/(sp.sqrt(2)+1)
    tv = 27*r**4/4
    assert tv**2/8 < R(4277,10**9)
    print("Projected solve, signed work and fixed-energy derivatives passed.")
    print("R=2 bounds on total variation and normalized slope:",tv.evalf(12),(tv**2/8).evalf(12))


def check_columns():
    a,n,ap,np = sp.symbols("a n a_p n_p",real=True)
    def der(X):
        return X.diff(a)*ap+X.diff(n)*np
    v2 = a*a-n*n
    X0,Z0 = block(a,0,0,1),block(0,a,-1,0)
    for shift in (0,1,2):
        h = shift*n/a
        m,c = n-a*h,a-2*n*h+a*h*h
        X,Y = block(a,m,0,1),block(m,c,-1,0)
        assert X.det() == a**3
        zero(der(X)[3:,:])
        zero(der(Y)[3:,:])
        zero(X.subs(n,0)-X0)
        zero(Y.subs(n,0)-Z0)
        K = (Y*X.inv()).applyfunc(sp.cancel)
        P = K-m/a*sp.eye(6)
        zero(P-block(0,v2/a,-1/a,0))
        zero(P*P+v2/a**2*sp.eye(6))
        direct = (der(Y)-K*der(X))*X.inv()
        zero(direct-der(K))
        zero(direct.subs({n:0,ap:0})-(1-shift)*np/a*sp.eye(6))
        # Common reciprocal flux would have to be constant too.
        flux = M.hstack(a*I,m*I)
        zero(der(flux).subs({n:0,ap:0})-M.hstack(Z,(1-shift)*np*I))
    # For the transfer in conserved flux units the off-diagonal energy
    # block is zero, so the signed optical trace vanishes identically.
    a0 = sp.symbols("a_ref", positive=True)
    transf = block(a0/a,-n/a,0,1)
    Q = transf.T*block(a,n,n,a)*transf
    zero(Q-block(a0*a0/a,0,0,v2/a))
    assert block(0,v2/a,-a/a0**2,0).trace() == 0
    print("All six closed columns, common calibration, cone and derivatives passed.")
    print("Direct, shifted and reflected slopes in units of the held slope: 1, 0, -1.")


def check_control():
    a = R(27741015234702083,48971545556843520)
    c = R(353,68016035495616)
    k = R(829,210)
    a2 = R(2276091220013332213185532171,34696358134056717380664145920)
    path = Path(__file__).resolve().parent/"results"/"phase_logweights.csv"
    rows = []
    if path.exists():
        with path.open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        assert len(rows)==64
    for s in (0,1,10,100):
        np = -c*c/(2*k+s*a2)
        X,S = block(a,0,0,1),block(0,a,-1,0)
        Xp,Sp = block(0,np,0,0),block(np,0,0,0)
        K = S*X.inv()
        D = (Sp-K*Xp)*X.inv()
        zero(D-np/a*sp.eye(6))
        if rows:
            vals = {int(r["cell"]):r for r in rows if int(r["s"])==s}
            assert set(vals)==set(range(16))
            total = 0
            for j,r in vals.items():
                da,db,dc,dd = (int(x) for x in f"{j:04b}")
                twin = 8*(1-db)+4*(1-da)+2*(1-dc)+1-dd
                x = R(r["dlogchi_dp"])
                assert x == -R(vals[twin]["dlogchi_dp"])
                assert R(r["pi_plus"]) == R(vals[twin]["pi_minus"])
                assert x == -R(r["chi_z"])*c/(R(r["chi"])*(2*k+s*a2))
                total += (R(r["pi_plus"])-R(r["pi_minus"]))*x/2
            assert total == D.trace()/6
        print("s =",s,"direct slope =", (D.trace()/6).evalf(14))
    print("Per-cell comparison:", "64 exact rows passed." if rows else "CSV absent, skipped.")


if __name__ == "__main__":
    check_equilibrium()
    check_columns()
    check_control()

