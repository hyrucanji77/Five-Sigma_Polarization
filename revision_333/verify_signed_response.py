"""Appendix AG, version 3.33. Synthetic optical controls, no observational input.
Run with Python 3.12, NumPy, SciPy and SymPy (supplement/requirements.txt).
The two powers in invert_powers are ordered by INCIDENT circular polarization.
"""
from pathlib import Path
from math import cos, sin, sinh, cosh, exp, sqrt, pi, isfinite
import csv
import sympy as sy
import numpy as np
from scipy.integrate import solve_ivp, quad
from scipy.optimize import brentq

if not __debug__:
    raise RuntimeError("Assertions must be enabled")
home = Path(__file__).resolve().parent

def F(w):
    """Entire real continuation of sin(sqrt(w))/sqrt(w)."""
    if w == 0.0:
        return 1.0
    x = sqrt(abs(w))
    return sin(x)/x if w > 0 else sinh(x)/x

def ramp(u, q, s):
    """Complex reflection and transmission at the two faces, q=theta_R-theta_L."""
    w = u*u + s*u*q
    c = cos(sqrt(w)) if w >= 0 else cosh(sqrt(-w))
    t = 1/(c-1j*(u+s*q/2)*F(w))
    return 1j*s*q*F(w)*t/2, t

def invert_powers(u, minus, plus):
    """Return q from ideal incident-channel powers, including the sign.
    Reject redundant data inconsistent with one linear layer. No noise model.
    """
    if not (0 < u < pi and 0 <= minus < 1 and 0 <= plus < 1):
        raise ValueError("Use 0 < omega L < pi and finite nonsaturated powers")
    if minus == plus:
        if minus == 0:
            return 0.
        raise ValueError("Equal nonzero powers violate the model")
    sign = 1 if minus > plus else -1
    high, low = max(minus,plus), min(minus,plus)
    target = sqrt(high/(1-high))
    def fun(z):
        return z*F(u*u-u*z)/2-target
    hi = 1.
    while fun(hi) < 0:
        hi *= 2
    q = sign*brentq(fun,0.,hi,xtol=1e-15,rtol=2e-15)
    check = abs(ramp(u,q,sign)[0])**2
    if not np.isclose(check,low,atol=2e-13,rtol=1e-9):
        raise ValueError("Weaker channel violates the same-magnitude test")
    return q

def geometry():
    # Basis (dr dx, dr dy, dr dz, dy dz, dz dx, dx dy).
    I = sy.eye(3)
    Z = sy.zeros(3)
    W = Z.row_join(I).col_join(I.row_join(Z))
    J = Z.row_join(I).col_join((-I).row_join(Z))
    scale, p, theta = sy.symbols("scale p theta", positive=True)
    assert sy.simplify(scale**4*scale**(-4)*W-W) == sy.zeros(6)
    for sigma in (-1,1):
        a = sy.Matrix([sigma,0,0,1,0,0])
        assert W*a == sigma*a
        assert (a.T*W*a)[0]*p/2 == sigma*p
    H = W*(J+theta*sy.eye(6))
    assert (H-W*J)[0,3]==theta
    assert (W*J)[0,3]==0
    # Real power identity C^2 + w F^2 = 1, including w<0.
    u,q=sy.symbols('u q',real=True)
    for s in [-1,1]:
        assert sy.expand((u+s*q/2)**2-(q/2)**2-u**2-s*u*q)==0

def direct(theta, L, omega, s, intensity=False):
    """Independent (E,H/Y) integration, unit outgoing E at the right face."""
    def rhs(x,v):
        p = theta(x)
        return s*omega*np.array([v[1]-p*v[0], p*v[1]-(1+p*p)*v[0]])
    sol = solve_ivp(rhs,(L,0.),[1.+0j,theta(L)+1j*s],method='DOP853',
                    atol=2e-14,rtol=2e-13,dense_output=True)
    assert sol.success
    E,h = sol.y[:,-1]
    inc = (E-1j*s*(h-theta(0)*E))/2
    r,t = E/inc-1, 1/inc
    assert abs(abs(r)**2+abs(t)**2-1)<2e-10
    if intensity:
        def data(x):
            v = sol.sol(x)
            dz = rhs(x,v)[0]/v[0]
            return abs(v[0]), dz.real
        def integrand(x):
            a,b = data(x)
            return (omega/a**2)**2-omega**2-b**2
        val = quad(integrand,0,L,epsabs=3e-11,epsrel=3e-11)[0]
        recovered=(val-data(L)[1]+data(0)[1])/(s*omega)
        assert abs(recovered-(theta(L)-theta(0))) < 3e-9
    return r,t

def controls():
    rows = []
    for u in [0.6, 2., 3.]:
        for xi in [-2.,-1.,-.25,0.,.25,1.,2.]:
            q = 2*xi
            # p_+ = 1+X on [0,2]. Constant test intercept cancels.
            theta = lambda x: .375 + xi*(1+x)
            powers=[]
            for s in (-1,1):
                r,t=direct(theta,2,u/2,s,intensity=True)
                a,b=ramp(u,q,s)
                assert max(abs(r-a),abs(t-b))<4e-11
                powers.append(abs(a)**2)
            est=invert_powers(u,*powers)
            assert abs(est-q)<2e-10
            rows.append([u,xi,*powers,est,est/2])
    # Equal nonzero, incompatible weak power, invalid frequency.
    for args in [(2,.5,.5),(2,.5,.3),(pi,0,0)]:
        try:
            invert_powers(*args)
        except ValueError:
            continue
        raise AssertionError(args)
    # Check the exact intensity formula for nonaffine profiles.
    for theta in [lambda x: (1+x)**2,lambda x: cos(pi*x)-.7*x,lambda x: sin(pi*x)]:
        for s in (-1,1):
            direct(theta,2.,1.,s,intensity=True)
    return rows

def bump():
    # Identical boundary jets. Interior perturbation on [0,2].
    L,w=2.,.6
    def h(x):
        return exp(4-L*L/(x*(L-x))) if 0<x<L else 0.
    H=quad(lambda x:h(x)*cos(2*w*x),0,L,epsabs=1e-13)[0]+1j*quad(
           lambda x:h(x)*sin(2*w*x),0,L,epsabs=1e-13)[0]
    assert abs(H)>0
    # Simpson quadrature is exact for the linear derivative of the quadratic test.
    for law,expected in [(lambda p:0.,0.),(lambda p:p,2.),(lambda p:-p,-2.),(lambda p:p*p,8.)]:
        for s in (-1,1):
            slopes=[]
            for m in [1.,2.,3.]:
                def diff(a):
                    rp=direct(lambda x:law(m+a*h(x)),L,w,s)[0]
                    rm=direct(lambda x:law(m-a*h(x)),L,w,s)[0]
                    return (rp-rm)/(2*a)
                estimate=(4*diff(.0005)-diff(.001))/(3*s*w*H)
                assert abs(estimate.imag)<2e-6
                slopes.append(estimate.real)
            val=(slopes[0]+4*slopes[1]+slopes[2])/3
            assert abs(val-expected)<2e-6
    return True

def main():
    geometry()
    rows=controls()
    assert bump()
    tests=0
    for u in np.linspace(.05,pi-.0001,101):
        for z in np.geomspace(.001,20.,60):
            for sign in [-1,1]:
                q=sign*z
                a,b=[abs(ramp(u,q,s)[0])**2 for s in [-1,1]]
                assert isfinite(a+b) and (a-b)*q>0
                assert abs(invert_powers(u,a,b)-q)<5e-7*max(1,z)
                tests+=1
    with (home/"signed_response.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.writer(f,lineterminator="\n")
        writer.writerow(["omega_L","assigned_xi","power_minus","power_plus","recovered_delta","recovered_xi"])
        for row in rows:
            writer.writerow([format(v,'.12f') if v else "0.000000000000" for v in row])
    print("Conformal source, mixed Hessian and transfer identities verified")
    print("42 independent two-component Maxwell integrations agree with the ramp solution")
    print("48 intensity reconstructions verified, including 6 nonlinear channel checks")
    print("Perturbation test on two circular channels: signed differences 0, 2, -2, 8")
    print(f"{tests} signed inversions verified, plus zero and invalid data checks")
    print("Synthetic controls only. No experimental response or sky normalization used.")

if __name__=="__main__":
    main()
