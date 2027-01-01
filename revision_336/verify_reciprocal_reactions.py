"""Normalized reciprocal reactions. All inputs are synthetic controls.
Run in this directory with the packages in supplement/requirements.txt.
The optional corpus files and previous programs are not needed.
"""
from pathlib import Path
import csv
import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from numpy.polynomial.legendre import leggauss

if not __debug__:
    raise RuntimeError("Assertions must be enabled.")


def check(x, y, tol=4e-9):
    np.testing.assert_allclose(x, y, atol=tol, rtol=tol)


def symbolic():
    # Reciprocal and mixed stresses in units T_star.
    w, e, c, de, dw = sp.symbols('w e c de dw')
    delta = lambda t: sp.diff(t,w)*dw+sp.diff(t,e)*de
    F = w*(e**2-1)/4
    P = -w*e*(e-c)/2
    L, T = F+P,-F+P
    assert sp.simplify((3*L-T)/w-(e*c-1)) == 0
    assert sp.simplify(4*L/w-(c**2-1-(e-c)**2)) == 0
    div = w/2*delta(2*L/w)+dw/(4*w)*4*P
    assert sp.simplify(div-(c-e)*delta(w*e)/2) == 0
    # Off-dual extension and balanced derivative.
    b = sp.Symbol('b')
    for j in (0,1,2):
        q = w*e*b*(2*b**2/(e**2+b**2))**j
        assert sp.diff(q,e).subs({e:1,b:1}) == (1-j)*w
        assert sp.diff(q,b).subs({e:1,b:1}) == (1+j)*w
    # Phase curvature from independent Taylor expansion of transmission.
    u, k = sp.symbols('u k',real=True)
    def phase2(s):
        z = u*u+2*s*u*k
        inv = 1-z/2+z*z/24-sp.I*(u+s*k)*(1-z/6+z*z/120)
        return -sp.im(sp.diff(sp.diff(inv,u)/inv,u).subs(u,0).expand(complex=True))
    formula = 4*k**3*(9+4*k*k)/(45*(1+k*k)**2)
    assert sp.simplify(phase2(1)-phase2(-1)-formula)==0
    assert sp.simplify(sp.diff(formula,k)-4*k**2*(27+11*k*k+4*k**4)/(45*(1+k*k)**3))==0
    # Tail derivative used for the global log-ratio proof.
    a = sp.Symbol('a',positive=True)
    H = 1+sp.sin(a)**2-sp.sin(2*a)/(2*a)
    Q = sp.diff(H/a**2,a)*a/(2*H)
    assert sp.trigsimp(2*a*H*Q-((1+3/(2*a*a))*sp.sin(2*a)-3/a))==0


def F(z):
    return np.sinc(np.sqrt(np.asarray(z,dtype=complex))/np.pi).real


xg, wg = leggauss(96)
xg, wg = (xg+1)/2, wg/2


def G(z):
    return F(z)**2 + 2*wg@(xg**2*F(z*xg**2)**2)


def invert_ratio(u,ratio):
    # Root finder takes records only. Bracket for the finite test suite.
    def fun(k):
        return np.log(G(u*u-2*u*k))-np.log(G(u*u+2*u*k))-np.log(ratio)
    return brentq(fun,-100.,100.,xtol=5e-14)


def invert_shape(u,records):
    # Input is the measured shear response divided by w at x=1,3/4,1/2.
    # A position-independent offset and a gain per polarization may differ.
    valid = []
    for s,record in records.items():
        y0,y1,y2 = record
        p = (y1-y0)/2.5
        q = (y2-y0)/2
        # Numerical masking of an exactly blind channel in synthetic tests only.
        if abs(p) > 1.e-10:
            valid.append((q/(2*p),s))
    if not valid:
        return 0.
    r,s = max(valid)
    z = 4*np.arccos(r)**2 if r<=1 else -4*np.arccosh(r)**2
    return -s*(u*u-z)/(2*u)


def transfer(u,k,s):
    z = u*u+2*s*u*k
    t = 1/(np.cos(np.sqrt(complex(z)))-1j*(u+s*k)*F(z))
    return 1j*s*k*F(z)*t,t


def field(u,k,s):
    # Backwards, unit transmitted amplitude. Do not use JS.6 or its kernel.
    # Last two components evolve the coefficient derivative with respect to u.
    z = u*u+2*s*u*k
    def ode(x,v):
        U,D,dU,dD = v
        return [D,-z*U,dD,-z*dU-2*(u+s*k)*U]
    ode_sol = solve_ivp(ode,[1.,0.],[1+0j,1j*u,0j,1j],method="DOP853",
                        dense_output=True,atol=1.e-14,rtol=3.e-13)
    assert ode_sol.success
    A,B,Au,Bu = ode_sol.sol(0.)
    inc = (A+B/(1j*u))/2
    inc_u = (Au+Bu/(1j*u)-B/(1j*u*u))/2
    r,t = A/inc-1,1/inc
    check((r,t),transfer(u,k,s))
    U,D,_,_ = ode_sol.sol(xg)
    w = 1+2*xg
    Bmag = D/(s*u)
    cross = (np.conj(U)*Bmag).real/2
    load = wg@(k*w*cross)
    # This is the complete linearized constrained reciprocal solve.
    de = k*w*cross-load
    check(wg@de,0.)
    check(-load,de-k*w*cross)
    # Local stress, integrated reaction and the energy-delay identities.
    pressure = (abs(U)**2+abs(Bmag)**2)/4
    dpressure = (np.conj(U)*D-np.conj(D)*z*U/u**2).real/2
    check(dpressure,-2*k*cross)
    check(-wg@(w*dpressure)/2,load)
    check(pressure-.5,abs(U-D/(1j*u))**2/4)
    T = abs(t)**2
    P = abs(r)**2
    check(T+P,1.)
    check(load,P/(2*T)+wg@(pressure-.5))
    tau = -(inc_u/inc).imag
    check(tau,2*T*(wg@pressure))
    check(load,(tau+2*P-1)/(2*T))
    check(load,k*k*G(z)/2)
    # Analytic reciprocal-carrier alternative theta=k p (1+X-Y_b).
    # Two separately conjugate loads average back to the common value.
    Le = wg@(k*w*(1+w)*cross)
    Lb = wg@(k*w*(1-w)*cross)
    check((Le+Lb)/2,load)
    if u==2 and k==1 and s==-1:
        check(Le,7/3)
    # Three points of the source shear record.
    points = np.array([1.,.75,.5])
    U,D,_,_ = ode_sol.sol(points)
    rho = k*(1+2*points)*(np.conj(U)*D).real/(2*s*u)-load
    check(rho[0],-load)
    d = 1-points
    check(rho+load,k*k*(1+2*points)*d*F(4*z*d*d))
    return load,rho,P,tau


def finite_collar(k,s,u):
    # Independent finite-load solve using transmitted amplitude as control.
    # The exit V/U is fixed by the unloaded right lead. The prescribed mean
    # determines C by shooting. No incident field is specified a second time.
    def calc(q):
        def data(x,y,c):
            U,V,Z = y
            w = 1+2*x
            e = (c+k*w*q*(U.conjugate()*V).real/2)/(1+q*k*k*w*w*abs(U)**2/2)
            return U,V,e,k*w*e
        def solve(c):
            def ode(x,y):
                U,V,e,theta = data(x,y,c)
                Ux = s*u*(V-theta*U)
                return [Ux,theta*Ux-s*u*U,e]
            return solve_ivp(ode,[1.,0.],[1+0j,3*k+1j*s,0j],method='DOP853',
                             dense_output=True,rtol=2e-13,atol=1e-15)
        c = brentq(lambda c:solve(c).y[2,-1].real+1, .7,1.3,xtol=1e-14)
        sol = solve(c)
        assert sol.success
        U,V,e,theta = data(xg,sol.sol(xg),c)
        er = data(1,sol.sol(1.),c)[2]
        check(c,er+4.5*k*k*q*(er-1))
        check(wg@e,1.)
        w = 1+2*xg
        Fxx = w*(e**2-1)/4
        iso = -w*e*(e-c)/2
        check(wg@((3*(Fxx+iso)-(-Fxx+iso))/w),c-1)
        check(s*(U.conj()*V).imag,1.)
        # Exit shear normalized by w T_star
        return np.array([c-1,(er*er-1)/2])
    h = 0.00008
    a,b,c = [calc(j*h) for j in (1,2,3)]
    recovered = -(3*a-1.5*b+c/3)/h
    check(recovered,k*k*G(u*u+2*s*u*k)/2,4.e-7)


def run():
    symbolic()
    print('Exact stress, divergence, dual variations, phase and kernel identities passed.')
    controls = [(u,k) for u in (0.3,1.,2.,3.1) for k in (-2.,-1.,-.15,0.,.15,1.,2.)]
    # A half-wave transparency, a spatial sample node and a high oscillatory channel.
    controls += [(2.,(np.pi**2-4)/4),(2.,np.pi**2-1),(2.,-10.)]
    rows = []
    for u,k in controls:
        records,obs = {},{}
        for s in (-1,1):
            L,rho,P,tau = field(u,k,s)
            records[s] = (2.5+s)*rho+0.375*s
            obs[s,1] = (2.5+s)*3*L
            Lrev,_,_,_ = field(u,-k,s)
            obs[s,-1] = (2.5+s)*5*Lrev
            if u==2. and abs(k)<=1:
                rows.append([int(k) if k==int(k) else k,s,L,P,tau])
        check(invert_shape(u,records),k,1e-7)
        if k:
            R = np.sqrt(obs[-1,1]*obs[1,-1]/(obs[1,1]*obs[-1,-1]))
            check(invert_ratio(u,R),k,1e-8)
        else:
            check(list(obs.values()),0.)
    print('31 two-polarization profiles passed, including cutoff, transparency, a sample node and zero.')
    print('27 nonzero signed inversions passed with unequal factorizable gains.')
    for k in (-1.,0.,1.):
        for s in (-1,1):
            finite_collar(k,s,2.)
    print('Six finite-drive derivative tests passed using the reciprocal exit shear and boundary work.')
    print('Fixed mathematical controls only. No measured or inferred physical coupling.')
    with Path('reaction_controls.csv').open('w',newline='') as f:
        writer = csv.writer(f,lineterminator='\n')
        writer.writerow(['trial_kappa','s','normalized_load','P','phase_slope','u'])
        for k,s,L,P,tau in rows:
            writer.writerow([k,s,*(f'{(v if abs(v)>1e-12 else 0.):.10f}' for v in [L,P,tau]),2])


if __name__ == '__main__':
    run()
