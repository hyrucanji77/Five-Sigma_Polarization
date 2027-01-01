"""JS.26-33. Mathematical controls with no input from sky data.

Run on a copy of revision_338 with the versions in supplement/requirements.txt.
mpmath is installed with SymPy. The only written output is contrast_controls.csv.
"""
import csv
from pathlib import Path
import numpy as np
import sympy as sp
import mpmath as mp
from scipy.integrate import solve_ivp
from scipy.optimize import root, newton


def check(x,y,tol=5e-9):
    np.testing.assert_allclose(x,y,atol=tol,rtol=tol)


def exact():
    j,k,b,r,K,B,D=sp.symbols("J k b r K B D",nonzero=True, real=True)
    for s in (-1,1):
        a=lambda J:s*k*J/(1+k**2*J)
        assert sp.cancel(s*(r/a(r*j)-1/a(j))/(3*(r-1))-k/3)==0
        ratio=a(r*j)/a(j)
        assert sp.cancel((r-ratio)/(r*(ratio-1))-k*k*j)==0
        # Revert t=J f(t) to third order for a general smooth normal law.
        stresses=[]
        for d in (1,-1):
            p=s*d
            A0=p*K
            A1=p*B-K*K
            A2=p*D/2-3*K*B/2
            t=A0*j+A1*A0*j**2+(A1*A1*A0+A2*A0*A0)*j**3
            stresses.append(sp.expand(2*t+t*t))
            # The face and the spatial derivative of a free projection disagree.
            trial=sp.Rational(p,6)
            assert 6*p*trial==1 and 6*p*trial-12*trial**2!=0
        P,M=stresses
        series=s*((K+2*B)*j-K*K*(K+5*B)*j*j)
        residual=sp.expand(2*(P+M)-series*(P-M))
        assert all(residual.coeff(j,i)==0 for i in range(4))
    # Positivity of phase-averaged support stress.
    assert sp.expand((1-2*b+3*b**2)/4-sp.Rational(1,6)-
                     sp.Rational(3,4)*(b-sp.Rational(1,3))**2)==0
    e,x=sp.symbols("e x",real=True)
    law=3*x*e*b*(1+sp.Rational(9,4)*(e**2-b**2)**2)
    assert sp.simplify(sp.diff(law,e).subs({e:1,b:1})-3*x)==0
    assert sp.simplify(sp.diff(law,e,2).subs({e:1,b:1})-54*x)==0
    assert sp.simplify(law.subs(e,b)-3*x*b*b)==0


def solve_layer(xi,s,J,d,u,C=1.):
    # Specify both right waves. Recover the required left wave by integration.
    def state(x,U,V):
        k=xi*(1+2*x)
        e=(C+k*J*(U.conjugate()*V).real/2)/(1+k*k*J*abs(U)**2/2)
        return e,V-k*e*U
    def ode(x,r):
        U,V=r
        e,Z=state(x,U,V)
        Ux=s*u*Z
        return Ux,xi*(1+2*x)*e*Ux-s*u*U
    UR=1+1j*d
    VR=3*xi*UR+1j*s*(1-1j*d)
    sol=solve_ivp(ode,(1,0),[UR,VR],method="DOP853",rtol=6.e-14,atol=2.e-15,
                  dense_output=True)
    assert sol.success
    def traces(x):
        w=1+2*x
        U,V=sol.sol(x)
        e,Z=state(x,U,V)
        h=J*(U.conjugate()*Z).real/2
        pi=J*(abs(U)**2+abs(Z)**2)/4
        check(e-xi*w*h,C)
        check((U.conjugate()*V).imag,0.)
        # Assemble stresses by varying the three separate densities.
        F=w*(e*e-1)/4
        mixed=-w*w*xi*e*h/2
        X=F+mixed-w*pi/2
        N=F+mixed+w*pi/2
        Y=-F+mixed
        tr=X+N+2*Y
        sig=(1.5*(N+X)-Y)/w
        check(tr,4*mixed)
        if C==1.:
            check(sig,e-1.)
        return np.array([e,2*F,X,Y,tr,sig,(Y-X)/w])
    traces(np.linspace(0,1,33))
    return traces


def depth(xi,s,J,u):
    tau=1/(1+(3*xi)**2*J)
    a=s*3*xi*J*tau
    results=[]
    for d in (1,-1):
        q=solve_layer(xi,s,J,d,u)
        h=1.e-4
        grid=1-h*np.arange(5)
        z=q(grid)
        e,S,X,Y,tr,sig,H=z[:,0]
        weights=np.array([25,-48,36,-16,3])/(12*h)
        K=3*weights@(z[2]/(1+2*grid))
        sigp=weights@z[5]
        check(K,a*a+d*a,2.e-7)
        check(sigp,u*a*(tau*tau-1)-2*(1-tau)/3+2*(2*tau-1)*d*a/3,2.e-7)
        check(X,-.75*J*(1+tau))
        check(e,1+d*a)
        check(Y,-3*d*a-2.25*a*a)
        check(H,J*(1+tau*tau)/4-.5*(a*a+2*d*a))
        check(tr,-6*(d*a+a*a))
        results.append([e,S,X,Y,tr,sig,H,K,sigp])
    p,m=np.array(results)
    plus,minus=p+m,p-m
    check(minus[2],0)
    check(-minus[6]/2,a)
    assert plus[6]/2>=J/6-1.e-13
    if xi==0:
        check(minus,0,2.e-7)
        return 0.,1.,p[2]
    check(2*plus[1]/minus[1],a)
    check(4*plus[3]/(3*minus[3]),a)
    check(plus[4]/minus[4],a)
    # Current traction, calibrated by its dark derivative at C=1.
    check(1.5*minus[0]/3,a)
    a_read=plus[7]/minus[7]
    tau_read=.5+.75*minus[8]/minus[5]
    check(a_read,a,5.e-7)
    check(tau_read,tau,5.e-7)
    check(s*(1-tau_read)/(3*a_read),xi,2.e-6)
    return a,tau,p[2]


def four(xi,s,J,u):
    h=.32
    def meter(C,d):
        return 8.7-2.35*solve_layer(xi,s,J,d,u,C)(1.)[1]
    data=np.array([[meter(1+sigma*h,d) for sigma in (1,-1)] for d in (1,-1)])
    D=(data[:,0]-data[:,1])/(2*h)
    L=(data[0]-data[1]).mean()
    a=(D[0]-D[1])/sum(D)
    if xi==0:
        check([a,L],[0,0])
        return 0.
    b=(D[0]-D[1])/L
    check(s*(1-b)/(3*a),xi)
    check(a*a/(b*(1-b)),J)
    return a


def coeff(x,b,xi,case):
    # Three laws with the same dual restriction. The last has K=0 at reference.
    if case==0:
        return 3*xi*x*b,3*xi*b
    if case==1:
        g=1+2.25*(x*x-b*b)**2
        return 3*xi*x*b*g,3*xi*b*(g+9*x*x*(x*x-b*b))
    g=1-(x*x-b*b)/2
    return 3*xi*x*b*g,3*xi*b*(g-x*x)


def face(xi,s,J,C,b,phi,case):
    # Solve the material equation with independently imposed conormal and phase.
    U=1+np.exp(1j*phi)
    V=3*xi*U+1j*s*(1-np.exp(1j*phi))
    def work(e):
        val,der=coeff(e,b,xi,case)
        Z=V-val*U
        return e-C-der*J*(np.conj(U)*Z).real/2
    e=newton(work,C,tol=2.e-14,maxiter=50)
    check(work(e),0.)
    R=s*(V/U-coeff(e,b,xi,case)[0]).real
    return e,R


def null(xi,s,J,case):
    t=np.sqrt(2/3)
    def residual(r):
        x,phi=r
        val,der=coeff(x,t,xi,case)
        U=1+np.exp(1j*phi)
        Z=(3*xi-val)*U+1j*s*(1-np.exp(1j*phi))
        R=s*np.real(Z/U)
        return x-t-der*J*np.real(np.conj(U)*Z)/2,R
    sol=root(residual,[t,0.],tol=1.e-11)
    check(residual(sol.x),[0,0])
    e,phi=sol.x
    assert -np.pi<phi<np.pi
    check(e,t)
    check(-s*np.tan(phi/2),xi)
    def f(c,b,p):
        return face(xi,s,J,c,b,p,case)[1]
    h=4.e-6
    dcb=f(1+h,1+h,0)-f(1-h,1-h,0)
    dp=f(1,1,h)-f(1,1,-h)
    check(-s*dcb/(12*dp),xi,1.e-7)
    return phi


def nonaffine(xi,s,case):
    def read(J,C,d):
        return face(xi,s,J,C,1,d*np.pi/2,case)
    J=.001
    h=2.e-5
    for d in (-1,1):
        e0,R=read(J,1,d)
        dlog=read(J*np.exp(h),1,d)[1]-read(J*np.exp(-h),1,d)[1]
        dC=read(J,1+h,d)[1]-read(J,1-h,d)[1]
        if abs(dC)<1.e-10:
            check(e0,1.)
        else:
            check(1+dlog/dC,e0,1.e-8)


def high_precision():
    # Independent exact-root calculation at small positive drive.
    with mp.workdps(75):
        def stress(J,d):
            def residual(t):
                e=1+t
                g=1+mp.mpf(9)/4*(e*e-1)**2
                return t-3*J*(g+9*e*e*(e*e-1))*(d+3-3*e*g)
            v=mp.findroot(residual,0)
            return v*(2+v)
        def a(J):
            p,m=stress(J,1),stress(J,-1)
            return 2*(p+m)/(p-m)
        j=mp.mpf('1.e-18')
        observed=(2/a(2*j)-1/a(j))/3
        assert abs(observed-mp.mpf(91)/1369)<mp.mpf('1.e-13')
        return mp.nstr(observed,12)


def main():
    if not __debug__:
        raise RuntimeError("Use Python with assertions enabled.")
    exact()
    print("Symbolic series, support bound, free projection and inverse identities passed.")
    rows=[]
    for xi in (-1.,-.5,0.,.5,1.):
        for s in (-1,1):
            angles=[null(xi,s,.006,case) for case in (0,1,2)]
            check(angles,angles[0])
            for case in (0,1,2):
                nonaffine(xi,s,case)
            levels=[]
            for J in (1/9,2/9):
                a,b,X=depth(xi,s,J,2.)
                check(four(xi,s,J,2.),a)
                levels.append((a,b,X))
            (a1,b1,x1),(a2,b2,x2)=levels
            if xi!=0.:
                check(s*(2/a2-1/a1)/3,xi)
                assert 1<a2/a1<2
            rows.append([xi,s,*[f"{val:.11f}" if abs(val)>1.e-12 else "0.00000000000"
                        for val in (a1,a2,b1,b2,x1,x2,angles[0])]])
    print("20 intensity and channel cases passed for depth, traction and four readings.")
    print("30 finite nulls and 30 local derivative ratios passed for three optical laws.")
    print("60 conormal and fractional intensity checks passed, including zero sensitivity.")
    print("Nonlinear apparent unit-slope limit at small drive:",high_precision())
    print("Synthetic controls only. A physical coefficient has not been inferred.")
    with Path(__file__).with_name("contrast_controls.csv").open("w",newline="") as fp:
        w=csv.writer(fp,lineterminator="\n")
        w.writerow(["trial_xi","s","a1","a2","tau1","tau2","X1","X2","null_phase_rad"])
        w.writerows(rows)


if __name__=="__main__":
    main()
