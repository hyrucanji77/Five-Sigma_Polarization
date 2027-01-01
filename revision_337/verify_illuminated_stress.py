"""Version 3.37, JS.18–JS.25. Mathematical controls, no fitted data.

Run in this directory with the versions in supplement/requirements.txt.
All electric amplitudes are in the fixed laboratory circular vector.
"""
from pathlib import Path
import csv
import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from numpy.polynomial.legendre import leggauss

if not __debug__:
    raise RuntimeError("Use Python without -O to run the assertions.")


def check(x, y, tol=4e-9):
    np.testing.assert_allclose(x, y, rtol=tol, atol=tol)


def symbolic():
    j, k, w, E, A, D, B, H = sp.symbols("j k w E A D B H", real=True)
    # E,A,D,B,H denote slopes of e, metric factor, volume, weight and h.
    e, g, d, c = 1+j*E, 1+j*A, 2/w+j*D, 1+j*B
    shear = c*(g*e**2-1/g)/d
    flux = c*g*e-2*k*j*H/d
    derivative = lambda f: sp.simplify(sp.diff(f,j).subs(j,0))
    assert sp.simplify(derivative(shear)/w-E-A) == 0
    assert sp.simplify(derivative(shear)/w-derivative(flux)+B-w*k*H) == 0
    # Free q variation at fixed optical two-form.
    y, X, Y, a, b = sp.symbols("y X Y a b",positive=True)
    L = (y**2*b**2+y**(-2))/2+(X/y-y*Y)/2
    proj = (y*sp.diff(L,y)).subs(b,a/y**2)
    assert sp.simplify(proj-(a**2-1)/y**2+(X+y**2*Y)/(2*y)) == 0
    # Free projection and the two standing-wave gradients at the inner exit.
    v,s,z,u = sp.symbols("v s z u",real=True)
    shape = (sp.Rational(1,2)+k**2*v**2)/2-(3-2*v)*k**2*v
    assert sp.diff(shape,v).subs(v,0) == -3*k**2
    for sign in [-1,1]:
        for phase in [-1,1]:
            grad = -2*k*sign*phase+3*k*sign*(u**2-(u**2+2*sign*u*k))/(-u)
            assert sp.simplify(grad-(6*k**2-2*sign*phase*k)) == 0
    # Global bound for the fixed-flux propagation, with common phase removed.
    q,p,r=sp.symbols("q p r",real=True)
    den=1+j*r*r*q*q/2
    Z=(p-r*q)/den
    theta=r+j*r*r*q*Z/2
    energy=(q*q+(p-r*q)**2/den)/2
    assert sp.cancel(sp.diff(energy,p)-Z)==0
    assert sp.cancel(sp.diff(energy,q)-q+theta*Z)==0
    assert sp.cancel(sp.diff(energy,r)+q*Z+j*r*q*q*Z**2/2)==0
    # Two relative levels, arbitrary nonzero detector gain at each level.
    rho = sp.Symbol("rho",positive=True)
    for sign in [-1,1]:
        def contrast(J):
            def meas(p):
                x = (1+3*k*J*(6*k+2*sign*p)/2)/(1+9*k**2*J)
                return B+D*3*(x**2-1)/2
            return sp.cancel(2*(meas(1)+meas(-1)-2*B)/(meas(1)-meas(-1)))
        assert sp.cancel(sign*(rho/contrast(rho*j)-1/contrast(j))/(3*(rho-1))-k)==0


def F(z):
    return np.sinc(np.sqrt(np.asarray(z,dtype=complex))/np.pi).real


x, weights = leggauss(96)
x, weights = (x+1)/2,weights/2
v,w = 1-x,1+2*x
avg = lambda f: weights@f


def integrate(fun, init):
    sol=solve_ivp(fun,(1.,0.),np.array(init,dtype=complex),method="DOP853",
                  dense_output=True,rtol=1.e-13,atol=2.e-15)
    assert sol.success
    return sol.sol


def weak(u,k,s,m=1.,phase=0,flat=False):
    # Integrate (U,V) from the outer right lead to the outer left lead.
    # Coefficients inside vary with m, lead coefficients never do.
    left,right=(2.,2.) if flat else (1.,3.)
    A=1+1j*phase
    B=k*right*A+1j*s*(1-1j*phase)
    def ode(X,y):
        U,V=y
        theta=k*m*(2 if flat else 1+2*X)
        Ux=s*u*(V-theta*U)
        return Ux,theta*Ux-s*u*U
    sol=integrate(ode,[A,B])
    U,V=sol(0)
    inc=(U+(V-k*left*U)/(1j*s))/2
    return sol,inc,U-inc


def work(u,k,s):
    z=u*u+2*s*u*k
    I=avg(v*v*F(v*v*z)**2)
    target=-1.5*k*k*(F(z)**2+2*I)
    sol,inc,refl=weak(u,k,s)
    U,V=sol(x)
    Z=V-k*w*U
    h=(U.conj()*Z).real/2
    pi=(abs(U)**2+abs(Z)**2)/4
    check(pi,.5+k*k*v*v*F(v*v*z)**2)
    check(k*h,k*k*v*F(4*v*v*z))
    Cdot=-avg(k*w*h)
    check(3*Cdot,target)
    # Inhomogeneous metric and weight responses are arbitrary diagnostics.
    Adot=np.cos(3*x)+.1*s
    cdot=x*x-.25*x
    Cr=Cdot+avg(Adot+cdot)
    edot=Cr-Adot-cdot+k*w*h
    shear=Adot+edot
    H=pi/2-shear
    check(avg(edot),0.)
    check(avg(Adot+H)-.25,k*k*I/2)
    check(pi/2-k*w*h,.25+(pi-.5)/2-w*k*k*v*F(4*v*v*z))
    # Single-side scattering data at fixed leads, differenced in the mean.
    def data(m):
        _,p,q=weak(u,k,s,m=m)
        return np.array([q/p,1/p,p,p+q])
    r,t=refl/inc,1/inc
    check(abs(r)**2+abs(t)**2,1.)
    step=2.e-4
    dr,dt,dP,dR=(data(1-2*step)-8*data(1-step)+8*data(1+step)-data(1+2*step))/(12*step)
    Q=(r.conjugate()*dr+t.conjugate()*dt).imag
    check(3*Q/(2*u*abs(t)**2),target,1.e-7)
    check(Q,(-s*k/2)*(3*abs(t)**2-abs(1+r)**2-2*avg(abs(U*t)**2)),1.e-7)
    check(dP.imag*u*s+k*dR.imag,0.,2.e-7)
    if abs(dR.imag)>1.e-5:
        check(-s*u*dP.imag/dR.imag,k,2.e-7)
    if k==0:
        check([dP.imag,dR.imag],[0.,0.])
    if u==2 and k==1 and s==-1:
        check([Q,dP.imag,dR.imag],[-5/3,-2/3,-4/3])
    return target,Q,k*k*I/2


def phase_tests(u,k,s):
    grad=[]
    for p in [1,-1]:
        sol,_,_=weak(u,k,s,phase=p)
        def source(vv):
            W=3-2*vv
            U,V=sol(1-vv)
            return k*W*(U.conj()*(V-k*W*U)).real/2
        # Fourth-order inward difference of the mean-constrained profile.
        mean=avg(source(v))
        h=1.e-4
        g=np.array([-25,48,-36,16,-3])@(source(np.arange(5)*h)-mean)/(12*h)
        check(g,6*k*k-2*s*p*k,3.e-7)
        grad.append(g)
        sol,_,_=weak(np.pi/2,k,s,phase=p,flat=True)
        U,V=sol(x)
        Z=V-2*k*U
        check(U,(1+1j*p)*(np.cos(np.pi*v/2)-p*np.sin(np.pi*v/2)))
        h=(U.conj()*Z).real/2
        check(h,s*p*np.cos(np.pi*v))
        check(avg(h),0.)
        a,b=sol(1)
        check(2*k*((a.conjugate()*(b-2*k*a)).real-2*avg(h)),4*s*p*k)
    if k!=0:
        check(-s*sum(grad)/(3*(grad[0]-grad[1])),k,2.e-7)
    else:
        check(grad,[0.,0.])


def loaded(u,k,s,p,J,C):
    # Output is the actual reciprocal kinetic stress and the mean.
    # J is the squared amplitude of the right-going wave in the right lead.
    def e(X,U,V):
        a=k*(1+2*X)
        return (C+a*J*(U.conjugate()*V).real/2)/(1+J*a*a*abs(U)**2/2)
    def rhs(X,y):
        U,V,Q=y
        B=e(X,U,V)
        theta=k*(1+2*X)*B
        Ux=s*u*(V-theta*U)
        return Ux,theta*Ux-s*u*U,B
    A=1+1j*p
    sol=integrate(rhs,[A,3*k*A+1j*s*(1-1j*p),0])
    U,V,Q=sol(x)
    B=e(x,U,V)
    W=V-k*w*B*U
    check(B-k*w*J*(U.conj()*W).real/2,C)
    check(s*(U.conj()*V).imag,1-p*p)
    check(avg(B),-sol(0)[2].real)
    U,V,_=sol(1)
    return 1.5*(e(1,U,V)**2-1),avg(B)


def clamped(k,s,target):
    def value(j):
        f=lambda c:loaded(2.,k,s,0,j,c)[1]-1
        c=brentq(f,.95,1.05,xtol=1.e-15)
        stress,mean=loaded(2.,k,s,0,j,c)
        check(mean,1.)
        return stress
    h=.0001
    deriv=np.array([48,-36,16,-3])@np.array([value(n*h) for n in range(1,5)])/(12*h)
    check(deriv,target,2.e-7)


def two_levels(k,s):
    def measure(j,offset,gain):
        minus,plus=[offset+gain*loaded(2.,k,s,p,j,1.)[0] for p in [-1,1]]
        if k==0:
            check([minus,plus],[offset,offset])
            return 0.
        a=2*(plus+minus-2*offset)/(plus-minus)
        check(a,3*s*k*j/(1+9*k*k*j))
        return a
    a1=measure(1/9,5.,-2.5)
    a2=measure(2/9,-4.,1.7)
    if k!=0:
        check(s*(2/a2-1/a1)/3,k)
    return a1,a2


def main():
    symbolic()
    print("Exact metric and conormal derivatives, shear projection and finite inversion passed.")
    for j in (.0001,.01,.4,2.):
        y=brentq(lambda q:q**3-1/q-j/2,1,3,xtol=1.e-15)
        check(y**4-1,j*y/2)
        check(y**2-1,j*y/(2*(y*y+1)))
        if j<.001:
            check(np.log(y)/j,1/8,1.e-5)
            check(1.5*(y*y-y**-2)/j,.75,2.e-5)
    rows=[]
    for u in (.7,2.,2.9):
        for k in (-1.,-.4,0.,.4,1.):
            for s in (-1,1):
                target,Q,M=work(u,k,s)
                phase_tests(u,k,s)
                if u==2:
                    clamped(k,s,target)
                    a1,a2=two_levels(k,s)
                    rows.append([int(u),k,s,*[f"{v:.10f}" if abs(v)>1.e-10 else "0.0000000000"
                                             for v in (target,Q,M,a1,a2,8*s*k)]])
    print("30 weak problems passed for the stress, integrated balance and fixed-lead work.")
    print("30 phase pairs passed on each of the ramp and flat profiles.")
    print("10 finite sequences with prescribed mean recovered the exit derivative.")
    print("10 fixed-conormal comparisons passed at two levels with different detector gains.")
    print("All numbers are controls. No universal slope inferred from these tests.")
    with Path(__file__).with_name("stress_controls.csv").open("w",newline="") as f:
        writer=csv.writer(f,lineterminator="\n")
        writer.writerow(["u_ramp","trial_xi","s","dS_exit_over_Tstar","Q_m","M_excess",
                         "a1_flux","a2_flux","flat_phase_contrast_at_pi_over_2"])
        writer.writerows(rows)


if __name__=="__main__":
    main()
