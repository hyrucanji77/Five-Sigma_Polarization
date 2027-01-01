"""What Does a Five-Sigma Polarization Rotation Identify? Version 3.39.

Verification 63. Sections JS.34 to JS.43. Synthetic probes only.
Uses numpy, scipy and sympy. Run with assertions enabled. The script
rewrites phase_controls.csv beside itself. J=0 denotes the weak limit.
"""
from pathlib import Path
import csv
import math

import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq


def spectrum_shot(u, s, xi, J, nonlinear=False, inspect=False):
    """Shoot the original first-order curls, not the shifted oscillator.

    In the right lead the two electric amplitudes are equal to one in
    units of the incident amplitude. J=0 denotes the weak-field limit.
    No frequency difference, mode number or cutoff enters this solve.
    """
    def local(w, Q, P):
        k = xi*w
        if not nonlinear:
            e = (1+0.5*J*k*Q*P)/(1+0.5*J*k*k*Q*Q)
            return k*e, P-k*e*Q
        # Smooth branch through e=1, with b=C=1 and fixed lead coefficients.
        # Theta=xi*w*e*[1+w^2*(e^2-1)^2/4]. Solve the material equation
        # e-1=J Theta_e Q(P-Theta Q)/2 in each evaluation of the curls.
        e = 1.
        for _ in range(14):
            z = e*e-1
            g = 1+0.25*w*w*z*z
            theta = k*e*g
            K = k*(g+w*w*e*e*z)
            B = k*w*w*e*(5*e*e-3)
            Z = P-theta*Q
            residual = e-1-0.5*J*K*Q*Z
            if abs(residual) <= 8.e-16:
                return theta, Z
            tangent = 1-0.5*J*Q*(B*Z-K*K*Q)
            assert tangent > 0.
            e -= residual/tangent
        raise ArithmeticError("The local material solve did not converge.")

    def ode(x, y):
        Q, P = y
        theta, Z = local(1+2*x, Q, P)
        Qx = s*u*Z
        return Qx, theta*Qx-s*u*Q

    sol = solve_ivp(ode, (1., 0.), (2., 6*xi), method="DOP853",
                    rtol=3.e-14 if nonlinear else 2.e-12,
                    atol=2.e-15 if nonlinear else 3.e-14,
                    dense_output=inspect)
    assert sol.success
    Q0, P0 = sol.y[:, -1]
    # A_L - B_L = -i s (P0 - xi Q0) at the fixed exterior reference plane.
    residual = P0-xi*Q0
    if not inspect:
        return residual
    x = np.linspace(0., 1., 1001)
    Q, P = sol.sol(x)
    signs = np.sign(Q[abs(Q)>1.e-9])
    nodes = int(np.count_nonzero(np.diff(signs)))
    A = (Q0-1j*s*residual)/2
    B = (Q0+1j*s*residual)/2
    assert abs(A) > 0. and abs(abs(A)-abs(B)) < 1.e-11
    return residual, nodes, A, B, Q, P


def spectrum_scan(s, xi, J):
    """Scan each channel separately. Count electric nodes only after shooting."""
    f = lambda u: spectrum_shot(u, s, xi, J)
    roots = {}
    lo = 0.093
    flo = f(lo)
    # A fixed mesh chosen for these controls, not a completeness proof.
    for hi in np.arange(0.493, 18., 0.4):
        fhi = f(hi)
        if flo*fhi < 0:
            u = brentq(f, lo, hi, xtol=1.e-13, rtol=2.e-14)
            err, n, A, B, Q, P = spectrum_shot(u, s, xi, J, inspect=True)
            assert abs(err) < 3.e-10 and abs(A-B) < 3.e-10
            assert n not in roots
            roots[n] = (u, A.real)
            if n == 0:
                assert np.max(abs(Q-2)) < 2.e-10
                assert np.max(abs(P-xi*(1+2*np.linspace(0., 1., Q.size))*Q)) < 2.e-10
            elif J > 0:
                assert abs(A) > 1.
            if {1,2,3}.issubset(roots):
                return roots
        lo, flo = hi, fhi
    raise ArithmeticError("Three oscillatory resonances were not located.")


def nonlinear_spectrum_check():
    """Second-order departure of the first positive-mode frequency gap."""
    xi = .35
    def integrand(x):
        w = 1+2*x
        K, B = xi*w, 2*xi*w**3
        Q, Qx = -2*math.cos(math.pi*x), 2*math.pi*math.sin(math.pi*x)
        return K*K*B*(Q*Qx)**3
    integral = quad(integrand, 0., 1., epsabs=1.e-11, epsrel=1.e-12)[0]
    # Integral of Q^2 is two for the present normalization.
    predicted = -3*integral/(8*math.pi**2)
    estimates = []
    for J in (2.e-4, 1.e-4, 5.e-5, 2.5e-5):
        roots = {}
        for s in (-1,1):
            f = lambda u: spectrum_shot(u, s, xi, J, nonlinear=True)
            u = brentq(f, 2.6, 3.9, xtol=8.e-15, rtol=1.e-15)
            err, nodes, *_ = spectrum_shot(u, s, xi, J, nonlinear=True, inspect=True)
            assert abs(err) < 3.e-11 and nodes == 1
            roots[s] = u
        estimates.append((roots[-1]-roots[1]-2*xi)/(J*J))
    errors = abs(np.array(estimates)-predicted)
    assert np.all(errors[1:] < .6*errors[:-1]) and errors[-1] < .001
    assert abs(2*estimates[-1]-estimates[-2]-predicted) < 5.e-5
    return predicted, estimates


def verify_spectra():
    if not __debug__:
        raise RuntimeError("Enable Python assertions to run these controls.")
    xi = .8
    rows = []
    for J in (0., .15):
        minus, plus = [spectrum_scan(s,xi,J) for s in (-1,1)]
        assert set(minus)=={0,1,2,3} and set(plus)=={1,2,3}
        assert abs(minus[0][0]-2*xi) < 3.e-10
        for n in (1,2,3):
            um, Am = minus[n]
            up, Ap = plus[n]
            gap = um-up
            recovered = gap/2
            q = um*up
            assert abs(recovered-xi) < 3.e-10
            assert abs(Am-Ap) < 3.e-9
            assert abs(um*um-2*xi*um-q) < 3.e-9
            assert abs(up*up+2*xi*up-q) < 3.e-9
            if J == 0:
                r = um/up
                assert abs(n*math.pi*(math.sqrt(r)-1/math.sqrt(r))/2-xi)<3.e-10
                assert abs(q-(n*math.pi)**2) < 3.e-8
            else:
                assert q > (n*math.pi)**2
            phi = -2*math.atan(recovered)  # Prediction at t^2=2/3, s=+1.
            assert abs(-math.tan(phi/2)-xi)<3.e-10
            rows.append([n, J]+[f"{x:.9f}" for x in (um,up,gap,recovered,q,Am,Ap,phi)])
    # Change both handedness and coefficient. The positive cutoff switches channels.
    for k in (xi,-xi):
        s = -1 if k>0 else 1
        for nonlinear in (False,True):
            err,n,A,B,Q,P = spectrum_shot(2*abs(k),s,k,.001,nonlinear,True)
            assert n==0 and max(abs(err),abs(A-1),abs(B-1))<1.e-10
        u = 2*abs(k)
        h = 1.e-5
        derivative = (spectrum_shot(u+h,s,k,.15)-spectrum_shot(u-h,s,k,.15))/(2*h)
        assert abs(derivative-2*s) < 3.e-8
    first = float(rows[3][2])
    assert abs(spectrum_shot(first,1,-xi,.15)) < 1.e-7
    print("Six paired oscillatory modes passed at t=1, with J=0 and J=0.15.")
    print("Cutoff, left drive, simple zero and handedness reversal passed.")
    predicted, estimates = nonlinear_spectrum_check()
    print(f"Nonlinear gap coefficient for xi=0.35: {predicted:.7f}.")
    print("Direct scaled gap errors in descending drive order:",
          ", ".join(f"{z:.4f}" for z in estimates))
    with Path(__file__).with_name("phase_controls.csv").open("w",newline="") as fp:
        writer=csv.writer(fp,lineterminator="\n")
        writer.writerow(["n","J","u_minus","u_plus","gap","xi_recovered","z",
                         "left_minus","left_plus","phi_plus_t2_2over3_rad"])
        writer.writerows(rows)


def verify_pressure():
    """Check the inner axial work, two phase derivatives and five pressure readings."""
    import numpy as np
    import sympy as sp
    from scipy.optimize import newton

    # W_B.B = -B^2 - Theta E.B. C=b=t is the full reciprocal conormal.
    e,t,J,E2,B2,EB,th = sp.symbols("e t J E2 B2 EB theta",real=True)
    W = (e**2+t**2+E2-B2)/2-th*EB
    assert sp.expand(W-e*t+B2+th*EB-((e-t)**2+E2+B2)/2) == 0
    # Normalized axial work is stationary in e. At phi=pi, e=t.
    phi = sp.Symbol("phi",real=True)
    g = sp.Function("g")(e)  # s times the difference of optical coefficients
    p = 1+g**2*(1+sp.cos(phi))/2-g*sp.sin(phi)+(e-t)**2/(2*J)
    node = lambda f: sp.simplify(f.subs({phi:sp.pi,e:t}))
    assert node(sp.diff(p,e)) == 0
    assert node(sp.diff(p,phi)) == g.subs(e,t)
    assert node(sp.diff(p,e,2)) == 1/J
    reduced = sp.diff(p,phi,2)-sp.diff(p,e,phi)**2/sp.diff(p,e,2)
    assert node(reduced-g**2/2+sp.diff(g,e)**2*J) == 0

    def check(a,b,tol=2.e-9):
        np.testing.assert_allclose(a,b,atol=tol,rtol=tol)

    # Three laws with the same dual values; the third has zero normal slope.
    def law(e,b,xi,case):
        if case==0:
            return 3*xi*b*e,3*xi*b
        if case==1:
            r=e*e-b*b
            return 3*xi*b*e*(1+2.25*r*r),3*xi*b*(1+2.25*r*r+9*e*e*r)
        r=e*e+b*b
        return 6*xi*e*b**3/r,6*xi*b**3*(b*b-e*e)/(r*r)

    def pressure(xi,t,s,J,phi,case):
        # Inner W-eC-B.W_B evaluated from the weak/finite field traces.
        # Square amplitudes use the real circular convention, T_star = 1.
        z=np.exp(1j*phi)
        U=1+z
        V=3*xi*U+1j*s*(1-z)
        def fields(e):
            theta,K=law(e,t,xi,case)
            Z=V-theta*U
            return theta,K,J*abs(U)**2/2,J*abs(Z)**2/2,J*(U.conjugate()*Z).real/2
        def row(e):
            _,K,_,_,EB=fields(e)
            return e-t-K*EB
        e=newton(row,t,tol=3.e-14,maxiter=50)
        check(row(e),0.)
        theta,K,E2,B2,EB=fields(e)
        W=(e*e+t*t+E2-B2)/2-theta*EB
        P=1.5*(W-e*t+B2+theta*EB)
        gamma=s*(theta-3*xi)
        p=1+(1+np.cos(phi))*gamma**2/2-gamma*np.sin(phi)+(e-t)**2/(2*J)
        check(P,1.5*J*p)
        if case==0:
            # Independently vary the metric in the affine law, X=-P.
            check(.75*(e*e-t*t)-1.5*theta*EB-.75*(E2+B2),-P)
        return P

    def stencil(f,x,h=3.e-4):
        a,b,c,d,g=[f(x+i*h) for i in range(-2,3)]
        return c,(a-8*b+8*d-g)/(12*h),(-a+16*b-30*c+16*d-g)/(12*h*h)

    def detector(P):
        return -1.7+np.log1p(2.1*P)+.4*P*P

    def five(M):
        node=M(np.pi)
        E=[]
        for beta in (np.pi/2,np.pi/3):
            a,b=M(-beta),M(beta)
            D=(a-b)/(2*np.sin(beta))
            if abs(D)<1.e-11:
                check([a,b],[node,node])
                return 0.
            E.append(((a+b)/2-node)/(np.cos(beta/2)**2*D))
        return 2*E[1]-E[0]

    count=affine=0
    for t in (np.sqrt(2/3),np.sqrt(5/4)):
        for xi in (-1.,-.5,0.,.5,1.):
            for s in (-1,1):
                delta=3*s*xi*(t*t-1)
                for J in (.03,.4):
                    for case in (0,1,2):
                        K=law(t,t,xi,case)[1]
                        P=lambda phi:pressure(xi,t,s,J,phi,case)
                        P0,P1,P2=stencil(P,np.pi)
                        check(P0,1.5*J)
                        check(P1/P0,delta,2.e-8)
                        check(P2/P0,delta**2/2-J*K*K,2.e-6)
                        A=stencil(lambda phi:detector(P(phi)),np.pi)[1]
                        B=stencil(lambda l:detector(pressure(xi,t,s,J*np.exp(l),np.pi,case)),0.)[1]
                        check(A/B,delta,2.e-8)
                        check(s*A/(3*(t*t-1)*B),xi,2.e-8)
                        Pn,Pn1,_=stencil(P,2*np.arctan(delta))
                        check(Pn/P0,1/(1+delta**2))
                        check(Pn1/Pn,-delta,2.e-8)
                        count+=1
                        if case==0:
                            check(five(lambda phi:4.6-1.9*P(phi)),delta)
                            affine+=1
    print(f"{count} pressure controls passed for node derivatives, nonlinear readout and null slope.")
    print(f"{affine} affine five-reading pressure reconstructions passed.")


def verify_limits():
    """Use direct two-sided fields for low frequency and a separate angle solve at high frequency."""
    xi=.68
    J=.13
    profiles=[(lambda x:x,lambda x:1.), (lambda x:x*x,lambda x:2*x),
              (lambda x:x+.22*math.sin(2*math.pi*x),
               lambda x:1+.44*math.pi*math.cos(2*math.pi*x))]
    for g,dg in profiles:
        def H(s,u):
            def rhs(x,v):
                Q,P=v
                k=xi*(1+2*g(x))
                e=(1+J*k*Q*P/2)/(1+J*k*k*Q*Q/2)
                qp=s*u*(P-k*e*Q)
                return [qp,k*e*qp-s*u*Q]
            sol=solve_ivp(rhs,(1.,0.),(2.,6*xi),method="DOP853",rtol=3.e-13,atol=1.e-14)
            assert sol.success
            Q,P=sol.y[:,-1]
            A=(Q-1j*s*(P-xi*Q))/2
            B=(Q+1j*s*(P-xi*Q))/2
            return ((B-A)/(1j*(A+B))).real
        errors=[abs((H(1,u)-H(-1,u))/4-xi) for u in [.01,.005,.0025,.00125]]
        assert max(b/a for a,b in zip(errors,errors[1:]))<.27 and errors[-1]<5.e-6
        def mode(n,s):
            def residual(u):
                def rhs(x,v):
                    return [-u-s*2*xi*dg(x)*math.cos(v[0])**2]
                sol=solve_ivp(rhs,(1.,0.),[0.],method="DOP853",rtol=3.e-12,atol=1.e-13,
                              max_step=1/(5*n))
                assert sol.success
                return sol.y[0,-1]-n*math.pi
            return brentq(residual,n*math.pi-2.,n*math.pi+2.,xtol=1.e-11)
        for n in (6,18):
            um,up=(mode(n,s) for s in (-1,1))
            assert abs(um-up-2*xi)<.3/n
            assert max(abs(um-xi-n*math.pi),abs(up+xi-n*math.pi)) < 1.5/n
    print("Three profiles passed finite-drive low-frequency and weak high-mode controls.")


def verify_reference():
    """Phase phasors, two reference steps, and clock and path exclusions."""
    import sympy as sp
    A,d,b=sp.symbols("A d b", real=True)
    f=2*sp.atan(A*d)
    assert [sp.diff(f,d,i).subs(d,0) for i in (1,2,3)] == [2*A,0,-4*A**3]
    # At each exponential frequency, compare d^0 and d^1 separately.
    mat=sp.Matrix([[1,-1],[-2*sp.I*A,-2*sp.I*A]])
    assert mat.det()==-4*sp.I*A
    D=sp.Matrix(5,5,lambda j,k:(k if k==j+1 else 0)+(sp.I*b if k==j else 0))
    assert sp.simplify(D.det()-(sp.I*b)**5)==0
    assert (D.subs(b,0)**5).is_zero_matrix
    controls=0
    for xi in (-1.,-.5,0.,.5,1.):
        for s in (-1,1):
            c=3*s*xi
            def N(t):
                delta=c*(t*t-1)
                val=(1+1j*delta)/(1-1j*delta)
                assert abs(abs(val)-1)<1.e-14
                U=1+val
                V=3*xi*U+1j*s*(1-val)
                assert abs(V-3*xi*t*t*U)<2.e-14
                return val
            for a,b in [(0.,0.),(2.37,-3.24),(-5.7,73.51)]:
                M=lambda t:np.exp(1j*(a+b*t))*N(t)
                pair=[]
                for h in (.25,.5,.8):
                    P=M(1+h)*M(1-h)/M(1.)**2
                    Z=P.imag/(1+P.real)
                    dh=4*h*h-h**4
                    assert abs(Z-2*c*h*h/(1+c*c*dh))<5.e-13
                    if c:
                        pair.append((dh,2*h*h/Z))
                if c:
                    r,y=pair[0]
                    Ahat=(pair[1][1]-y)/(pair[1][0]-r)
                    assert abs(Ahat-c)<1.e-10
                    assert abs(y-r*Ahat-1/Ahat)<1.e-10
                    assert abs(pair[2][1]-pair[2][0]*Ahat-1/Ahat)<1.e-10
                controls+=1
    print(f"{controls} reference controls passed. Clock derivatives and path coefficients passed.")


def verify_equations():
    """Check the shifted dynamics, angular bounds and integral identity algebra."""
    import sympy as sp
    a,ap,Q,Y,root,ell,u,s,X=sp.symbols('a ap Q Y root ell u s X',real=True)
    D=1+a*Q**2
    Z=ell/D
    qp=s*u*Z
    lp=a*Q*Z*qp-2*X*Q-s*u*Q
    assert sp.simplify(lp-(-s*u*(1+2*s*X/u)*Q+s*u*a*Q*Z**2)).subs(s**2,1)==0
    Qp=root*Y/D
    Yp=-root*Q+a*Q*Qp**2/root
    E=(Q**2+Y**2/D)/2
    dx=lambda f:sp.diff(f,a)*ap+sp.diff(f,Q)*Qp+sp.diff(f,Y)*Yp
    assert sp.simplify(dx(E)+ap*Q**2*Y**2/(2*D**2))==0
    assert sp.simplify(dx(a*E)-ap*(Q**2+Y**2/D**2)/2)==0
    assert sp.simplify(Q*Yp-Y*Qp+root*(Q**2+Y**2/D**2))==0
    assert sp.simplify(dx(Q*Y)*root-(1+2*a*Q**2)*Qp**2+root**2*Q**2)==0
    print("Shifted curls, energy, angular evolution and integrated identity passed.")


if __name__=="__main__":
    verify_equations()
    verify_spectra()
    verify_pressure()
    verify_limits()
    verify_reference()
