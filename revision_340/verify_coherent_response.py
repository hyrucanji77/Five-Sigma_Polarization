"""What Does a Five-Sigma Polarization Rotation Identify? Version 3.40.

Program 64. Signed coherent transfer, source equilibrium and electric nodes.
All inputs in these checks are synthetic. Requires NumPy, SciPy and SymPy.
Run with assertions enabled. Writes nodes.csv and source_recovery.csv in this program's directory.
"""


def verify_source():
    """Source conormal, stress, interface and finite-frequency bounds in the same strip."""
    import math
    import numpy as np
    from scipy.integrate import quad, solve_ivp
    from scipy.optimize import brentq

    def eq(a, b, tol=3e-11):
        np.testing.assert_allclose(a, b, atol=tol, rtol=tol)

    def mean(f):
        return quad(f, 0., 1., epsabs=1.e-12, epsrel=1.e-12)[0]

    def state(x, Q, P, xi, J, C):
        # Solve the algebraic conormal row with the actual fields.
        k = xi*(1+2*x)
        e = (C+J*k*Q*P/2)/(1+J*k*k*Q*Q/2)
        return e, P-k*e*Q, k*e

    def mean_conormal(rho):
        if rho == 0:
            return 1.
        t = math.sqrt(rho)
        i0 = (math.atan(3*t)-math.atan(t))/(2*t)
        rho_i1 = (math.log1p(9*rho)-math.log1p(rho))/4
        return (1-3*rho_i1)/i0

    def zero_fields(xi, J, fixed_mean):
        rho = 2*J*xi*xi
        C = mean_conormal(rho) if fixed_mean else 1.
        x = np.linspace(0., 1., 65)
        w = 1+2*x
        Q, P = 2., 6*xi
        e, Z, theta = state(x, Q, P, xi, J, C)
        eq(e, (C+3*rho*w)/(1+rho*w*w))
        eq(Z, 2*xi*(3-C*w)/(1+rho*w*w))
        eq(e-C, J*xi*w*Q*Z/2)
        if fixed_mean:
            eq(mean(lambda a: state(a, Q, P, xi, J, C)[0]), 1.)
            other = brentq(lambda c: mean(lambda a: state(a, Q, P, xi, J, c)[0])-1,
                           -8*(1+rho), 8*(1+rho))
            eq(other, C)
        else:
            eq(e[-1], 1.)
            eq(e[0]-1., 2*rho/(1+rho))
            eq((e[0]-1)/(2*J*(3-e[0])), xi*xi)
        kinetic = w*(e*e-1)/4
        mixed = -w*e*(e-C)/2
        axial, transverse = kinetic+mixed, -kinetic+mixed
        eq(axial, w*(2*e*C-e*e-1)/4)
        eq(transverse, w*(2*e*C-3*e*e+1)/4)
        eq(2*(axial+transverse), -2*w*e*(e-C))
        maxwell = -w*J*(Q*Q+Z*Z)/8
        shape = (e*e+1)/2-e*C+J*(Q*Q+Z*Z)/4
        eq(axial+maxwell, -w*shape/2)
        # In a fixed lead the coherent quadrature retains the sign.
        for s in (-1, 1):
            A = (Q-1j*s*(P-xi*Q))/2
            B = (Q+1j*s*(P-xi*Q))/2
            eq((B-A)/(1j*(B+A)), 2*s*xi)
        return np.array([e, e-C, kinetic, mixed, maxwell, shape])

    def free_face(xi, J):
        # Exterior optical pressure minus the inner stationary shape work.
        # Assumes C=b=1, no extra source, surface or sheet-current work.
        rho = 2*J*xi*xi
        for s in (-1, 1):
            for phi in (0., .7, -.7, math.pi, -2*math.atan(2*s*xi)):
                c, h = math.cos(phi/2), math.sin(phi/2)
                Q = 2*c
                P = 3*xi*Q+2*s*h
                e, Z, theta = state(0., Q, P, xi, J, 1.)
                E2, B2, EB = J*Q*Q/2, J*Z*Z/2, J*Q*Z/2
                W = (e*e+1+E2-B2)/2-theta*EB
                p_in = (W-e+B2+theta*EB)/J
                p_out = (Q*Q+(P-xi*Q)**2)/4
                jump = p_out-p_in
                eq(jump, rho*c*c*(s*h+2*xi*c)**2/(1+rho*c*c))
                if phi == 0:
                    eq(jump, 4*xi*xi*rho/(1+rho))
                    if xi:
                        assert jump > 0
                    else:
                        eq(jump, 0.)
                if phi in (math.pi, -2*math.atan(2*s*xi)):
                    eq(jump, 0.)

    def shot(s, xi, J, C, u):
        # Evolve Q, P, integral of e, and the integral in the Riccati identity.
        def ode(x, y):
            Q, P = y[:2]
            e, Z, theta = state(x, Q, P, xi, J, C)
            dQ = s*u*Z
            return (dQ, theta*dQ-s*u*Q, -e, -(1+(Z/Q)**2))
        sol = solve_ivp(ode, (1., 0.), [2., 6*xi, 0., 0.], method="DOP853",
                        rtol=2.e-12, atol=2.e-14, max_step=.08)
        assert sol.success and np.min(sol.y[0]) > .5
        return sol.y[:, -1]

    def finite(s, xi, J, fixed_mean, u):
        C = 1.
        if fixed_mean:
            c = mean_conormal(2*J*xi*xi)
            C = brentq(lambda C: shot(s, xi, J, C, u)[2]-1., c-.35, c+.35,
                       xtol=2.e-13)
        Q, P, E, integral = shot(s, xi, J, C, u)
        if fixed_mean:
            eq(E, 1.)
        A = (Q-1j*s*(P-xi*Q))/2
        B = (Q+1j*s*(P-xi*Q))/2
        eq(abs(A), abs(B))
        H = (B-A)/(1j*(B+A))
        eq(H.imag, 0.)
        H = H.real
        eq(H, s*2*xi+u*integral)
        # On this branch |P/Q-Theta| <= |P/Q-3 xi|+M.
        M = abs(xi)*max(abs(3-C), abs(3-3*C))
        assert math.atan(M)+u < math.pi/2
        assert u-1.e-11 <= H-s*2*xi <= math.tan(math.atan(M)+u)-M+1.e-11
        return H

    count = pairs = 0
    for xi in (0., .17, .5, 1.):
        for J in (.02, .15, .45):
            for fixed_mean in (False, True):
                eq(zero_fields(xi, J, fixed_mean), zero_fields(-xi, J, fixed_mean))
                count += 1
            free_face(xi, J)
    for xi in (-1., -.35, 0., .35, 1.):
        for J in (.05, .3):
            for fixed_mean in (False, True):
                for u in (.025, .07):
                    hp, hm = (finite(s, xi, J, fixed_mean, u) for s in (1, -1))
                    assert u-hm-1.e-11 <= 2*xi <= hp-u+1.e-11
                    pairs += 1
    print(f"{count} quasistatic sign pairs passed for both source constraints.")
    print("Even stress, coherent interface jump and unreacted-face controls passed.")
    print(f"{pairs} finite-frequency pairs passed the Riccati identity and bounds.")


def verify_power():
    """Signed coherent contrast from phase-stepped powers and finite-frequency bounds."""
    import numpy as np
    from scipy.integrate import solve_ivp

    def near(x,y,tol=2.e-10):
        np.testing.assert_allclose(x,y,rtol=tol,atol=tol)

    # Convention P_R-P_L=sheet*Q.  The effective contrast q uses the left Y.
    # Solve for both unknown amplitudes by matching physical fields rather
    # than inserting the proposed power response in the test data.
    def matching_matrix(Y,alpha,s):
        return np.array([[1.,1.],[alpha+1j*s*Y,alpha-1j*s*Y]])

    def scan(YL,YR,alphaL,alphaR,sheet,reverse):
        phi0 = -1.69 if reverse else 2.81
        steps = (2*np.pi/3)*np.arange(3)
        sheet_map = np.array([[1.,0.],[sheet,1.]])
        harmonics = []
        for s in (1,-1):
            L = sheet_map@matching_matrix(YL,alphaL,s)
            R = matching_matrix(YR,alphaR,s)
            offset = 4.11-3.21*s+int(reverse)
            gain = 1.8+1.1*s+.23*int(reverse)
            r = .91+.37*s-.07*int(reverse)
            eta = r*np.exp(1j*(steps+phi0))
            ref = np.ones(3)
            if reverse:
                AL,BL = eta,ref
                AR,BR = np.linalg.solve(R,L@[AL,BL])
                power = np.abs(BR)**2
            else:
                AR,BR = ref,eta
                AL,BL = np.linalg.solve(L,R@[AR,BR])
                power = np.abs(AL)**2
            near(YL*(np.abs(AL)**2-np.abs(BL)**2),
                 YR*(np.abs(AR)**2-np.abs(BR)**2))
            readings = offset+gain*power
            Z = (2./3)*np.dot(readings,np.exp(-1j*steps))
            a = YR/YL
            q = (alphaR-alphaL-sheet)/YL
            if reverse:
                a,q = 1./a,q/a
            near(Z,gain*r*np.exp(1j*phi0)*((1.-a*a+q*q)/2.-1j*s*a*q))
            harmonics.append(Z)
        hp,hm = harmonics
        if abs(hp)<1.e-11:
            assert abs(hm)<1.e-11
            return "flat",None
        phase = hp*np.conj(hm)/abs(hp*hm)
        if abs(phase-1)<1.e-11:
            return "coincident",None
        return "signed",-phase.imag/(1.-phase.real)

    counts = dict(flat=0,coincident=0,signed=0)
    for a in (.45,1.,1.9):
        for q in (-2.,-.7,0.,.18,.7,2.):
            for sheet in (-.63,0.,.79):
                YL,alphaL=1.37,-.24
                args = YL,YL*a,alphaL,alphaL+q*YL+sheet,sheet
                f,Xf = scan(*args,False)
                b,Xb = scan(*args,True)
                assert f==b
                counts[f]+=1
                if q==0.:
                    assert f==("flat" if a==1. else "coincident")
                    continue
                assert f=="signed"
                ahat=np.sqrt((1.+Xb**2)/(1.+Xf**2))
                near(ahat,a)
                near(ahat*Xf+Xb,q)
                if a==1.:
                    near([Xf,Xb],[q/2,q/2])
    assert counts==dict(flat=3,coincident=6,signed=45)
    print("54 bidirectional power controls passed (45 signed, 6 coincident, 3 flat).")

    # Recover the uncorrected coherent quadratures from two real curls.
    # The third variable independently accumulates the positive Riccati term.
    def shot(xi,J,u,s,g):
        def rhs(x,v):
            Q,P,_=v
            k=xi*(1+2*g(x))
            e=(1+J*k*Q*P/2)/(1+J*k*k*Q*Q/2)
            Z=P-k*e*Q
            assert Q>0.
            return [s*u*Z,s*u*(k*e*Z-Q),-(Z/Q)**2]
        sol=solve_ivp(rhs,(1.,0.),[2.,6*xi,0.],method="DOP853",
                      rtol=1.e-12,atol=1.e-14,max_step=.04)
        assert sol.success
        Q,P,area=sol.y[:,-1]
        AL=(Q-1j*s*(P-xi*Q))/2
        BL=(Q+1j*s*(P-xi*Q))/2
        H=(BL-AL)/(1j*(BL+AL))
        near(H,2*s*xi+u*(1+area))
        assert area>=-1.e-12
        return H.real

    bound_count=0
    shapes = [lambda x:x, lambda x:x*x, lambda x:x+.29*np.sin(2*np.pi*x)]
    for xi in (-.8,-.25,0.,.25,.8):
        for g in shapes:
            for J in (0.,.15):
                for u in (.13,.065):
                    Hp,Hm=(shot(xi,J,u,s,g) for s in (1,-1))
                    lo,hi=(u-Hm)/2,(Hp-u)/2
                    assert lo-1.e-10<=xi<=hi+1.e-10
                    near((hi+lo)/2,(Hp-Hm)/4)
                    assert abs((Hp-Hm)/4-xi)<=(Hp+Hm-2*u)/4+1.e-10
                    bound_count+=1
    print(f"{bound_count} finite-frequency Riccati intervals contain their trial slopes.")


def verify_sheet_moments():
    """Weak ramp, two independent sheet jumps and an unknown frequency scale."""
    import numpy as np
    from scipy.integrate import solve_ivp

    def close(a,b):
        np.testing.assert_allclose(a,b,atol=2.e-9,rtol=2.e-9)

    # Coefficients of Q,P through (s omega)^2, propagated with the original curls.
    # The positive-x jump of P is sigma*Q at either surface.
    def readout(xi,T,sigL,sigR,tau):
        intercept=.173
        L=intercept+xi
        R=intercept+3*xi
        def rhs(x,y):
            h=intercept+xi*(1+2*x)
            q0,p0,q1,p1,q2,p2=y
            z0=p0-h*q0
            z1=p1-h*q1
            return [0.,0.,T*z0,T*(h*z0-q0),T*z1,T*(h*z1-q1)]
        sol=solve_ivp(rhs,(1.,0.),[1.,R+tau-sigR,0.,0.,0.,0.],
                      method="DOP853",rtol=1.e-12,atol=1.e-14)
        assert sol.success
        q0,p0,q1,p1,q2,p2=sol.y[:,-1]
        m0=p0/q0
        m1=(p1-q1*m0)/q0
        m2=(p2-q2*m0-q1*m1)/q0
        return m0-sigL-L,m1,m2

    def even(c):
        return (c[2]+c[0])/2.-c[1]

    count=0
    for xi in (-1.,-.4,0.,.4,1.):
        for T in (.43,1.,1.82):
            for sigL,sigR in [(0.,0.),(.28,-.71),(-.93,.15),(.67,2*xi-.67)]:
                offset,A,B=np.array([readout(xi,T,sigL,sigR,tau)
                                     for tau in (-1.,0.,1.)]).T
                close(offset,np.arange(-1.,2.)+2*xi-sigL-sigR)
                That=even(A)
                mu=(A[2]-A[0])/(4*That)
                xihat=3*(3*mu-even(B)/(That*That))
                close([That,mu,xihat],[T,xi-sigR,xi])
                close(A[1]/That-1.-mu**2,xihat**2/3)
                close([mu-offset[1]+xihat,xihat-mu],[sigL,sigR])
                count+=1
    print(f"{count} weak ramp controls recovered slope, both sheets and frequency scale.")


def verify_nodes():
    """Solve the two curls from a left electric node, including electric face sheets."""
    import csv
    import math
    from pathlib import Path

    import numpy as np
    from scipy.integrate import solve_ivp
    from scipy.optimize import brentq

    def shot(u, s, xi, J, sheets=True, nonlinear=False, profile=None, inspect=False):
        # The lead waves 1 and -1 have a common i*s removed from (U,V).
        # Each sheet has jump [P] = g Q, with traces ordered left to right.
        gL, gR = (.51 + u/8, -.82 + .03*u*u) if sheets else (0., 0.)
        Q0, P0 = 0., 2.
        def curls(x, fields):
            Q, P = fields
            w = 1+2*(x if profile is None else profile(x))
            k = xi*w
            e = (1+J*k*Q*P/2)/(1+J*k*k*Q*Q/2)
            theta = k*e
            if nonlinear:
                # Same dark law as the affine preparation, continued off the dual family.
                for _ in range(12):
                    z = e*e-1
                    g = 1+w*w*z*z/4
                    theta = k*e*g
                    K = k*(g+w*w*e*e*z)
                    B = k*w*w*e*(5*e*e-3)
                    Z = P-theta*Q
                    residual = e-1-J*K*Q*Z/2
                    if abs(residual) < 2.e-15:
                        break
                    tangent = 1-J*Q*(B*Z-K*K*Q)/2
                    assert tangent > 0.
                    e -= residual/tangent
                else:
                    raise ArithmeticError("Normal continuation failed.")
            dQ = s*u*(P-theta*Q)
            return dQ, theta*dQ-s*u*Q

        sol = solve_ivp(curls,(0.,1.),(Q0,P0+gL*Q0),method="DOP853",
                        rtol=2.e-12,atol=3.e-15,dense_output=inspect)
        assert sol.success
        Q, P = sol.y[:,-1]
        # Recover transfer solely from right exterior amplitudes. The sheet
        # changes their difference but cannot change the electric sum.
        hR = P+gR*Q-3*xi*Q
        a, b = (1j*s*Q+hR)/2, (1j*s*Q-hR)/2
        assert abs(abs(a)-abs(b))<1.e-12
        tr = ((a+b)/(2j*s)).real
        if not inspect:
            return tr
        q = sol.sol(np.linspace(0.,1.,2001)[1:-1])[0]
        node_index = 1+np.count_nonzero(np.diff(np.sign(q[abs(q)>1.e-8])))
        return tr, int(node_index), hR/2

    def scan(s, xi, drive):
        # No prior brackets from the splitting or weak-field solution.
        def residual(u):
            return shot(u,s,xi,drive/u**2)
        roots = {}
        lo = .11
        left = residual(lo)
        for hi in np.arange(.41,17.,.30):
            right = residual(hi)
            if left*right < 0:
                u = brentq(residual,lo,hi,xtol=8.e-14,rtol=3.e-14)
                err, n, h = shot(u,s,xi,drive/u**2,inspect=True)
                assert abs(err)<1.e-10 and n not in roots and abs(h)>1.e-10
                assert abs(shot(u,s,xi,drive/u**2,sheets=False))<1.e-10
                roots[n] = u, h
                if set(roots)=={1,2,3}:
                    return roots
            lo,left = hi,right
        raise ArithmeticError("Three nodal modes were not located.")

    xi = -.6
    rows = []
    for drive in (0.,.8):
        minus,plus = [scan(s,xi,drive) for s in (-1,1)]
        for n in (1,2,3):
            um,hm = minus[n]
            up,hp = plus[n]
            gap, z = um-up, um*up
            assert abs(gap/2-xi)<2.e-10 and abs(hm-hp)<2.e-10
            assert abs(um*um-2*xi*um-z)<2.e-9 and abs(up*up+2*xi*up-z)<2.e-9
            if drive == 0.:
                assert abs(z-(n*math.pi)**2)<3.e-9
            else:
                assert n*math.pi<math.sqrt(z)<n*math.pi*(1+18*drive*xi**2/z)**2
            rows.append([drive,n]+[f"{v:.9f}" for v in (um,up,gap,gap/2,z,hm,hp)])
    with Path(__file__).with_name("nodes.csv").open("w",newline="") as fp:
        writer = csv.writer(fp,lineterminator="\n")
        writer.writerow(["drive","n","u_minus","u_plus","gap","xi_recovered","z",
                         "right_minus","right_plus"])
        writer.writerows(rows)
    print("Six electric-node pairs passed with and without exterior sheets.")

    # Curvature at fixed J, not fixed J*u^2. A cubic profile additionally
    # checks that the recovered quantity depends on the interior moment.
    cases = 0
    for k in (-.6,0.,.6):
        for J in (0.,.12,.4):
            for nonlinear in (False,True):
                for profile,factor in ((None,1.),(lambda x:x**3,.9)):
                    def signed(h):
                        def T(s):
                            y = shot(h,s,k,J,True,nonlinear,profile)
                            assert abs(y-shot(h,s,k,J,False,nonlinear,profile)) < 1.e-13
                            return y
                        return -1.5*(T(1)+T(-1))/h**2
                    a,b,c = [signed(h) for h in (.002,.001,.0005)]
                    # Cancel the leading even error twice by Richardson extrapolation.
                    high = (16*(4*c-b)-(4*b-a))/45
                    assert abs(high-k*factor)<3.e-8, (k,J,nonlinear,high)
                    cases += 1
    print(f"{cases} fixed-intensity curvature controls passed, including nonlinear continuations.")


def verify_profile():
    """Independent test of the intensity integral on nodal intervals."""
    import math
    import numpy as np
    from scipy.integrate import solve_ivp
    from scipy.optimize import brentq
    seeds,weights = np.polynomial.legendre.leggauss(36)
    clock = 1.73
    observed = {}
    sample = {}
    J = .001
    count = 0
    for xi in (-.35,.35):
        for s in (-1,1):
            for cubic in (False,True):
                def shot(u, full=False):
                    def curls(x,state):
                        Q,P = state
                        w = 1+2*(x**3 if cubic else x)
                        k = xi*w
                        e = 1.
                        # Smooth off-dual continuation with Theta=xi w e[1+w²(e²−1)²/4].
                        for _ in range(15):
                            z = e**2-1
                            g = 1+w*w*z*z/4
                            theta = k*e*g
                            K = k*(g+w*w*e*e*z)
                            B = k*w*w*e*(5*e*e-3)
                            Z = P-theta*Q
                            residual = e-1-J*K*Q*Z/2
                            if abs(residual)<1.e-15:
                                break
                            e -= residual/(1-J*Q*(B*Z-K*K*Q)/2)
                        else:
                            raise ArithmeticError("Normal solve did not converge.")
                        return s*u*Z,s*u*(theta*Z-Q)
                    sol = solve_ivp(curls,(0.,1.),(0.,2.),method="DOP853",
                                    rtol=4.e-14,atol=1.e-15,dense_output=full)
                    assert sol.success
                    if full:
                        return sol.sol,curls
                    return sol.y[0,-1]

                for n in (1,2):
                    u = brentq(shot,math.pi*n-1,math.pi*n+1,xtol=7.e-15,rtol=1.e-15)
                    state,curls = shot(u,True)
                    zeros = [0.]
                    if n == 2:
                        zeros.append(brentq(lambda x:state(x)[0],.2,.8,xtol=7.e-15))
                    zeros.append(1.)
                    total = 0.
                    for a,b in zip(zeros,zeros[1:]):
                        d = b-a
                        def integrand(x):
                            Q,P = state(x)
                            Qp = curls(x,(Q,P))[0]
                            I = 1.9*Q*Q
                            Ip = 3.8*Q*Qp
                            r = Ip/(2*I)
                            r0 = math.pi/d/math.tan(math.pi*(x-a)/d)
                            return (r-r0)*(r+r0)
                        vals = [integrand(x) for x in a+d*(seeds+1)/2]
                        total += math.pi**2/d-d/2*np.dot(weights,vals)
                    observed[xi,cubic,n,s] = (u/clock,total)
                    if xi>0 and cubic and n==1:
                        sample[s]=(u,total)
                    recovered = (total-u*u)/(2*s*u)
                    assert abs(recovered-xi)<1.e-7, (n,s,cubic,recovered)
                    count += 1
    # Opposite laboratory circular channels, both same and unequal mode indices.
    pairs = 0
    for xi in (-.35,.35):
        for cubic in (False,True):
            for n,m in ((1,1),(2,2),(1,2),(2,1)):
                wp,Lp = observed[xi,cubic,n,1]
                wm,Lm = observed[xi,cubic,m,-1]
                T = math.sqrt((Lp/wp+Lm/wm)/(wp+wm))
                q = (Lp/wp-T*T*wp)/T
                assert abs(T-clock)<1.e-7 and abs(q/2-xi)<1.e-7
                pairs += 1
    print(f"{count} nonlinear standing-wave intensity reconstructions passed.")
    print(f"{pairs} opposite-polarization clock and slope recoveries passed.")
    print("Nonlinear cubic profile with input xi=0.35, n=1")
    print("u_minus and u_plus", *("%.8f" % sample[s][0] for s in (-1,1)))
    print("Integrated values", *("%.8f" % sample[s][1] for s in (-1,1)))
    print("Uncorrected half gap %.8f" % ((sample[-1][0]-sample[1][0])/2))


def verify_jet():
    """Exact Taylor solve in the two original curls and the conormal equation."""
    import sympy as sy

    x, v, u, J = sy.symbols("x v u J", real=True)
    # Coefficients of spatial Taylor polynomials, not scaled derivatives.
    t0, t1, t2 = sy.symbols("t0 t1 t2")
    k0, k1, k2, n0, n1, r = sy.symbols("k0 k1 k2 n0 n1 r")
    a0, a1, a2, b0, b1, c = sy.symbols("a0 a1 a2 b0 b1 c")
    th = [t0, t1, t2, 0]
    K = [k0, k1, k2, 0]
    N = [n0, n1, 0, 0]
    A = [a0, a1, a2, 0]
    Bdet = [b0, b1, 0, 0]
    Q, P, d = [0]*4, [2, 0, 0, 0], [0]*4  # d=e-1
    Z, theta, F = [0]*4, [0]*4, [0]*4  # F=Theta_e

    def product(i, *factors):
        if len(factors) == 1:
            return factors[0][i]
        return sum(factors[0][j]*product(i-j, *factors[1:]) for j in range(i+1))

    for i in range(4):
        # Q[0]=0 makes the source coefficient d[i] explicit. Determine it
        # before the degree-i optical coefficient, then advance the curls.
        Z[i] = sy.expand(P[i]-product(i, theta, Q))
        d[i] = sy.expand(J*product(i, F, Q, Z)/2)
        F[i] = K[i]+product(i, N, d)+r*product(i, d, d)/2
        theta[i] = sy.expand(th[i]+product(i, K, d)+product(i, N, d, d)/2
                             +r*product(i, d, d, d)/6)
        if i < 3:
            Q[i+1] = sy.expand(v*Z[i]/(i+1))
            P[i+1] = sy.expand(v*(product(i, theta, Z)-Q[i])/(i+1))

    def zero(expr):
        assert sy.cancel(expr) == 0

    def M(i):
        return product(i, A, d)+product(i, Bdet, d, d)/2+c*product(i, d, d, d)/6

    G = a0*k0
    Gxx = 2*(a2*k0+a1*k1+a0*k2)
    Bx = 2*(a1*k0*n0+a0*k1*n0+a0*k0*n1)+b1*k0**2+2*b0*k0*k1
    C3 = 6*a0*n0**2*k0+3*a0*r*k0**2+6*b0*k0**2*n0+c*k0**3
    h1 = 2*J*v
    zero(M(1)-G*h1)
    zero(product(2, Q, Z))
    zero(3*J*product(3, Q, Z)+4*h1*v*(v+t1+2*J*v*k0**2))
    R = sy.cancel(6*M(3)/M(1))
    zero(R-(3*Gxx/G-4*v*(v+t1+2*J*v*k0**2)+3*Bx*h1/G+C3*h1**2/G))
    Rp, Rm = R.subs(v, u), R.subs(v, -u)
    zero((Rm-Rp)/(16*u)-t1/2+3*J*Bx/(4*G))
    zero((Rp+Rm)/2-(3*Gxx/G-4*u**2*(1+2*J*k0**2)+4*J**2*u**2*C3/G))

    # Rational trials with unknown common intensity and frequency scales.
    state = {t0:2, t2:7, k0:-2, k1:4, k2:5, n0:3, n1:-1, r:2,
             a0:3, a1:-2, a2:1, b0:-3, b1:4, c:1}
    scale, drive = sy.Rational(8, 5), sy.Rational(3, 17)
    def intercept(values):
        # Lagrange interpolation at zero from relative drive settings.
        return sum(y*sy.prod(-b/(a-b) for b in values if b != a)
                   for a, y in values.items())

    for slope in (-2, 0, sy.Rational(5, 7)):
        Rtrial = R.subs(state).subs(t1, 2*slope)
        even, odd = {}, {}
        for omega in (sy.Integer(2), sy.Integer(5)):
            readings = {}
            for j in (sy.Integer(1), sy.Integer(3), sy.Integer(4)):
                readings[j] = [Rtrial.subs({v:s*omega*scale, J:j*drive}) for s in (1,-1)]
            odd[omega] = intercept({j:(a[1]-a[0])/16 for j, a in readings.items() if j < 4})
            even[omega] = intercept({j:(a[1]+a[0])/2 for j, a in readings.items()})
        clock2 = (even[2]-even[5])/(4*(25-4))
        zero(clock2-scale**2)
        for omega in odd:
            zero(odd[omega]/(omega*sy.sqrt(clock2))-slope)
    print("Cubic source jets passed exact coupled Taylor, parity and clock-scale checks.")


def verify_match():
    """Intensity times frequency held fixed, and independent matching of local source values."""
    import math
    import numpy as np
    import sympy as sy
    from scipy.optimize import brentq
    from scipy.integrate import solve_ivp

    T, J, w1, w2, w3, K, slope, A, B, C = sy.symbols("T J w1 w2 w3 K slope A B C")
    def cubic(s, w):
        v = s*T*w
        j = J*w1/w
        return A-4*v*(v+slope+2*j*v*K**2)+3*B*(2*j*v)+C*(2*j*v)**2

    def difference(s, w):
        d = cubic(s, w1)-cubic(s, w)
        assert sy.cancel(d-4*T*(w-w1)*(T*(w+w1)+s*slope+2*J*T*w1*K**2)) == 0
        return d

    def summed(w):
        return (difference(1, w)+difference(-1, w))/(w-w1)

    assert sy.cancel((summed(w3)-summed(w2))/(8*(w3-w2))-T**2) == 0
    assert sy.cancel((difference(1, w2)-difference(-1, w2))/(8*T*(w2-w1))-slope) == 0

    # Independent forward integration from the node with Q=0, P=2.
    # At each depth match nonlinear detector readings using only drive ratios.
    clock, drive = 1.4, .18
    frequencies = (.7, 1.1, 1.8)
    def reading(s, omega, J, depth, xi, k0):
        v = s*omega*clock
        def source(x, Q, P):
            k = k0+.7*x
            n = .5*(1+x)
            d = 0.
            for _ in range(12):
                theta = xi*(1+2*x)+k*d+n*d*d/2
                Z = P-theta*Q
                a = k+n*d
                residual = d-J*a*Q*Z/2
                if abs(residual) < 2.e-17:
                    return theta, Z, d
                d -= residual/(1-J*Q*(n*Z-a*a*Q)/2)
            raise ArithmeticError("Nonlinear source failed")
        def curls(x,y):
            Q,P = y
            theta,Z,_ = source(x,Q,P)
            return v*Z,v*(theta*Z-Q)
        sol = solve_ivp(curls,(0.,depth),[0.,2.],method="DOP853",
                        atol=3.e-15,rtol=1.e-13,max_step=depth/2)
        assert sol.success
        _,_,d = source(depth,*sol.y[:,-1])
        return (1+depth**2)*(1+.3*s)*math.expm1(1.6*d)

    def reconstruct(xi,k0):
        w = frequencies[0]
        sums = {}
        estimates = {}
        for f in frequencies[1:]:
            R = {}
            for s in (-1,1):
                ratios = []
                for depth in (.012,.006,.003,.0015):
                    goal = reading(s,w,drive,depth,xi,k0)
                    def misfit(z):
                        return reading(s,f,z*drive*w/f,depth,xi,k0)-goal
                    z = brentq(misfit,.85,1.15,xtol=5.e-15)
                    ratios.append((z-1)/(depth*depth))
                # Extrapolate the normalized difference to zero depth.
                for p in (1,2,3):
                    ratios = [(2**p*b-a)/(2**p-1) for a,b in zip(ratios,ratios[1:])]
                R[s] = ratios[0]
                pred = 2*clock*(f-w)*(clock*(f+w)+2*s*xi+2*drive*clock*w*k0**2)/3
                np.testing.assert_allclose(R[s],pred,atol=3.e-7,rtol=3.e-7)
            sums[f] = (R[1]+R[-1])/(f-w)
            estimates[f] = 3*(R[1]-R[-1])/(8*(f-w))
        a,b = frequencies[1:]
        tau = math.sqrt(3*(sums[b]-sums[a])/(4*(b-a)))
        np.testing.assert_allclose(tau,clock,atol=2.e-6,rtol=0.)
        np.testing.assert_allclose([estimates[a]/tau,estimates[b]/tau],xi,atol=2.e-6,rtol=0.)

    for xi in (-.6,0.,.42):
        for k0 in (0.,.72):
            reconstruct(xi,k0)
    print("Fixed intensity-frequency product and six nonlinear value matches passed.")


def verify_volterra():
    """Recover the signed lead contrast from weak material profiles only."""
    import math
    import numpy as np
    from scipy.integrate import solve_ivp

    t, weights = np.polynomial.legendre.leggauss(40)
    a, weights = (1+t)/2, weights/2
    depths = .025*.5**np.arange(5)
    positions = np.concatenate((a, depths, [1.]))
    probe = 1.07
    freqs = .024*.5**np.arange(7)

    def extrapolate(values, order=1, stride=1):
        # Samples at successively halved arguments, extrapolated to zero.
        b = np.asarray(values)
        for j in range(len(b)-1):
            scale = 2**(order+stride*j)
            b = (scale*b[1:]-b[:-1])/(scale-1)
        return b[0]

    def measure(s, omega, profile, xi, T):
        # Weak-field first-order curls, with the node at the left plane.
        v = s*omega*T
        def rhs(x, y):
            Q, P = y
            theta = xi*(1+2*profile(x))
            Qp = v*(P-theta*Q)
            return Qp, theta*Qp-v*Q
        sol = solve_ivp(rhs, (0., 1.), [0., 2.], method="DOP853",
                        rtol=4.e-14, atol=1.e-16, max_step=.02, dense_output=True)
        assert sol.success
        x = positions
        Q, P = sol.sol(x)
        Z = P-xi*(1+2*profile(x))*Q
        # G_s(x) may have either sign, need not be the same in both
        # channels, and may vanish at the node. No gains enter invert().
        gain = s*(1+.31*s)*(1.2+.32*np.cos((5+s)*x))*np.exp(.9*s*x)
        K = x*(1+.2*np.sin(8*x))
        return gain*K*Q*Z/2

    def invert(scans):
        low, finite = {}, {}
        for s in (-1, 1):
            signals, test = scans[s]
            derivative = extrapolate(signals/freqs[:, None])
            low[s] = signals/(freqs[:, None]*derivative)
            finite[s] = test/(probe*derivative)
        # The even part near the node fixes the common clock conversion.
        near = slice(len(a), -1)
        slope = (2-finite[1][near]-finite[-1][near])/depths**2
        T2 = 3*extrapolate(slope)/(4*probe**2)
        assert T2 > 0
        T = math.sqrt(T2)
        # Odd low-frequency coefficient, followed by the integral inversion.
        odd = (low[-1]-low[1])/(2*freqs[:, None])
        R = extrapolate(odd, 2, 2)/T
        q = R[-1]+(2/3)*np.dot(weights, (1/a**2-a)*R[:len(a)])
        return T, q/2

    profiles = (lambda x:x, lambda x:x**3, lambda x:x+.24*np.sin(2*np.pi*x))
    import csv
    from pathlib import Path
    rows = []
    for xi in (-.62, 0., .39):
        for name,profile in zip(("linear","cubic","sinusoidal"),profiles):
            for clock in (.8,1.37,1.9):
                scans = {}
                for s in (-1, 1):
                    low = np.array([measure(s, om, profile, xi, clock) for om in freqs])
                    scans[s] = low, measure(s, probe, profile, xi, clock)
                T, estimate = invert(scans)
                np.testing.assert_allclose([T, estimate], [clock, xi], atol=2.e-6, rtol=0.)
                rows.append([name, xi, clock, f"{T:.7f}", f"{estimate:.7f}"])
    with Path(__file__).with_name("source_recovery.csv").open("w",newline="") as fp:
        writer=csv.writer(fp,lineterminator="\n")
        writer.writerow(["shape","input_xi","input_T","recovered_T","recovered_xi"])
        writer.writerows(rows)
    print(f"{len(rows)} weak source-only Volterra reconstructions passed with unknown clock and gains.")


def verify_response():
    """Quadrature on the inner source, node expansions and spatial restrictions."""
    import math
    import numpy as np
    import sympy as sp
    from scipy.integrate import quad
    from scipy.optimize import brentq

    # Derive the local state by solving the conormal residual with fixed C=1.
    count=0
    for xi in (-1.,-.6,0.,.6,1.):
        for J in (.03,.2,1.):
            for s in (-1,1):
                values=[]
                for phase in (math.pi/2,-math.pi/2):
                    w=1.
                    Q=2*math.cos(phase/2)
                    P=3*xi*Q+2*s*math.sin(phase/2)
                    e=brentq(lambda x:x-1-J*xi*w*Q*(P-xi*w*x*Q)/2,-10.,10.)
                    values.append(3.14-1.98*e)
                a,b=values
                if xi:
                    assert abs((a+b-2*(3.14-1.98))/(a-b)-2*s*xi)<2.e-11
                else:
                    assert a==b
                count+=1
    print(f"{count} reciprocal quadrature controls passed, including zero response.")

    x,a,b=sp.symbols("x a b", real=True)
    h=sp.Function("h")
    f=sp.Integral((x-a)*(b-x)*sp.diff(h(x),x),(x,a,b))
    # Verify the end derivatives on a polynomial basis without using the result.
    for degree in range(1,9):
        test=f.subs(h(x),x**degree).doit()
        assert sp.simplify((sp.diff(test,b)-sp.diff(test,a))/(b-a)-b**degree+a**degree)==0
    for amplitude in (-.9, .23, 1.1):
        def mom(a,b):
            return quad(lambda x:(x-a)*(b-x)*(2*amplitude+.53*math.cos(2*math.pi*x)),a,b,
                        epsabs=1.e-13,epsrel=1.e-13)[0]
        steps=[.001,.0005,.00025]
        est=[(mom(0.,1.)-mom(x,1.-x))/x for x in steps]
        assert abs((8*est[2]-6*est[1]+est[0])/3-2*amplitude)<1.e-8
    print("Endpoint derivative checks passed for eight polynomial degrees and three curved profiles.")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("This verification requires Python assertions.")
    verify_source()
    verify_response()
    verify_power()
    verify_sheet_moments()
    verify_nodes()
    verify_profile()
    verify_jet()
    verify_match()
    verify_volterra()
