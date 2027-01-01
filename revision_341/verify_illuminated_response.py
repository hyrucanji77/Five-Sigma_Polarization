#!/usr/bin/env python3
"""Verification 65. What Does a Five-Sigma Polarization Rotation Identify?
Version 3.41. Exact identities and synthetic controls for the illuminated
response of (JS.149). This code takes no observational data as input.
Run with assertions enabled. Two local CSV outputs are replaced on each run.
"""


def verify_flux():
    """Kinetic two-form, metric/weight relaxation and the isolated conformal trace.

    All examples are unit tests. The discrete support is a fixed positive test
    matrix for checking identities. No element of it is an inferred parameter.
    """
    from itertools import combinations
    import sympy as sp
    import numpy as np
    from scipy.optimize import root

    # D = chi *_G F. Triple indices and pair indices are in ascending order.
    ix = range(4)
    pairs = list(combinations(ix, 2))
    triples = list(combinations(ix, 3))
    sym = sp.symbols("a b c d e f")
    F = sp.zeros(4)
    for (i, j), a in zip(pairs, sym):
        F[i, j], F[j, i] = a, -a
    W = sp.Matrix([[int(i == l)*F[j,k]-int(j == l)*F[i,k]+int(k == l)*F[i,j]
                    for l in ix] for i, j, k in triples])
    pf = sym[0]*sym[5]-sym[1]*sym[4]+sym[2]*sym[3]
    assert sp.expand(W.det()-pf**2) == 0
    assert W.subs(dict(zip(sym,(1,0,0,0,0,0)))).rank() == 2

    # Unit dark chi, flat self-dual F, arbitrary smooth change of material chart.
    point = dict(zip(sym, (1,2,3,3,-2,1)))
    F0, wedge = F.subs(point), W.subs(point)
    X = sp.symbols("t x y z")
    t, x, y, z = X
    def d1(v):
        return sp.Matrix(4,4,lambda i,j: sp.diff(v[j], X[i])-sp.diff(v[i], X[j]))
    def d2(B):
        return sp.Matrix([sp.diff(B[j,k],X[i])+sp.diff(B[k,i],X[j])
                          +sp.diff(B[i,j],X[k]) for i,j,k in triples])

    V = sp.Matrix([x*t, y*z, x**2+t*y, y**2-t*z])
    Jv = V.jacobian(X)
    pull = Jv.T*F0+F0*Jv
    assert (pull-d1((V.T*F0).T)).applyfunc(sp.expand).is_zero_matrix
    assert d2(pull).is_zero_matrix
    loading = x*(1+y*t+z**2)
    # A closed response and the chart term cancel before wedge inversion.
    free = d1([0,x*z**2,x**3,y*t])
    D1 = loading*F0+pull+free
    one = (wedge.inv()*d2(D1)).applyfunc(sp.expand)
    assert one == sp.Matrix([sp.diff(loading,c) for c in X])
    assert d1(one).is_zero_matrix
    # Unit calibration and trace = -2 p loading.
    p0 = 2*pf.subs(point)
    tr = -2*p0*loading
    assert d2(D1+tr*F0/(2*p0)).is_zero_matrix
    # Automatic conservation of dD does not imply existence of a scalar loading.
    bad = sp.zeros(4)
    bad[2,3], bad[3,2] = t**2, -t**2
    assert not d1(wedge.inv()*d2(D1+bad)).is_zero_matrix
    print("Wedge determinant, pullback, trace correction and failed integrability check passed.")

    # Check dual-ray variations with and without exchange symmetry.
    w, e, b, xi = sp.symbols("w e b xi", positive=True)
    E, B, p = w*e**2/2, w*b**2/2, w*e*b
    laws = [xi*p, xi*p*(1+B-E), 2*xi*p*B/(E+B)]
    for theta, normal in zip(laws, (xi*w,xi*w*(1-w),0)):
        at = lambda term: sp.simplify(term.subs({e:1,b:1}))
        assert at(theta) == xi*w
        assert sp.simplify(at(theta.diff(e))-normal) == 0
        assert sp.simplify(at(theta.diff(e)+theta.diff(b))-2*xi*w) == 0
        assert at(-4*w*theta.diff(w)) == -4*w*xi

    # A discrete supported stationary test with derivative couplings in space.
    # Freeze only the weak field forcing, sufficient for the J=0 tangent.
    # Local density: c (A e^2+1/A)/2 - (c-1) - J (h Theta + pi log(A)/2).
    # Add the positive quadratic support on (log A, c-1, log(d/d0)), and
    # the multiplier -C sum(e-1). All nodes here have equal weights.
    n = 11
    grid = np.linspace(0,1,n)
    w0 = 1+2*grid
    gradient = np.diff(np.eye(n),axis=0)
    support = np.kron(np.array([[6.,1.,1.],[1.,7.,-1.],[1.,-1.,5.]]),np.eye(n))
    support += np.kron(np.eye(3),gradient.T@gradient)
    assert np.linalg.eigvalsh(support)[0] > 2.
    initial = np.r_[np.ones(n),np.zeros(3*n),1.]

    def test(xi,s,case):
        v = s*.87
        k2 = v*v+2*xi*v
        a = np.sqrt(complex(k2))*grid
        Q = (2*v*grid*np.sinc(a/np.pi)).real
        Z = (2*np.cos(a)).real
        h, pi = Q*Z/2,(Q*Q+Z*Z)/4
        def fields(y):
            e = y[:n]
            alpha, c1, beta = y[n:-1].reshape(3,n)
            A, c, w = np.exp(alpha),1+c1,w0*np.exp(-beta)
            if case == 0:
                K = xi*w
                W = xi*w*e
            elif case == 1:
                K = xi*w*(1+.5*w*(1-3*e**2))
                W = xi*w*e*(1+w*(1-e**2))
            else:
                K = 2*xi*w*(1-e**2)/(1+e**2)**2
                W = 2*xi*w*e/(1+e**2)
            return e,A,c,w,K,W  # K = Theta_e, W = w Theta_w

        def read(J):
            def residual(y):
                e,A,c,w,K,W = fields(y)
                source = c*A*e-J*h*K-y[-1]
                mech = np.r_[c*(A*e**2-1/A)/2-J*pi/2,
                             (A*e**2+1/A)/2-1,J*h*W] + support@y[n:-1]
                return np.r_[source,mech,np.mean(e)-1]
            sol = root(residual,initial,tol=1.e-11)
            assert np.max(abs(residual(sol.x))) < 4.e-13
            e,A,c,w,K,W = fields(sol.x)
            flux = c*A*e
            shear = c*w*(A*e**2-1/A)/2
            trace = -2*J*w*h*W
            return np.array([flux,shear/w0,trace/(2*w0),c,A,e,
                             np.full_like(grid,sol.x[-1])])
        # Second-order forward difference at zero with J nonnegative.
        step = 3.e-7
        flux,shear,trace,c,A,e,C = (-3*read(0.)+4*read(step)-read(2*step))/(2*step)
        K0 = fields(initial)[4]
        def close(x,y):
            np.testing.assert_allclose(x,y,atol=2.e-7,rtol=2.e-7)
        close(flux-flux[0], K0*h)
        close(flux-shear,c)
        close(shear,e+A)
        close(flux[0],C)
        close(trace,-xi*w0*h)
        close(np.mean(e),0.)
        if case == 0:
            close(flux+trace,C)
        if case == 2 and xi != 0:
            close(flux,C)
            assert max(abs(trace)) > .001
        assert max(abs(c)) > .0001 and max(abs(A)) > .0001

    for xi in (-.47,0.,.71):
        for s in (-1,1):
            for case in range(3):
                test(xi,s,case)
    print("18 supported stationary tangents passed with variable metric, weight and conormal.")


def verify_work():
    """Dual virtual source work from a left electric node on w=1+2x."""
    import numpy as np
    import sympy as sp
    from scipy.integrate import solve_ivp, quad

    # The two normal-sensitive comparisons share the same value on e=b=t.
    # Both have zero e derivative at e=b=1; only the rational comparison
    # has zero e derivative on every nonzero dual preparation.
    e, b, t, w, k, j = sp.symbols('e b t w k j', real=True)
    p = k*w*e*b
    laws = (p, p*(1+(b*b-e*e)/2), 2*p*b*b/(e*e+b*b))
    for n, law in enumerate(laws):
        eq = {e:t,b:t}
        eq1 = {e:1,b:1}
        assert sp.cancel(law.subs(eq)-k*w*t*t)==0
        assert sp.cancel(law.subs({e:-t,b:t})+k*w*t*t)==0
        ke, kb = sp.diff(law,e), sp.diff(law,b)
        assert sp.cancel(ke.subs(eq1)-(k*w if n==0 else 0))==0
        assert sp.cancel((ke+kb).subs(eq)-2*k*w*t)==0
        if n==2:
            assert sp.cancel(ke.subs(eq))==0
        eta = sp.Symbol('eta')
        Pi = (e*e+t*t)/2-t*e-j*eta*law.subs(b,t)
        # At the bright stationary e, -Pi_t = e-t + J eta Theta_b.
        # The source row gives e_J=eta Theta_e in the dark.
        S = -(sp.diff(Pi,t,j)+sp.diff(Pi,t,e)*eta*ke.subs(b,t))
        assert sp.cancel(S.subs({e:1,t:1,j:0})-2*eta*k*w)==0

    # Bordered quadratic example. Eliminate three material coordinates
    # z and one multiplier in A= z'H z/2-t h'z+lambda(Bz-dt)-J Theta.
    # Theta=t q'z+r t^2/2+z'R z/2. Include the direct t dependence.
    H = sp.Matrix([[3,1,0],[1,4,1],[0,1,2]])
    B = sp.Matrix([[1,2,1]])
    h,q = sp.Matrix([2,-3,1]), sp.Matrix([-1,3,1])
    d,r = 2,3
    R = sp.diag(1,2,-1)
    D = (H-j*R).row_join(B.T).col_join(B.row_join(sp.zeros(1,1)))
    rhs = (h+j*q).col_join(sp.Matrix([d]))
    y = t*(D.inv()*rhs)
    z = y[:3,:]
    Pi = ((z.T*H*z)[0]/2-t*h.dot(z)+y[3]*((B*z)[0]-d*t)
          -j*(t*q.dot(z)+r*t*t/2+(z.T*R*z)[0]/2))
    y0 = y.subs(j,0)
    z0 = y0[:3,:]
    theta0 = t*q.dot(z0)+r*t*t/2+(z0.T*R*z0)[0]/2
    yj = D.subs(j,0).inv()*(t*q+R*z0).col_join(sp.Matrix([0]))
    direct = q.dot(z0)+r*t
    illuminated = direct+rhs.subs(j,0).dot(yj)
    dark = sp.diff(theta0,t)
    assert sp.cancel(-sp.diff(Pi,t,j).subs(j,0)-dark)==0
    assert sp.cancel(illuminated-dark)==0 and sp.cancel(illuminated-direct)!=0
    assert yj[3]!=0
    print("Dual gradient and two blind controls passed. Bordered work equality at t=1:",
          str(sp.cancel(dark.subs(t,1))))

    # Independent integration of weak optical fields and each of the
    # two contributions to the virtual work. The optical fields are
    # held when taking a partial source variation, not when scanning.
    def work(omega, s, clock, xi):
        v = s*omega*clock
        def rhs(x,y):
            Q,P = y[:2]
            theta = xi*(1+2*x)
            Z = P-theta*Q
            dQ = v*Z
            tangent = theta*Q*Z/2
            # normal and tangential terms, affine then blind.
            return dQ,theta*dQ-v*Q,tangent,tangent,0.,2*tangent
        sol = solve_ivp(rhs,(0.,1.),[0.,2.,0.,0.,0.,0.],
                        method='DOP853',rtol=6.e-14,atol=1.e-16,max_step=.05)
        assert sol.success
        a,b,c,d = sol.y[2:,-1]
        np.testing.assert_allclose([a+b,c+d,0.],[d,d,c],atol=2.e-13,rtol=3.e-13)
        z = complex(v*v+2*xi*v)
        F = lambda x: np.sinc(2*x*np.sqrt(z)/np.pi).real
        expected = 4*xi*v*quad(lambda x:x*(1+2*x)*F(x),0.,1.,
                               epsabs=1.e-13,epsrel=1.e-13)[0]
        np.testing.assert_allclose(a+b,expected,atol=2.e-12,rtol=2.e-12)
        return d

    # One physical polarization at a time, positive frequencies only.
    # The inverse uses no absolute clock conversion or work gain.
    def inverse(om,signal,s):
        c = np.polynomial.polynomial.polyfit(om/om.max(),signal/om,7)
        a,b = 13/35,38/735
        X = -c[1]/(2*a*s*c[0]*om.max())
        T2 = (4*b*X*X-c[2]/(c[0]*om.max()**2))/a
        assert T2>0.
        return X/np.sqrt(T2),np.sqrt(T2)
    count=zero=0
    om=np.linspace(.001,.040,15)
    for xi in (-.8,-.15,0.,.39,1.):
        for clock in (.8,1.37,1.9):
            for s in (-1,1):
                gain = -1.7 if s==1 else 2.1
                signal = np.array([gain*work(o,s,clock,xi) for o in om])
                if xi==0.:
                    assert not signal.any()
                    zero+=1
                else:
                    trial,T = inverse(om,signal,s)
                    np.testing.assert_allclose([trial,T],[xi,clock],rtol=0.,atol=3.e-7)
                    count+=1
    print(f"{count} dual work slope and clock reconstructions and {zero} zero controls passed.")


def verify_forms():
    """Three weak loadings at one frequency. No gains or entry maps passed to the inversion."""
    from pathlib import Path
    import csv
    import numpy as np
    from scipy.integrate import solve_ivp
    B=np.array([[0.,1.],[1.,0.]])
    def material(x,xi,shape):
        if shape=='ramp':
            return 1.24,1.,xi*(1+2*x),0.,2*xi
        d=1.09+.11*np.sin(4*x)
        if shape=='curved':
            return d,1.,xi*(1+2*x**3),0.,6*xi*x*x
        c=.27*np.cos(3*x)
        Y=np.exp(.09*np.sin(3*x))
        alpha=Y*(.18+xi*(1+2*x**3))
        return d,Y,alpha,c,6*xi*x*x+c*alpha/Y
    def experiment(xi,shape,s):
        # Independent integral of the Q,P curls, not of the response matrices.
        n,Y,al,_,_=material(0.,xi,shape)
        R=np.array([[1.,.21*s],[-.13,.84*s]])
        def rhs(x,pair):
            n,Y,alpha,_,_=material(x,xi,shape)
            q,p=pair.reshape(2,2)
            qp=s*n*(p-alpha*q)/Y
            return np.r_[qp,alpha*qp-s*n*Y*q]
        initial=np.vstack((R[0],al*R[0]+Y*R[1]))
        sol=solve_ivp(rhs,(0.,1.),initial.flatten(),rtol=3.e-14,atol=2.e-15,
                      max_step=.012,method="DOP853",dense_output=True)
        assert sol.success
        def read(x):
            _,Y,alpha,_,_=material(x,xi,shape)
            q,p=sol.sol(x).reshape(2,2)
            z=(p-alpha*q)/Y
            gain=s*(1.41+.17*np.cos(5*x)+.25*s)*np.exp(-.8*x)
            def test(b):
                return gain*(q@b)*(z@b)/2
            return np.array([test([1.,0.]),test([0.,1.]),test([1.,1.])])
        return read
    def normalized(signals):
        a,b,c=signals
        m=np.array([[a,(c-a-b)/2],[(c-a-b)/2,b]])
        assert np.linalg.det(m)<0
        return m/np.sqrt(-np.linalg.det(m))
    def invariant(read,x):
        h=1.e-4
        m=lambda i:normalized(read(x+i*h))
        derivative=(m(-2)-8*m(-1)+8*m(1)-m(2))/(12*h)
        return -np.linalg.det(derivative)/4
    def discrete(read,x,h):
        a,b=[normalized(read(t)) for t in (x,x+h)]
        t=np.trace(np.linalg.solve(a,b))/2
        assert t>=-1.
        return (np.arccos(t)**2 if t<=1. else -np.arccosh(t)**2)/(4*h*h)
    def combine(kp,km):
        nu=np.sqrt((kp+km)/2)
        return nu,(kp-km)/(2*nu)
    rows=[]
    nodes,weights=np.polynomial.legendre.leggauss(32)
    positions=.5+.475*nodes
    for shape in ("ramp","curved","variable_Y"):
        for xi in (-.8,-.22,0.,.41,.83):
            # An independent local normal sensitivity may be nonzero even for xi=0.
            plus,minus=[experiment(xi,shape,s) for s in (1,-1)]
            a=[]; target=[]; err=[]
            for x in positions:
                nu,g=combine(invariant(plus,x),invariant(minus,x))
                n,y,al,c,gg=material(x,xi,shape)
                err.append(max(abs(nu-n),abs(g-gg)))
                a.append(g);target.append(gg)
            assert max(err)<2.e-8
            angle=.475*weights@np.array(a)/2
            expected=.475*weights@np.array(target)/2
            assert abs(angle-expected)<2.e-9
            if shape=='ramp':
                nu,g=combine(discrete(plus,.13,.53),discrete(minus,.13,.53))
                np.testing.assert_allclose([nu,g/2],[1.24,xi],rtol=1.e-9,atol=1.e-9)
            rows.append([shape,xi,format(expected,'.8f'),format(angle,'.8f')])
    with Path(__file__).with_name("three_probes.csv").open("w",newline="") as fp:
        writer=csv.writer(fp,lineterminator="\n")
        writer.writerow(["profile","trial_xi","target_half_integral_025_975","recovered_half_integral_025_975"])
        writer.writerows(rows)
    print("15 one-frequency tests passed with 3 loading directions and 32 depths.")
    print("All 5 two-depth ramp tests passed, including both oscillatory and hyperbolic channels.")


def verify_local():
    """Drive the nonlinear conormal row, then estimate the dark derivative from finite J."""
    import numpy as np
    from scipy.integrate import solve_ivp
    from scipy.optimize import newton
    depths=np.linspace(0.,1.,17)
    def solve(xi,s,u,J,case):
        def fields(x,q,p):
            w=1+2*x
            k=xi*w
            def both(e):
                if case==0:
                    return k*e,k
                if case==1:
                    return k*e*(1+.25*w*w*(e*e-1)**2),k*(1+.25*w*w*(e*e-1)**2+w*w*e*e*(e*e-1))
                return 2*k*e/(1+e*e),2*k*(1-e*e)/(1+e*e)**2
            def residual(e):
                th,K=both(e)
                return e-1-J*K*q*(p-th*q)/2
            e=newton(residual,1.,tol=5.e-15)
            th,K=both(e)
            return e,th,p-th*q
        def rhs(x,y):
            q,p=y
            e,th,z=fields(x,q,p)
            return s*u*z,s*u*(th*z-q)
        sol=solve_ivp(rhs,(0.,1.),[0.,2.],t_eval=depths,rtol=1.e-12,atol=1.e-14,method="DOP853")
        assert sol.success
        e=np.array([fields(x,q,p)[0] for x,(q,p) in zip(depths,sol.y.T)])
        return (1+2*depths)*(e*e-1)/4
    count=0
    for xi in [-.51,0.,.58]:
        for s in (-1,1):
            for u in (.49,1.02,1.16,1.85):
                for case in range(3):
                    step=2.e-7
                    est=(4*solve(xi,s,u,step,case)-solve(xi,s,u,step*2,case))/(2*step)
                    v=s*u; z=v*v+2*xi*v
                    w=1+2*depths
                    target=xi*w*w*v*depths*np.sinc(2*depths*np.sqrt(complex(z))/np.pi).real
                    if case==2:
                        target*=0
                    np.testing.assert_allclose(est,target,atol=5.e-7,rtol=5.e-7)
                    count+=1
    print(f"{count} finite illumination tangents passed, including blind normal laws and a cutoff.")


def verify_reflection():
    """Signed-frequency symmetries of fixed nonlocal linear readouts of h and pi."""
    import numpy as np
    from scipy.integrate import solve_ivp
    from scipy.optimize import minimize_scalar
    from scipy.special import i0

    x = np.linspace(0,1,71)
    T = 1.23
    sensor = np.exp(.4*x)/len(x)
    # An arbitrary fixed spatial mixing of the two weak source loads.
    A = np.exp(-21*(x[:,None]-x[None,:])**2)/len(x)
    B = np.sin(5*x[:,None]*x[None,:])/len(x)
    def solve(lam,xi):
        v = T*lam
        def rhs(y,z):
            q,p,_ = z
            theta = xi*(1+2*y)
            ind = p-theta*q
            return v*ind,v*(theta*ind-q),q*ind/2
        sol = solve_ivp(rhs,(0.,1.),(0.,2.,0.),t_eval=x,method="DOP853",
                        rtol=1.e-12,atol=1.e-14)
        assert sol.success
        q,p,primitive = sol.y
        ind = p-xi*(1+2*x)*q
        h,pi = q*ind/2,(q*q+ind*ind)/4
        np.testing.assert_allclose(pi,1-2*xi*primitive,atol=3.e-11,rtol=3.e-11)
        return h,pi

    def normed(lam,xi):
        h,pi = solve(lam,xi)
        return (A@h+B@(pi-1))/lam
    def vector(lam,xi,t,grid):
        z = (t*lam)**2+2*t*lam*xi
        return 2*t*grid*np.sinc(2*grid*np.sqrt(z+0j)/np.pi).real

    # The azimuthal integral of exp(-2*x*xi*n_1) over S^2 is a modified Bessel I0.
    roots,weights = np.polynomial.legendre.leggauss(48)
    for xi in (-.54,0.,.79):
        c = -xi/T
        for offset in (.09,.86,2.27,3.67):
            a,b=c+offset,c-offset
            np.testing.assert_allclose(normed(a,xi),normed(b,xi),atol=1.e-10,rtol=0.)
            h,_=solve(a,xi)
            np.testing.assert_allclose(h/a,vector(a,xi,T,x),atol=1.e-10,rtol=0.)
            np.testing.assert_allclose(h/a,vector(a,2*xi,2*T,x/2),atol=1.e-10,rtol=0.)
            kernel=i0(2*xi*x[:,None]*np.sqrt(1-roots**2))*np.cos(2*T*offset*x[:,None]*roots)
            np.testing.assert_allclose(T*x*(kernel@weights),h/a,atol=1.e-10,rtol=0.)
        # A scalar average of one sign has a peak at the symmetry center.
        f=lambda lam: -abs(sensor@vector(lam,xi,T,x))
        opt=minimize_scalar(f,bounds=(-1.,1.),method="bounded",options={"xatol":1.e-10})
        assert abs(opt.x-c)<2.e-7
        assert f(c) <= min(f(z) for z in np.linspace(-6.,6.,181))+1.e-12
        # A single extra source pattern leaves a rank-one signature at the center.
        def recorded(lam):
            return normed(lam,xi)+(1+x**2)*np.sin(2.3*lam)
        def singular(center):
            residual = np.column_stack([recorded(center+y)-recorded(center-y)
                                        for y in (.09,.86,2.27,3.67)])
            return np.linalg.svd(residual,compute_uv=False)
        assert singular(c)[1]<1.e-8 and singular(c+.28)[1]>1.e-3
    print("Three nonlocal controls passed reflection, peak, pattern rank and sphere-average tests.")


def verify_spectrum():
    """Single-depth weak source zeros, opposite launches and rigorous frequency bounds.

    b=1. Shoot the lifted angle, then test the roots independently in the
    electric and excitation curls. No optical phase or calibrated gain
    occurs in the product roots. All examples use synthetic dark profiles.
    """
    from pathlib import Path
    from math import pi, sin, cos, sqrt
    import csv
    import numpy as np
    from scipy.integrate import solve_ivp, quad
    from scipy.optimize import brentq

    def integral(f):
        return quad(f, 0., 1., epsabs=2.e-11, epsrel=2.e-11, limit=200)[0]

    profiles = {
        "ramp": (lambda x:x, lambda x:1., lambda x:0., lambda x:0., 1.),
        "cubic": (lambda x:x**3, lambda x:3*x*x, lambda x:6*x, lambda x:6., 3.),
        "sinusoidal": (lambda x:x+.24*sin(2*pi*x), lambda x:1+.48*pi*cos(2*pi*x),
                       lambda x:-.96*pi*pi*sin(2*pi*x), lambda x:-1.92*pi**3*cos(2*pi*x),
                       1+.48*pi)
    }
    rows = []
    cases = 0
    for name, (g,g1,g2,g3,bound) in profiles.items():
        # A nonvanishing source detector sensitivity is assumed at each face.
        for xi in (-.6,.6):
            T = .8 if xi<0 else 1.37
            theta = lambda x:xi*(1+2*g(x))
            a = lambda x:2*xi*g1(x)
            ap = lambda x:2*xi*g2(x)
            app = lambda x:2*xi*g3(x)
            M = 2*abs(xi)*bound
            V = integral(lambda x:abs(ap(x)))
            A2 = integral(lambda x:a(x)**2)
            C = ((abs(ap(0))+abs(ap(1))+integral(lambda x:abs(app(x))))/4+
                 9*integral(lambda x:abs(a(x)*ap(x)))/8+
                 3*integral(lambda x:abs(a(x))**3)/4)
            assert abs(integral(a)-2*xi)<2.e-12

            def root(s,n,reverse=False):
                p = n*pi/2
                # Constant comparison coefficients +/-M bracket this
                # winding number even when neighboring brackets overlap.
                b = sqrt(p*p+M*M/4)
                def residual(u):
                    def rhs(x,y):
                        return [u+s*a(1-x if reverse else x)*sin(y[0])**2]
                    sol = solve_ivp(rhs, (0.,1.), [0.], method="DOP853",
                                    rtol=3.e-12, atol=1.e-13, max_step=1./(3*n))
                    assert sol.success
                    return sol.y[0,-1]-p
                u = brentq(residual,b-M/2-1.e-8,b+M/2+1.e-8,
                           xtol=2.e-12, rtol=2.e-13)
                v = s*u
                # Check via original first-order field equations on the
                # physical interval, preserving the same laboratory s.
                def curls(x,f):
                    Q,P = f
                    k = theta(x)
                    qp = v*(P-k*Q)
                    return [qp,k*qp-v*Q]
                span = (1.,0.) if reverse else (0.,1.)
                sign = -1 if reverse else 1
                sol = solve_ivp(curls,span,[0.,2.*sign],method="DOP853",
                                atol=2.e-14, rtol=4.e-13,dense_output=True)
                assert sol.success
                xs = np.linspace(*span, 40*n+101)
                Q,P = sol.sol(xs)
                Z = P-np.array([theta(y) for y in xs])*Q
                # Inward y=Q/(2v), with dy/d(inward depth)=sign*Z/2.
                psi = np.unwrap(np.arctan2(s*Q,sign*Z))
                assert abs(psi[-1]-p)<1.5e-8
                G = (.73+.17*s)*(1+2*span[1])
                assert abs(G*Q[-1]*Z[-1]/2.)<7.e-8
                assert abs((Z if n%2 else Q)[-1])<5.e-8
                assert abs((Q if n%2 else Z)[-1])>.05
                E = 2*s*(u+s*xi-p)
                assert abs(E)<=(V/2+A2)/u+5.e-8
                assert abs(E-s*A2/(4*u))<=C/u**2+5.e-8
                return u

            mu = (pi/2)**2
            lower = upper = 0.
            for reverse in (False,True):
                um,up = [root(s,1,reverse) for s in (-1,1)]
                if not reverse:
                    first = um,up
                f = (lambda x:cos(pi*x/2)) if reverse else (lambda x:sin(pi*x/2))
                nu = 2*integral(lambda x:a(x)*f(x)**2)
                lo,hi = um-mu/um,mu/up-up
                assert lo-2.e-9<=nu<=hi+2.e-9
                assert um*up<=mu+2.e-9
                if name=="ramp":
                    assert abs(hi-lo)<2.e-9
                else:
                    assert hi-lo>1.e-4
                lower += lo/4
                upper += hi/4
            assert lower-2.e-9<=xi<=upper+2.e-9
            last_m = last_p = 0.
            for n in (1,2,4,8,16,32):
                um,up = first if n==1 else [root(s,n) for s in (-1,1)]
                assert um>last_m and up>last_p
                last_m,last_p = um,up
                wm,wp = um/T,up/T
                ratio = n*pi/4*(sqrt(wm/wp)-sqrt(wp/wm))
                halfgap = (um-up)/2
                basic = (V/8+A2/4)*(1/um+1/up)
                sharp = A2*abs(1/um-1/up)/16+C*(1/um**2+1/up**2)/4
                assert abs(halfgap-xi)<=min(basic,sharp)+3.e-8
                if name=="ramp":
                    assert abs(ratio-xi)<2.e-8 and abs(halfgap-xi)<2.e-8
                if n==32:
                    assert abs(halfgap-xi)<.003 and abs(ratio-xi)<.003
                    assert abs(n*pi/(wm+wp)-T)<.003
                cases+=1
                rows.append([name,xi,n]+[f"{r:.7f}" for r in
                            (um,up,halfgap,ratio,lower,upper,basic,sharp)])
    with Path(__file__).with_name('spectral.csv').open("w",newline="") as fp:
        writer=csv.writer(fp,lineterminator="\n")
        writer.writerow(["shape","input_xi","index","u_minus","u_plus",
                         "half_gap","ratio_estimate","first_root_lower","first_root_upper",
                         "first_order_error_bound","second_order_error_bound"])
        writer.writerows(rows)
    print(f"{cases} weak source-zero pairs passed winding, parity and finite-index bounds.")
    print("Six two-direction intervals passed, with equality only for the ramp controls.")


def verify_tracecheck():
    """Check both source trace sums on [0,1]. The computed tail is tested
    against independent Green integrals, not the finite matrix trace.
    """
    import numpy as np
    from math import pi, cos, sin
    from scipy.integrate import quad, solve_ivp
    from scipy.linalg import eigvalsh

    def integrate(f):
        return quad(f, 0., 1., epsabs=1.e-12, epsrel=1.e-12)[0]

    cases = 0
    for q,c,d,T in ((1.2,0.,0.,1.37), (1.2,.8,1.9,.8), (-1.2,.8,-1.9,1.7)):
        # Dark gradient and its exact cosine moments.
        def a(x):
            return q+c*cos(pi*x)+d*cos(2*pi*x)
        def moment(k):
            return q*(k==0)+.5*c*(k==1)+.5*d*(k==2)
        M = abs(q)+abs(c)+abs(d)
        target = dict(L=integrate(lambda x:x*a(x)),
                      R=integrate(lambda x:(1-x)*a(x)),
                      DD=integrate(lambda x:x*(1-x)*a(x)))
        L_target = T*integrate(lambda x:(2*x-x*x)*a(x))
        assert abs(target["L"]+target["R"]-q)<1.e-12
        assert abs(T*(target["L"]+target["DD"])-L_target)<1.e-12
        roots = {}
        for bc in ("L","R","DD"):
            # Normalized mixed sine or cosine basis, or Dirichlet sine basis.
            for m in (24,48):
                j = np.arange(1,m+1)
                p = pi*(j-(0 if bc=="DD" else .5))
                delta = np.abs(j[:,None]-j)
                sigma = j[:,None]+j-(0 if bc=="DD" else 1)
                mat = moment(delta)+(1 if bc=="R" else -1)*moment(sigma)
                D = np.diag(1/p)
                A = D @ mat @ D
                K = np.block([[A,D],[D,np.zeros_like(D)]])
                lam = eigvalsh(K)
                assert lam[m-1]<0<lam[m]
                pair = lam[:m]+lam[:m-1:-1]
                assert abs(pair.sum()-np.trace(A))<1.e-12
                # Finite trace is distinct from the continuum partial sum.
                # It converges to the Green trace with the same diagonal bound.
                full = 1/6 if bc=="DD" else .5
                assert abs(pair.sum()-target[bc])<=M*(full-np.sum(1/p**2))+1.e-12
                u = np.stack((1/lam[:m-1:-1],-1/lam[:m]),axis=0)[:,:8]
                if m==24:
                    coarse=u
                else:
                    assert np.max(abs(coarse-u))<5.e-10
                    roots[bc]=u
            # Independent ODE, first 8 roots of each polarity. The lifted
            # angle verifies both the terminal zero and its absolute index.
            v = roots[bc].reshape(-1)
            signs = np.repeat([1.,-1.],8)
            def rhs(x,psi):
                return v+signs*a(1-x if bc=="R" else x)*np.sin(psi)**2
            sol=solve_ivp(rhs,(0.,1.),np.zeros_like(v),method="DOP853",
                          atol=2.e-13,rtol=3.e-13,max_step=.01)
            assert sol.success
            assert np.max(abs(sol.y[:,-1]-np.tile(p[:8],2)))<1.e-9
        dif = {bc:1/u[0]-1/u[1] for bc,u in roots.items()}
        for n in (1,2,4,8):
            W = np.sum(1/(pi*(np.arange(n)+.5))**2)
            Wdd = np.sum(1/(pi*(np.arange(n)+1.))**2)
            part = {k:v[:n].sum() for k,v in dif.items()}
            xi_partial = (part["L"]+part["R"])/2
            L_partial = T*(part["L"]+part["DD"])
            assert abs(xi_partial-q/2)<=M*(.5-W)+2.e-10
            assert abs(L_partial-L_target)<=T*M*(2/3-W-Wdd)+2.e-10
            assert .5-W<1/(pi*pi*n)
            accelerated = xi_partial/(2*W)
            if c==d==0.:
                assert abs(accelerated-q/2)<1.e-11
            if n==8:
                assert abs(accelerated-q/2)<5.e-5
            cases+=1
    print(f"{cases} source trace controls passed for the signed slope, L(1) and both tails.")


def verify_admittance():
    """Variable admittance, signed Green trace and endpoint normalization.
    All coordinates are r-rescaled to [0,1]. Only l*Y and l*Delta(alpha)
    enter the measured normalization. l=1 in these synthetic trials.
    """
    import numpy as np
    from scipy.integrate import solve_ivp
    from scipy.linalg import cholesky, eigvalsh
    from math import pi, cos, sqrt

    for tilt in (0.,.18):
        # Y^2=1.3^2+.25(1−cos(2πr))+tilt*cos(πr)>0.
        # alpha_r=1.2+.8 cos(πr)+1.9 cos(2πr).
        def rhs(r,y):
            h = cos(pi*r)
            k = cos(2*pi*r)
            a = 1.2+.8*h+1.9*k
            y2 = 1.3**2+.25*(1-k)+tilt*h
            return np.array([y[1],-(freq*a+freq**2*y2)*y[0]])
        freqs=np.array([-.7,.54])
        direct=[]
        for freq in freqs:
            sol=solve_ivp(rhs,(0.,1.),[0.,1.],method="DOP853",rtol=3.e-13,atol=1.e-14)
            assert sol.success
            direct.append(sol.y[:,-1])
        for m in (128,256):
            data = {}
            for bc in ("L","R","D"):
                j = np.arange(1,m+1)
                p = pi*(j-(0 if bc=="D" else .5))
                dif = np.abs(j[:,None]-j)
                add = j[:,None]+j-(0 if bc=="D" else 1)
                def matrix(moments):
                    def f(k):
                        return sum(v*(k==i) for i,v in enumerate(moments))
                    mat=f(dif)+(1 if bc=="R" else -1)*f(add)
                    return mat/p[:,None]/p[None,:]
                A = matrix([1.2,.4,.95])
                B = cholesky(matrix([1.3**2+.25,tilt/2,-.125]),lower=True)
                lam = eigvalsh(np.block([[A,B],[B.T,np.zeros_like(B)]]))
                assert lam[m-1]<0<lam[m]
                data[bc]=np.stack((lam[:m-1:-1],lam[:m]))
            # Check the products against independently solved Cauchy fields.
            errors=[]
            for freq,(y,yp) in zip(freqs,direct):
                errors.extend([abs(np.prod(1-freq*data["D"])-y),
                               abs(np.prod(1-freq*data["L"])-yp)])
            if m==128:
                coarse=errors
                continue
            assert max(errors)<.0012 and max(errors)<.52*max(coarse)
            q = data["L"].sum()+data["R"].sum()
            assert abs(q-1.2)<.001
            endpoints=[]
            for launch in ("L","R"):
                dn,dd=data[launch],data["D"]
                # Geometric mean of absolute ratios at the two signed
                # midpoints, mixed and Dirichlet root number 16.
                h = (1/dn[:,15]+1/dd[:,15])/2
                def logp(r):
                    return np.sum(np.log(np.abs(1-h[:,None,None]*r)),axis=(1,2))
                estimate=np.exp(np.mean(logp(dn)-logp(dd)-np.log(abs(h))))
                target=sqrt(1.3**2+(1 if launch=="R" else -1)*tilt)
                assert abs(estimate-target)<.002
                endpoints.append(estimate)
            if tilt==0.:
                assert abs(q/(2*np.mean(endpoints))-1.2/2.6)<.001
            else:
                assert abs(endpoints[0]-endpoints[1])>.1
    print("Variable-admittance checks passed for paired products, two traces and end scales.")


def verify_rank():
    """Independent trace patterns, triangular source response and finite-rank ambiguity."""
    from itertools import combinations
    import sympy as sp
    import numpy as np
    from scipy.integrate import solve_ivp

    # A=Q/v solves A''=-(v^2+v theta')A, A(0)=0, A'(0)=2.
    # Use actual derivatives. h/v = A A'/2.
    v = sp.symbols("v")
    n = 5
    deriv = sp.symbols("t1:"+str(2*n+1))
    a = [sp.S.Zero, sp.Integer(2)]
    for m in range(2*n):
        a.append(sp.expand(-v*v*a[m]-v*sum(sp.binomial(m,j)*deriv[j]*a[m-j]
                                            for j in range(m+1))))
    jets = []
    for k in range(n):
        m = 2*k+1
        f = sp.expand(sum(sp.binomial(m,i)*a[i]*a[m+1-i] for i in range(m+1))/2)
        poly = sp.Poly(f,v)
        assert poly.degree()==2*k and poly.LC()==2*(-4)**k
        even = sp.expand((f+f.subs(v,-v))/2)
        assert not any(even.coeff(v,2*j+1) for j in range(k))
        jets.append(even)
    # Ramp specialization. h/v = 2*x*sinc(2*x*sqrt(v^2+2v xi)).
    lam = sp.symbols("lam")
    ramp = dict.fromkeys(deriv,0)
    ramp[deriv[0]] = 2*lam
    for k,f in enumerate(jets):
        expected = (-4)**k*((v*v+2*v*lam)**k+(v*v-2*v*lam)**k)
        assert sp.expand(f.subs(ramp)-expected)==0
    # Four independent channels are required to compensate these four shapes.
    # Multiplying every function by a common nonzero weight does not affect rank.
    m = 4
    T = sp.Rational(6,5)
    omega = [sp.Rational(j,5) for j in (1,3,5,7)]
    V = sp.Matrix(m,m,lambda k,j: omega[j]**(2*k))
    curved = dict.fromkeys(deriv,0)
    curved[deriv[1]], curved[deriv[2]] = 2*lam, 6*lam
    L = sp.Matrix(m,m,lambda k,j: T*lam*jets[k].subs(curved).subs(v,T*omega[j]))
    tri = (L*V.inv()).applyfunc(sp.expand)
    for k in range(m):
        assert tri[k,k]==2*(-4)**k*lam*T**(2*k+1)
        assert all(tri[k,j]==0 for j in range(k+1,m))
    # Distinct amplitudes may agree in one diagonal when the clocks differ.
    # Here T' = 2 T and xi' = xi/8. The k=1 diagonal exactly coincides.
    alt = sp.Matrix(m,m,lambda k,j: (2*T/8)*jets[k].subs(curved)
                    .subs({v:2*T*omega[j],lam:sp.Rational(1,8)}))
    assert (L.subs(lam,1)-alt).rank()==3

    # One unknown additive spatial pattern, arbitrary frequency coefficients.
    # Construct the record matrix then fit the common real zero of all 2-minors.
    H = sp.Matrix(3,3,lambda k,j:T*lam*jets[k].subs(ramp).subs(v,T*omega[j]))
    bias = sp.Matrix([2,-3,5])*sp.Matrix([[3,1,-4]])
    assert bias.rank()==1
    pairs = list(combinations(range(3),2))
    for truth in (sp.Rational(-2,3),0,sp.Rational(2,5)):
        observed = H.subs(lam,truth)+bias
        residual = observed-H
        polys = [sp.Poly(residual.extract(rows,cols).det(),lam) for rows in pairs for cols in pairs]
        g = polys[0]
        for p in polys[1:]:
            g = g.gcd(p)
        assert g.monic().as_expr()==lam-truth

    # Numerically solve both curls at actual positive frequencies.
    # The first 4 independent trace profiles on a finite mesh certify rank >=4.
    x = np.linspace(.03,1,64)
    count = 0
    for shape in (lambda x:x, lambda x:(x*x+x**3)/2, lambda x:x+.13*np.sin(2*np.pi*x)):
        for xi in (-.55,.38):
            cols = []
            for u in (.65,1.65,2.65,3.65):
                def wave(s):
                    def rhs(y, state):
                        Q,P = state
                        theta = xi*(1+2*shape(y))
                        Qp = s*u*(P-theta*Q)
                        return Qp,theta*Qp-s*u*Q
                    sol = solve_ivp(rhs,(0.,1.),[0.,2.],method="DOP853",rtol=1.e-12,
                                    atol=1.e-14,t_eval=x)
                    assert sol.success
                    Q,P = sol.y
                    h = Q*(P-xi*(1+2*shape(x))*Q)/2
                    return -2*xi*(1+2*x)**2*h
                col = (wave(1)-wave(-1))/(2*u)
                cols.append(col/np.linalg.norm(col))
            assert np.linalg.svd(np.column_stack(cols),compute_uv=False)[-1] > 1.e-6
            count += 1
    print("Exact trace rank, triangular coefficients and 3 rank-one interference inversions passed.")
    print(f"{count} full-rank numerical trace matrices passed for linear and curved profiles.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions to run verification.")
    verify_flux()
    verify_work()
    verify_forms()
    verify_local()
    verify_reflection()
    verify_spectrum()
    verify_tracecheck()
    verify_admittance()
    verify_rank()
