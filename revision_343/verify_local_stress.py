#!/usr/bin/env python3
"""What Does a Five-Sigma Polarization Rotation Identify? v3.43
Verification 67. Local stress, constraints, reflected frequencies and signed recovery.
Run with assertions enabled from a working directory. Generates intervals.csv and
modulation.csv. Uses numpy, scipy and sympy. No observational inputs or fitted data.
"""


def verify_content():
    """Coordinate-density envelope. These are algebraic checks, not fitted data."""
    import sympy as sp

    w, T = sp.symbols("w T", positive=True)
    h, dw, ell, xi = sp.symbols("h dw ell xi")
    Lw, Lww, Tw = sp.symbols("Lw Lww Tw")
    # The trace differentiates coordinate work before division by current volume.
    L = sp.Function("L")
    W = w*sp.exp(-4*ell)
    assert sp.simplify((-W/2*L(W).diff(ell)).subs(ell,0)-2*w**2*L(w).diff(w)) == 0

    # Two material coordinates and an equality multiplier. No inverse is used.
    a, b, c, u, v = sp.symbols("a b c u v")
    D = sp.Matrix([[a,b,u],[b,c,v],[u,v,0]])
    zw = sp.Matrix(sp.symbols("zw0:3"))
    dz = sp.Matrix(sp.symbols("dz0:3"))
    k = sp.Matrix(sp.symbols("k0:3"))  # L_zw, including the explicit constraint derivative
    t = sp.Matrix(sp.symbols("t0:3"))  # Theta_z
    dark = D*zw + k
    lit = D*dz + k*dw - T*h*t
    raw = 4*w*Lw*dw + 2*w**2*(Lww*dw + k.dot(dz) - T*h*Tw)
    reduced = (4*w*Lw+2*w**2*(Lww+k.dot(zw)))*dw - 2*T*w**2*h*(Tw+t.dot(zw))
    assert sp.expand(raw-reduced-2*w**2*(dark.dot(dz)-zw.dot(lit))) == 0

    # Manufactured moving constraint. The full Hessian is singular on the dark ramp.
    # The multiplier reaction cancels exactly the continuation vanishing on the ramp.
    y, lam, J, q = sp.symbols("y lam J q")
    G = y**2/2 + lam*(y-w**2) - w**4/2
    theta = w*(y-w**2) + xi*w + q
    work = G - J*T*h*theta
    dark_state = {y:w**2, lam:-w**2}
    H = sp.hessian(G,(w,y,lam)).subs(dark_state)
    assert H*sp.Matrix([1,2*w,-2*w]) == sp.zeros(3,1)
    state = sp.solve([work.diff(y),work.diff(lam)],(y,lam),dict=True)[0]
    assert state == {y:w**2, lam:-w**2+J*T*h*w}
    direct = -2*T*w**2*h*theta.diff(w).subs(dark_state)
    reaction = (2*w**2*G.diff(w)).subs(state).diff(J)
    full = (2*w**2*work.diff(w)).subs(state).diff(J)
    assert sp.simplify(reaction + 4*T*w**4*h) == 0
    assert sp.simplify(full-direct-reaction) == 0
    assert sp.simplify(full+2*T*w**2*h*xi) == 0
    assert sp.simplify(full.subs(xi,0)) == 0 and theta.subs(dark_state).diff(q) == 1
    print("Coordinate trace, bordered envelope residual and moving-constraint check passed.")


def verify_bulk():
    """Manufactured scalar profile. Neither potential nor drives below are inferred data."""
    import numpy as np
    import sympy as sp
    from scipy.sparse import diags, bmat
    from scipy.sparse.linalg import splu

    q = sp.symbols("q", positive=True)
    mu = 1-sp.exp(-q)
    # U=x, w=1+2x=2q^4, Omega=1/q; parameters and field units set to one.
    def dx(expr):
        return sp.diff(expr,q)/(4*q**3)
    V0 = -q**2-(q+2)**2*sp.exp(-q)
    PU = (q*mu.diff(q)-2*mu)/(4*q**2)
    PUU = (4-(q*q+3*q+4)*sp.exp(-q))/(16*q**6)
    assert sp.simplify(dx(V0)-PU)==0
    assert sp.simplify(dx(PU)-PUU)==0
    assert sp.simplify(dx(mu/q**2)-PU/q**4)==0
    phi, E, j, load, dc, f, g = sp.symbols("phi E j load dc f g")
    chi = (1+phi*phi)/2
    pot = (phi**2-1)**2/4+V0-(phi-1)*q**4
    phase = pot.diff(phi)/q**4 + chi.diff(phi)*(E**2+1)/2
    assert phase.subs({phi:1,E:1})==0
    # Linearize the two material equations and the normal conormal law.
    dE = load+dc-f
    var = {phi:1+j*f,E:1+j*dE,q:q+j*g/(4*q**3)}
    def tangent(expr):
        return sp.expand(sp.diff(expr.subs(var,simultaneous=True),j).subs(j,0))
    assert sp.simplify(tangent(chi*E-j*load)-dc)==0
    dphase = phase.diff(phi)*f+phase.diff(E)*dE+dx(pot.diff(phi))*g/q**4
    assert sp.simplify(dphase.subs({phi:1,E:1})-((2*f-g)/q**4+load+dc))==0
    M = q**2/2+(1+q)*sp.exp(-q)-1
    assert sp.simplify(M.diff(q)-q*mu)==0
    traceU = q*q*mu-4*M
    slope = (q*mu.diff(q)-2*mu)/(mu+q*mu.diff(q))
    assert sp.simplify(traceU.diff(q)-slope*q*(q*mu).diff(q))==0
    assert sp.limit(traceU.diff(q)/(q*mu).diff(q),q,0)==0
    assert sp.limit(traceU/(q*mu),q,0)==0
    # If H=Omega^2 lambda g', q_dot=q g', U'=1, flux and trace agree.
    lam = (q*mu).diff(q)
    assert sp.simplify(q*traceU.diff(q)-q**4*slope*lam/q**2)==0
    print("Stationary scalar background, differentiated conormal and AQUAL flux checks passed.")

    # Independent scale test in an orthonormal dark frame, q>0.
    # Keep just the exact 2-jet of M. u0 = mu, u1 = y mu', a = sigma epsilon.
    p, a, u0, u1, t, r, s = sp.symbols("p a u0 u1 t r s")
    dQ = (q+s)*sp.exp(-t)-q
    PM = (u0*q**2-a*p**2)/4 + u0*q*dQ + (u0+u1)*dQ**2/2
    density = a*(p+r)**2*sp.exp(2*t)/2 + sp.exp(4*t)*PM
    origin = {t:0, r:0, s:0}
    assert sp.simplify(density.diff(t).subs(origin)) == 0
    Hess = sp.hessian(density, (t,r,s)).subs(origin)
    assert sp.simplify(Hess[0,0]+2*a*p**2+(2*u0-u1)*q**2) == 0
    direction = sp.Matrix([1,-2*p,-(2*u0-u1)*q/(u0+u1)])
    d = 6*a*p**2+3*u0*q**2*(2*u0-u1)/(u0+u1)
    assert (Hess*direction+sp.Matrix([d,0,0])).applyfunc(sp.simplify) == sp.zeros(3,1)
    print("Stationary pure scale curvature and relaxed gradient symbol passed.")

    # Conservative, centered Dirichlet approximation of the reduced tangent.
    # Also check original rows with E and the mean multiplier put back.
    def trial(n):
        step=1/n
        x=np.arange(1,n)*step
        w=1+2*x
        q=(w/2)**.25
        A=q**(-4)
        ph=-w/2
        pu=(q*np.exp(-q)-2*(-np.expm1(-q)))/(4*q**2)
        puu=(4-(q*q+3*q+4)*np.exp(-q))/(16*q**6)
        lam=1+(q-1)*np.exp(-q)
        assert np.min(puu)>0 and np.min(lam)>0
        r=(.5+(np.arange(n)+.5)*step)**.25
        def stiff(a):
            return diags([-a[1:-1],a[:-1]+a[1:],-a[1:-1]],[-1,0,1])/step**2
        Dp=stiff(1/r**2)
        Du=stiff((1+(r-1)*np.exp(-r))/r**2)
        D=splu(bmat([[Dp+diags(2*A),-diags(A)],[-diags(A),Du+diags(A*puu)]],format="csc"))
        def solve(load):
            return np.split(D.solve(np.r_[-load,np.zeros_like(x)]),2)
        f1,g1=solve(np.ones_like(x))
        norm=lambda r: float(np.linalg.norm(r)*np.sqrt(step))
        avg=lambda r: step*np.sum(r)
        out=[]
        for fixmean in (False,True):
            for m in (1,4,16,64,256,0):
                load=w*np.sqrt(2)*np.sin(m*np.pi*x) if m else np.ones_like(x)
                f,g=solve(load)
                # Uniform drive in this last control is constant also at the endpoints.
                rhs_mean=avg(load) if m else 1.
                dc=(avg(f)-rhs_mean)/(1-avg(f1)) if fixmean else 0.
                f,g=f+dc*f1,g+dc*g1
                E=load+dc-f
                assert abs(avg(E)+step*dc+(0. if m else step))<1.e-10 if fixmean else dc==0
                assert norm(Dp@f+(2*A+1)*f-A*g+E)<3.e-8
                assert norm(Du@g+A*(puu*g-f))<3.e-8
                gp=(np.r_[g[1:],0.]-np.r_[0.,g[:-1]])/(2*step)
                tau=-4*(ph*f+pu*g)+q**2*(q*np.exp(-q)-2*(-np.expm1(-q)))*gp
                if not m:
                    if fixmean:
                        assert norm(tau)<1.e-11 and norm(E)<1.e-11
                    else:
                        assert norm(tau)>.1
                else:
                    out.append([np.hypot(norm(E),np.sqrt(step)*dc),norm(tau)])
        return np.array(out).reshape(2,5,2)
    coarse, fine = trial(2048),trial(4096)
    assert np.max(abs(coarse-fine))<3.e-5
    assert np.all(fine[:,-1,1]<.01*fine[:,0,1]) and np.all(fine[:,-1,0]>2.)
    print("Two grids and both conormal conditions passed for 24 scalar tangent solves.")
    for label,r in zip(("fixed C","fixed mean"),fine):
        print("%s: (norm E, norm scalar trace) at modes 1 and 256"%(label,),
              *(f"({a:.6f}, {b:.6f})" for a,b in [r[0],r[-1]]))


def verify_interface():
    """Surface conformal trace, shape force and the order of sheet limits."""
    import sympy as sp

    J, t, r, u, ux, eta, eta_r = sp.symbols("J t r u u_x eta eta_r", real=True)
    w, b, T = sp.symbols("w b T", positive=True)
    db, xi, h = sp.symbols("db xi h", real=True)
    Omega = (2 / w)**sp.Rational(1, 4)
    # Graph r=Ju, metric rescaling exp(2t eta), per transverse coordinate area.
    # db is the total material variation at t=0, zero for matched constant targets.
    area = (b+J*db)*Omega**3*sp.sqrt(1+J**2*ux**2)*sp.exp(3*t*(eta+J*u*eta_r))
    current = -T*(1+J*xi*w*h)*r
    def scale_response(density):
        return -sp.diff(density, t, J).subs({J: 0, t: 0})
    assert scale_response(current.subs(r, J*u)) == 0
    dtrace = scale_response(area)
    assert sp.simplify(dtrace+3*Omega**3*(db*eta+b*u*eta_r)) == 0
    assert dtrace.subs({db: 0, eta_r: 0}) == 0
    traction = -sp.diff(current, r)/Omega**4
    assert sp.simplify(sp.diff(traction, J)-T*xi*w**2*h/2) == 0

    # A sequence of normalized dipole sheets on (0,1), tested against r^2.
    # Every approximant is singular. The limiting density is d[r(1-r)]/dr.
    N, i = sp.symbols("N i", integer=True, positive=True)
    f = r*(1-r)
    pairing = -f*sp.diff(r**2, r)
    discrete = sp.summation(pairing.subs(r, (2*i-1)/(2*N)), (i, 1, N))/N
    continuum = sp.integrate(r**2*sp.diff(f, r), (r, 0, 1))
    assert continuum == -sp.Rational(1, 6)
    assert sp.simplify(discrete-continuum+1/(12*N**2)) == 0
    assert sp.integrate(sp.diff(f, r), (r, 0, 1)) == 0
    print("Surface trace, separate current traction and sheet limit verified.")


def verify_reflection():
    """Numerical witnesses for analytic identities. All inputs are synthetic."""
    import csv
    import numpy as np
    from scipy.integrate import solve_ivp
    from scipy.optimize import minimize_scalar

    x = np.linspace(0., 1., 257)
    w = 1 + 2*x
    maxabs = lambda a: float(np.max(np.abs(a)))
    def run(t,v):
        # Integrate Q,P and the primitive of h. No formula for b or h is used.
        def rhs(x,y):
            Q,P,S = y
            k=t*(1+2*x)
            Z=P-k*Q
            return [v*Z,k*v*Z-v*Q,Q*Z/2]
        sol=solve_ivp(rhs,(0.,1.),[0.,2.,0.],method="DOP853",
                      rtol=1.e-12,atol=1.e-14,t_eval=x)
        assert sol.success
        Q,P,S=sol.y
        Z=P-t*w*Q
        h=Q*Z/2
        pi=(Q**2+Z**2)/4
        d=(Q**2-Z**2)/4
        assert maxabs(pi-1+2*t*S)<2.e-10
        assert maxabs(d+1-2*(v+t)*S)<2.e-10
        # h/v = 2 x F(4 x^2 z), analytic through z=0.
        z=v*v+2*t*v
        exact=2*v*x*np.sinc(2*x*np.lib.scimath.sqrt(z)/np.pi)
        assert maxabs(exact-h)<2.e-10
        # B1=0, R=M+2BV, A=t R. The full residual must vanish.
        def B(y):
            return x*np.sum((x-.5)*y)/len(x)
        M=2*w*w*h
        assert maxabs(t*(M+2*B(S))+B(pi)-t*M)<2.e-10
        return h,S,d
    n=0
    for t in (-.5,0.,.375):
        for v in (-2.,-.25,0.,.25,.5,.75,1.,3.):
            u=-2*t-v
            h,a,d=run(t,v)
            g,b,r=run(t,u)
            assert maxabs(u*h-v*g)<1.e-9 and maxabs(u*a-v*b)<1.e-9
            assert maxabs(u*(d+1)-v*(r+1)-4*(v+t)*u*a)<2.e-9
            n+=1
    print(n, "signed pairs passed, including zero, oscillatory and evanescent cases.")

    # At unit normalization, b=2x-1 and K=(-d^2/dx^2)^(-1) Dirichlet.
    # Integrate the triangular half of the kernel exactly by Gaussian quadrature.
    points,weights=np.polynomial.legendre.leggauss(4)
    with open("intervals.csv","w",newline="",encoding="utf-8") as out:
        wr=csv.writer(out,lineterminator="\n")
        wr.writerow(["center","length","local","compact","total"])
        for center in (.25,.75):
            for delta in (1/4,1/16,1/64,1/256):
                low=center-delta/2
                X=center+points*delta/2
                Y=low+(X[:,None]-low)*(1+points[None,:])/2
                B=(weights*(X-low)*(1-X)*(Y@weights)).sum()/2
                assert abs(B-(delta*center*(1-center)-delta**2/6))<1.e-14
                b=2*center-1
                wr.writerow([center,delta,b,"%.12f"%B,"%.12f"%(B+b)])
    for m in (1,2,3,17,38):
        assert abs(np.sum((2*x-1)*np.sin(m*np.pi*x)**2))/len(x)<1.e-13
    print("Eight local interval tests passed, global odd contribution cancels.")

    # Approximate weak modulation by local bin averages. Synthetic T=1, xi=-3/8.
    # A=M_(2x-1), B=M_x, K=D0=0. Nonzero pressure and fixed boundary pattern.
    t=-.375
    bins=128
    x=(np.arange(2**18)+.5)/2**18
    centers=(np.arange(bins)+.5)/bins
    def mean(y):
        return y.reshape(bins,-1).mean(axis=1)
    target=(2*centers-1)*np.exp(2j*t*centers)
    with open("modulation.csv","w",newline="",encoding="utf-8") as out:
        wr=csv.writer(out,lineterminator="\n")
        wr.writerow(["v_over_pi","rms_complex_error","wrong_clock_rms","trial_slope_recovered"])
        rows=[]
        for j in (128,512,2048,8192):
            v=j*np.pi
            k=np.sqrt(v*v+2*t*v)
            h=(v/k)*np.sin(2*k*x)
            pi=1-t*v*(1-np.cos(2*k*x))/k**2
            rho=(2*x-1)*h+x*pi+.2*np.cos(v)*x*x
            def demod(clock):
                return mean(2j*np.exp(-2j*clock*v*x)*rho)
            G=demod(1)
            rms=lambda q: float(np.sqrt(np.mean(np.abs(q)**2)))
            loss=lambda a: -abs(np.mean(G**2*np.exp(-4j*a*centers)))
            grid=np.linspace(-3,3,601)
            low=grid[np.argmin([loss(q) for q in grid])]
            est=minimize_scalar(loss,method="bounded",bounds=(low-.02,low+.02),
                                options={"xatol":1.e-10}).x
            row=(rms(G-target),rms(demod(1.5)),float(est))
            rows.append(row)
            wr.writerow([j]+["%.8f"%value for value in row])
        assert abs(rows[-1][2]-t)<.001
        assert rows[-1][0]<.003 and rows[-1][1]<.003
        print("Signed trial -0.375. Last binned result %.6f with RMS errors %.6f and %.6f."%
              (rows[-1][2],rows[-1][0],rows[-1][1]))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable Python assertions.")
    verify_content()
    verify_bulk()
    verify_interface()
    verify_reflection()
