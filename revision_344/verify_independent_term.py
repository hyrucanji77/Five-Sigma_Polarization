#!/usr/bin/env python3
"""What Does a Five-Sigma Polarization Rotation Identify? v3.44
Program 68. Verification of the independent signed term. Run in a working copy
with assertions enabled. All trials and controls are synthetic. Requires numpy,
scipy and sympy. Writes response_indices.csv and signed_controls.csv.
"""


def verify_probe():
    """Exact tests of a local scaled reciprocal two-form and optical first jets."""
    import itertools as it
    import sympy as s

    # Form basis (r,x,y,z) = (0,1,2,3), listed in lexicographic order.
    slots = [list(it.combinations(range(4),j)) for j in range(5)]
    def wedge(a,b):
        if set(a).intersection(b):
            return 0
        return (-1)**sum(i>j for i in a for j in b)
    def left(i,k):
        return s.Matrix([[wedge((i,),a) if set((i,)+a)==set(b) else 0
                          for a in slots[k]] for b in slots[k+1]])
    W=s.Matrix([[wedge(a,b) for b in slots[2]] for a in slots[2]])
    U=s.Matrix([1,0,0,0,0,1])
    R=[left(i,2) for i in range(4)]
    assert [s.Matrix.vstack(*R[1:j+1]).rank() for j in (1,2,3)]==[3,5,6]
    assert left(0,3)*R[1]-left(3,3)*R[2]==U.T*W
    for k in it.combinations(range(4),2):
        probe=s.Matrix.vstack(*(R[j] for j in k))
        blind=probe.nullspace()
        assert len(blind)==1
        assert bool((U.T*W*blind[0])[0])==(k in ((0,1),(2,3)))
    # Hodge forms for the static and Lorentzian comparison metrics.
    N=s.diag(-1,-1,-1,1,1,1)
    assert W**2==s.eye(6) and (W*N)**2==-s.eye(6)
    assert W[3:,3:]==s.zeros(3)
    print("Exterior-current ranks 3, 5, 6 and all six coordinate pairs verified.")

    e,b,w=s.symbols("e b w",positive=True)
    X,Y,p=w*e**2/2,w*b**2/2,w*e*b
    T=s.Function("T")(X,Y,p)
    assert s.simplify(e*s.diff(T,e)+b*s.diff(T,b)-2*w*s.diff(T,w))==0
    # Unit-slope test from the normal-blind example. No physical slope inferred.
    blind=2*p*Y/(X+Y)
    grad=[s.diff(blind,j).subs({e:1,b:1}) for j in (e,b)]
    assert grad==[0,2*w]
    val=s.Matrix([2*w,0,0,0,0,0])
    assert R[1]*val==s.zeros(4,1) and (U.T*W*val)[0]==2*w
    print("Scale homogeneity and a normal-blind witness verified.")

    # Maxwell phasors exp(-iu eta), D=E-theta B, H=B+theta E, theta_x=g.
    x,y,g,k,l,c=s.symbols("x y g k l c",real=True)
    u=s.symbols("u",positive=True)
    iu=s.I*u
    dx=lambda f:s.diff(f,x)
    dy=lambda f:s.diff(f,y)
    def normal(v):
        a,b,p,q=v  # E_x,E_y,B_x,B_y
        return ((-g*b-dx(q)+dy(p))/iu,(dx(b)-dy(a))/iu)
    def extend(v):
        a,b,p,q=v
        E3,B3=normal(v)
        return [dx(E3)+iu*q,dy(E3)-iu*p,dx(B3)-iu*b+g*E3,dy(B3)+iu*a]
    def jet(v):
        a,b,p,q=v
        E3,B3=normal(v)
        vz=extend(v)
        a1,b1,p1,q1=vz
        E31,B31=normal(vz)
        # Check the omitted divergence equations and all six curl components.
        assert s.simplify(dx(a)+dy(b)+E31-g*p)==0
        assert s.simplify(dx(p)+dy(q)+B31)==0
        assert all(s.simplify(t)==0 for t in [
            dy(E3)-b1-iu*p,a1-dx(E3)-iu*q,dx(b)-dy(a)-iu*B3,
            dy(B3)-q1+iu*a,p1-dx(B3)+iu*b-g*E3,dx(q)-dy(p)+iu*E3+g*b])
        return s.Matrix([a,b,E3]),s.Matrix([p,q,B3]),s.Matrix([a1,b1,E31]),s.Matrix([p1,q1,B31])
    # The z-evolution closes on a 24-dimensional complex polynomial space.
    for j in range(4):
        for m in [s.Integer(1),x,y,x*x,x*y,y*y]:
            v=[s.Integer(0)]*4
            v[j]=m
            jet(v)
            assert all(s.Poly(t,x,y).total_degree()<=2 for t in extend(v))
    node={x:0,y:0}
    E,B,Ez,Bz=jet([s.Integer(0),iu*x,c*iu*l*y*y,-c*iu*k*x*x])
    assert E.subs(node)==s.zeros(3,1)
    assert B.subs(node)==s.Matrix([0,0,1])
    assert Bz.subs(node)==s.zeros(3,1)
    assert all(B.diff(r).subs(node)==s.zeros(3,1) for r in (x,y))
    grad=s.Matrix([s.re(d[2]).subs(node)/2 for d in (E.diff(x),E.diff(y),Ez)])
    assert s.simplify(grad-s.Matrix([-g/2+c*k,c*l,0]))==s.zeros(3,1)
    assert s.simplify((grad.subs(c,1)-grad.subs(c,-1))/2)==s.Matrix([k,l,0])
    print("All 24 Maxwell polynomial basis states and trial-independent signed jets verified.")


def verify_matter():
    """Exact local bordered tests. The off-ramp test constraint is synthetic."""
    import sympy as sp

    I = sp.eye(3)
    O = sp.zeros(3)
    W = O.row_join(I).col_join(I.row_join(O))
    E = I.row_join(O)
    B = O.row_join(I)
    w, r = sp.symbols("w r", positive=True)
    t = w - r
    for sign in (-1, 0, 1):
        # Held cost on (z,a) with one negative constrained direction per axis.
        # J = [I, t I]. K=diag(-I, 2 I) is positive on ker J for |t|<sqrt(2).
        J = I.row_join(t*I)
        K = sp.diag(-1,-1,-1,2,2,2)
        H = K.row_join(J.T).col_join(J.row_join(O))
        L = E.col_join(t*(E+2*B))
        G = sign*t*B
        C = L.col_join(G)
        at = {w:r}
        lift = H.inv()*C
        assert lift.subs(at) == sp.zeros(6).col_join(E)
        change = -C.T*lift
        assert change.subs(at) == sp.zeros(6)
        jet = change.diff(w).subs(at)
        expected = -E.T*G.diff(w)-G.diff(w).T*E
        assert jet == expected == -sign*W
        assert r**2*sp.trace(W*jet)/3 == -2*sign*r**2
        # Eliminate the constraint z=-t*a-sign*t*B directly, then minimize in a.
        shifted = -G
        held = -shifted.T*shifted + shifted.T*E + E.T*shifted
        mixed = t*(shifted+2*B)
        reduced = held - mixed.T*mixed/(2-t**2)
        assert (change-reduced).applyfunc(sp.cancel) == sp.zeros(6)
        # Re-centering all internal variables can move the signed term between
        # the direct and induced columns but must preserve the full work.
        shift = shifted.col_join(O.row_join(O)).col_join(O.row_join(O))
        newC = C+H*shift
        direct = shift.T*H*shift+shift.T*C+C.T*shift
        newchange = -newC.T*H.inv()*newC
        assert newC[6:,:] == sp.zeros(3,6)
        assert newchange.diff(w).subs(at) == sp.zeros(6)
        assert direct.diff(w).subs(at) == jet
        assert (change-direct-newchange).applyfunc(sp.cancel) == sp.zeros(6)
        # Zc=[G;0] is one convenient feasible lift. Check the residual form.
        Zc = G.col_join(O.row_join(O))
        Y = lift[:6,:]-Zc
        Sdirect = L.T*Zc+Zc.T*L-Zc.T*K*Zc
        assert (change+Sdirect+Y.T*K*Y).applyfunc(sp.cancel)==sp.zeros(6)
    # A singular mark. For each component K=diag(-1,t^4), J=[1,0].
    # L=(E,t^3 B), G=t B. Z=(G,B/t) diverges as t -> 0.
    # The projected response remains smooth and its first derivative is W.
    tvar = sp.symbols("t", nonzero=True, real=True)
    Z = (tvar*B).col_join(B/tvar)
    Ls = E.col_join(tvar**3*B)
    multiplier = E+tvar*B
    Ks = sp.diag(-1,-1,-1,tvar**4,tvar**4,tvar**4)
    assert Ks*Z+E.T*multiplier == Ls
    S = (Ls.T*Z + tvar*B.T*multiplier).applyfunc(sp.expand)
    assert S == tvar*W+2*tvar**2*B.T*B
    assert S.diff(tvar).subs(tvar,0) == W
    print("Singular mark with a divergent tangent and smooth reduced matrix passed.")
    print("Three constrained optical tests passed, including the re-centered total work.")


def verify_counter():
    """Variable admittance, paired quadratic loads and a fixed texture comparison."""
    import numpy as np
    import sympy as sy
    from scipy.integrate import solve_ivp

    # Differentiate both real quadratures and pressure, retaining the factor Y/Y(0).
    Q, Z, r, v, a, gamma = sy.symbols("Q Z r v a gamma", real=True)
    H = r*Q*Z/2
    D = r*(Q**2-Z**2)/4
    P = r*(Q**2+Z**2)/4
    def deriv(f):
        return f.diff(Q)*v*Z - f.diff(Z)*((v+a)*Q+gamma*Z) + f.diff(r)*gamma*r
    assert sy.expand(deriv(H)+(2*v+a)*D+a*P) == 0
    assert sy.expand(deriv(D)-(2*v+a)*H-gamma*P) == 0
    assert sy.expand(deriv(P)+a*H-gamma*D) == 0
    assert sy.expand(P**2-H**2-D**2) == 0

    # A manufactured harmonic texture. Test the partial scale derivative before restriction.
    x, w, psi, e, b = sy.symbols("x w psi e b", positive=True)
    ramp = 1 + 2*x
    profile = ramp**sy.Rational(3,2)
    assert sy.simplify(sy.sqrt(2/ramp)*profile.diff(x)-3*sy.sqrt(2)) == 0
    p, S = w*e*b, w*(e**2+b**2)/2
    for sign in [-1, 1]:
        extra = sign*p*(1-S/psi**sy.Rational(2,3))
        for parity in [-1, 1]:
            ray = {w:ramp,e:parity,b:1,psi:profile}
            assert sy.simplify(extra.subs(ray)) == 0
            assert sy.simplify(extra.diff(w).subs(ray)+sign*parity) == 0
            assert sy.simplify((extra.diff(w)+extra.diff(psi)*3*sy.sqrt(w)/2).subs(ray)) == 0
            assert sy.simplify(extra.diff(e).subs(ray)+sign*ramp) == 0
    print("Normalized quadratic transport and two harmonic-texture continuations passed.")

    # Integrate physical curls in Q,F with F=YZ+alpha Q, independent of the
    # three normalized quadratic equations. The constants are fixed trial inputs.
    theta = 3/8
    nodes = np.arange(257)/256
    opts = dict(method="DOP853", rtol=2e-12, atol=2e-14, t_eval=nodes)
    maxerr, count = 0., 0
    for xi in (-1/2, 0., 5/8):
        def coeff(t):
            Y = np.exp(t/3-t**2/5)
            p = 1+2*t+t*(1-t)/2
            gam = 1/3-2*t/5
            a1 = 5/2-t+gam*p
            return Y, Y*(theta+xi*p), gam, a1
        pairs = []
        for v in (*np.arange(-6,6)*np.pi/2, 0.25, -0.5):
            def curls(t,y):
                Q,F = y
                Y,alpha,_,_ = coeff(t)
                dQ = v*(F-alpha*Q)/Y
                return [dQ,alpha*dQ-v*Y*Q]
            def transport(t,y):
                H,D,P = y[:3]
                _,_,g,a1 = coeff(t)
                a = theta*g+xi*a1
                return [-(2*v+a)*D-a*P,(2*v+a)*H+g*P,-a*H+g*D,
                        g*H,g*D,a1*H]
            c = solve_ivp(curls, (0.,1.), [0.,2.], **opts)
            u = solve_ivp(transport, (0.,1.), [0.,-1.,1.,0.,0.,0.], **opts)
            assert c.success and u.success
            Q,F = c.y
            Y,alpha,_,_ = coeff(nodes)
            Z = (F-alpha*Q)/Y
            H,D,P = Y*Q*Z/2, Y*(Q**2-Z**2)/4, Y*(Q**2+Z**2)/4
            G_H,G_D,A_H = u.y[3:]
            def B(q):
                return q-q.mean()
            # C=-B V M_gamma. R=M+B V M_a1. A=-theta C+xi R.
            MH = 2*(1+2*nodes)**2*H
            lhs = theta*B(G_H)+xi*(MH+B(A_H))+B(P)-B(G_D)
            maxerr = max(maxerr, float(np.max(abs(u.y[:3]-[H,D,P]))),
                         float(np.max(abs(lhs-xi*MH))))
            if len(pairs) < 12:
                pairs.append(np.r_[H[20:256:42], D[20:256:42]])
            count += 1
        # A finite-dimensional diagnostic only. The density proof is analytic.
        sv = np.linalg.svd(np.array(pairs), compute_uv=False)
        assert sv[-1]>1.e-3
    assert maxerr < 1.e-9 and count==42
    print("42 variable-admittance drives and three 12-by-12 paired sample tests passed.")


def verify_gradient():
    """Harmonic test texture in strip units with an extra, unassigned coupling."""
    import sympy as sy
    w, psi, g, m, e, b, T = sy.symbols("w psi g m e b T", positive=True)
    Om2 = sy.sqrt(2/w)
    L = Om2*g**2/2
    U = sy.sqrt(2)*g**2/(9*Om2*psi)
    gradient = m/Om2
    dark = {psi:w**sy.Rational(3,2), m:3*sy.sqrt(2)}
    assert sy.simplify(L.diff(g).subs(g,gradient)-m)==0
    def ray(expr):
        return sy.simplify(expr.subs(g,gradient).subs(dark))
    assert ray(U)==1
    for sign in [-1, 1]:
        F = sign*w*e*b*(1-U)
        assert ray(F)==ray(F.diff(e))==ray(F.diff(b))==0
        direct = ray(-2*T*w**2*F.diff(w))
        dg = T*F.diff(g)/L.diff(g,2)
        induced = ray(2*w**2*L.diff(w,g)*dg)
        predicted = ray(-2*T*w**2*F.subs(g,gradient).diff(w))
        assert sy.simplify(direct-sign*T*w**2*e*b)==0
        assert sy.simplify(induced-2*direct)==0
        assert sy.simplify(predicted-direct-induced)==0
        assert sy.simplify(ray(F.diff(psi))*3*sy.sqrt(w)/2
                           +ray(F.subs(g,gradient).diff(w)))==0
    print("Harmonic derivative work, vanishing reciprocal variation and two local trace parts passed.")


def verify_observability():
    """Stationary transfer of a scale variation and scalar endpoint identity."""
    import sympy as sp
    # Hamiltonian mixed scale row for two canonical pairs at a mark.
    O, I = sp.zeros(2), sp.eye(2)
    S = O.row_join(I).col_join((-I).row_join(O))
    p = sp.Matrix(sp.symbols("p:4"))
    r = sp.Matrix(sp.symbols("r:4"))
    F = sp.Matrix(sp.symbols("F:4"))
    u = sp.Matrix(sp.symbols("u:4"))
    K = sp.Matrix(4,4,sp.symbols("k:16"))
    K = K+K.T
    T, h = sp.symbols("T h")
    du = S*(K*u+T*h*F)
    dp = 2*r+K*S*p
    assert sp.expand(dp.dot(u)+p.dot(du)-2*r.dot(u)+T*h*F.dot(S*p))==0

    # Exact differential identities for A=Omega^2 and L=A*g^2/2+A^2*V(y).
    x = sp.Symbol("x", positive=True)
    w = 1+2*x
    A = sp.sqrt(2/w)
    f = sp.Function("f")(x)
    m = sp.Function("m")(x)
    g = m/A
    Fg = sp.Symbol("F_g")
    n = A*f.diff(x)-T*Fg*h
    assert sp.simplify((m**2*f).diff(x)-T*m**2*Fg*h/A-m*(g*n+2*m.diff(x)*f))==0
    # q=A^2 V'' from the differential equation m'=A^2 V'.
    q = (m.diff(x,2)+2*m.diff(x)/w)/g
    B = sp.Matrix([[0,1/A],[q,0]])
    p = sp.Matrix([[-m.diff(x),g]])
    r0 = sp.Matrix([[m.diff(x)/w,g/(2*w)]])
    r1 = r0.diff(x)+r0*B
    assert (p.diff(x)+p*B-2*r0).applyfunc(sp.simplify)==sp.zeros(1,2)
    d = m.diff(x)/m
    determinant = r0.col_join(r1).det()
    assert sp.simplify(determinant-3*m*g*(d**2-d.diff(x))/(4*w**2))==0
    print("Hamiltonian scale transport, scalar end conditions and first two observed rows passed.")


def verify_sharp():
    """Manufactured power-law exception. All derivatives use t=x+1/2=w/2."""
    import sympy as sp
    R = sp.Rational
    t, phi, U, w, e = sp.symbols("t phi U w e", positive=True)
    Omega = t**(-R(1,4))
    A = (5*phi/4)**R(4,5)
    C = (13*U/12)**R(12,13)
    P = -A/4-C/12-(A-C)**2/(16*A)
    Y = sp.Matrix([4*t**R(5,4)/5,12*t**R(13,12)/13])
    y = (phi,U)
    mark = dict(zip(y,Y))
    def grad(expr):
        return sp.Matrix([expr.diff(v) for v in y]).subs(mark).applyfunc(sp.simplify)
    def zero(expr):
        if isinstance(expr,sp.MatrixBase):
            assert expr.applyfunc(sp.simplify) == sp.zeros(*expr.shape)
        else:
            assert sp.simplify(expr) == 0

    zero(A.subs(mark)-t)
    zero(C.subs(mark)-t)
    zero(P.subs(mark)+t/3)
    velocity = Y.diff(t)
    q = velocity[1]/Omega
    mu = q
    lam = 2*q
    M = q**3/3
    K = Omega**2*sp.diag(1,lam)
    s = sp.diag(*[sp.sqrt(K[i,i]) for i in range(2)])
    m = Omega**2*sp.diag(1,mu)*velocity
    zero(m-sp.Matrix([t**(-R(1,4)),t**(-R(1,12))]))
    zero(m.diff(t)-Omega**4*grad(P))
    kinetic = (velocity[0]/Omega)**2
    zero(kinetic-t)
    zero(mu*q**2-t)
    zero(-kinetic-4*(P.subs(mark)+M)+mu*q**2)
    axial = kinetic/2+mu*q**2-M-P.subs(mark)
    zero(Omega**4*axial-R(3,2))

    b = s*velocity
    kappa = (3*mu/lam-1)/2
    B = sp.diag(1,kappa)*b/2
    zero(b-sp.Matrix([1,sp.sqrt(2)]))
    zero(B-sp.Matrix([R(1,2),sp.sqrt(2)/8]))
    h0 = 1/(4*t)
    zero(s.inv()*m.diff(t)-s.inv()*s.diff(t)*B+h0*B)
    P2 = sp.hessian(P,y).subs(mark)
    V = s.inv()*(Omega**4*P2*s.inv()+s.diff(t,2))
    zero(V-16*h0**2*B*B.T)

    # Probe registration. The dual ratio is scale independent and stationary
    # at the positive dual point even under separate diagonal metric changes.
    p, strength = w*e, w*(e**2+1)/2
    ratio = sp.cancel(p/strength)
    zero(ratio.subs(e,1)-1)
    zero(ratio.diff(e).subs(e,1))
    zero(ratio.diff(w))
    g = sp.symbols("gr gx gy gz", positive=True)
    tilted = 2*e*sp.sqrt(sp.prod(g))/(g[0]*g[1]*e**2+g[2]*g[3])
    zero(tilted.subs(dict.fromkeys(g,1))-ratio)
    for gi in g:
        zero(tilted.diff(gi).subs(dict.fromkeys(g,1)).subs(e,1))

    # Let -L''=T_star*h_v with zero endpoints. Keep its interior 2-jet
    # arbitrary to cover every product drive at once.
    L = sp.Function("L")(t)
    for sign in (-1,1):
        F = sign*(-2*A+8*C)*ratio/3
        F0 = F.subs(e,1)
        zero(F0.subs(mark)-sign*2*t)
        n = (s.inv()*grad(F0)).applyfunc(sp.simplify)
        zero(n-sign*sp.Matrix([-R(2,3),4*sp.sqrt(2)/3]))
        zero(B.dot(n))
        zero(b.dot(n)-2*sign)
        zero(V*n)
        dY = s.inv()*n*L
        dm = K*dY.diff(t)
        zero(dm.diff(t)-Omega**4*P2*dY-grad(F0)*L.diff(t,2))
        # Physical trace from the unreduced scalar expression, with q>0.
        dkin = 2*velocity[0]*dY[0].diff(t)/Omega**2
        dq = dY[1].diff(t)/Omega
        dtau = -dkin-4*grad(P).dot(dY)-q**2*dq
        zero(dtau)
        # Weighted axial scalar stress and optical pressure balance.
        daxial = Omega**4*(dkin/2+2*q**2*dq-grad(P).dot(dY))
        zero(daxial-2*sign*L.diff(t))
        # pi'=-2*sign*h_v, so the derivative of -T_star*pi is -2*sign*L''.
        zero(daxial.diff(t)-2*sign*L.diff(t,2))
    print("Power-law controls of both signs passed the source, Jacobi, trace and axial tests.")


def verify_independent():
    """Collect the six probe values, carrier check, scalar identities and examples."""
    import sympy as sp
    import csv
    import numpy as np
    from pathlib import Path
    I, O = sp.eye(3), sp.zeros(3)
    W=O.row_join(I).col_join(I.row_join(O))
    xs=sp.symbols("x:36")
    Q=sp.Matrix(6,6,xs)
    Q=Q+Q.T
    vectors=[I.col_join(s*I) for s in (1,-1)]
    delta=sum((s*(v.T*Q*v).trace() for s,v in zip((1,-1),vectors)),sp.Integer(0))
    assert sp.expand(delta-2*(W*Q).trace())==0
    # Graph of one three-plane. Pullback magnetic block is [skew(n),I].
    a,b,c=sp.symbols('a b c')
    L=sp.Matrix([[0,-c,b],[c,0,-a],[-b,a,0]])
    A=L.row_join(I)
    assert A*W*A.T==O
    # Differentiate a family of calibrated nonorthogonal congruences.
    w=sp.symbols("w",positive=True)
    R=sp.diag(w,1,1/w)
    Z=(R.row_join(O)).col_join(O.row_join(R.inv()))
    assert Z.T*W*Z==W
    metric=Z.T*sp.diag(w,1,1,-1/w,-1,-1)*Z
    assert (W*metric.diff(w)).trace()==0
    print("Six signed work tests, moving carrier and wedge projection passed.")

    # All derivatives below are spatial. Input X'+Y'=0, r'=R1, eta=w'/(4w).
    r,X,Y,Xp,R1,h=sp.symbols("r X Y Xp R1 eta", positive=True)
    k=(3*r-1)/2
    Yp=-Xp
    qlog=r/(1+r)*(Yp/Y+4*h)
    lamlog=(1/r-1)*qlog-R1/r
    h2=-h+lamlog/2
    b2log=(Yp/Y-R1/r)/2
    A1=3*Xp/(2*X)-h
    A2=(k+2*r)/k*b2log+(7*R1/2+(2*r-k)*h2)/k
    assert sp.factor(A2-(3*(R1*Y+r*Yp)/(2*k*Y)-h))==0
    D=X+k*Y
    Dp=Xp+k*Yp+3*R1*Y/2
    assert sp.factor(X*(A1+h)+k*Y*(A2+h)-Dp)==0
    m1=Xp/2-h*X
    m2=Y*(r*(b2log+h2)+R1)/r
    assert sp.factor(m2-(Yp-2*k*h*Y)/(1+r))==0
    assert sp.factor(-3*m1/2-(1+k/2)*m2-3*h*D/2)==0
    # The fixed direction and equality of the two component ratios.
    coeff=sp.Matrix([Xp/X-3*R1/k-Yp/Y+R1/r,
                     Xp/X-(R1*Y+r*Yp)/(k*Y)]).jacobian([Xp,R1])
    assert sp.factor(coeff.det()-(2*X*r+k*(1+r)*Y)/(2*X*Y*r*k*k))==0
    print("Two scalar observation rows, symplectic pairing and slope obstruction passed.")

    # Natural logarithmic derivative of mu: a power has constant exponent.
    with Path('response_indices.csv').open('w',newline='',encoding='utf-8') as fp:
        out=csv.writer(fp,lineterminator='\n')
        out.writerow(['beta','floor','gradient_ratio','log_slope','r','kappa'])
        for beta,delta in [(0.,0.),(1.,0.),(1.,.125)]:
            rows=[]
            for y in (.125,.25,.5,1.,2.):
                val=np.exp(-y-beta*y**3)
                mu=delta+(1-delta)*(-np.expm1(-y-beta*y**3))
                n=(1-delta)*y*(1+3*beta*y*y)*val/mu
                rho=1/(1+n)
                assert 0<n<2
                rows.append(n)
                out.writerow([beta,delta,y]+['%.10f'%v for v in [n,rho,(3*rho-1)/2]])
            assert max(rows)-min(rows)>.05

    # Solve the Dirichlet problem in normalized coordinates, V=16 eta^2 BB^T.
    from scipy.sparse import diags, bmat
    from scipy.sparse.linalg import splu
    with Path('signed_controls.csv').open('w',newline='',encoding='utf-8') as fp:
        out=csv.writer(fp,lineterminator='\n')
        out.writerow(['intervals','test_sign','signed_frequency','jacobi_norm',
                      'normalized_trace_row_rms','axial_derivative_rms'])
        worst=0.
        for N in (128,256,512,1024):
            x=np.arange(1,N)/N
            t=x+.5
            eta=1/(4*t)
            B=np.array([.5,np.sqrt(2)/8])
            stiff=diags([-np.ones(N-2),2*np.ones(N-1),-np.ones(N-2)],[-1,0,1])*N**2
            M=bmat([[diags(16*eta**2*B[i]*B[j])+(stiff if i==j else 0)
                     for j in range(2)] for i in range(2)],format='csc')
            solve=splu(M).solve
            for s in (-1,1):
                n=s*np.array([-2/3,4*np.sqrt(2)/3])
                for v in (-2.,-.5,.5,2.):
                    z=v*v+2*s*v
                    H=(2*v*x*np.sinc(2*x*np.lib.scimath.sqrt(z)/np.pi)).real
                    u=solve(np.outer(n,H).ravel()).reshape(2,-1)
                    du=np.diff(np.pad(u,((0,0),(1,1))),axis=1)*N
                    avg=(du[:,1:]+du[:,:-1])/2
                    R=B@(avg-eta*u)
                    # The conserved flux for this trajectory is b.u', b=(1,sqrt(2)).
                    div=np.array([1.,np.sqrt(2)])@np.diff(du,axis=1)*N+2*s*H
                    norm=lambda q: float(np.linalg.norm(q)/np.sqrt(N))
                    assert norm(u)>.01
                    worst=max(worst,norm(R),norm(div))
                    # Round diagnostic zeros for portability. Also test unrounded values.
                    out.writerow([N,s,v,"%.8f"%norm(u),round(norm(R),8),round(norm(div),8)])
        assert worst<2.e-9
    print("15 scalar index tests and 32 signed controls passed. Trace and axial RMS errors < 2e-9.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable Python assertions.")
    verify_probe()
    verify_matter()
    verify_counter()
    verify_gradient()
    verify_observability()
    verify_sharp()
    verify_independent()
