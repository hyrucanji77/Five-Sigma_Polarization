#!/usr/bin/env python3
"""Program 66. Spatial rank of the remaining illuminated stresses.
What Does a Five-Sigma Polarization Rotation Identify? Version 3.42.
The checks are analytic or synthetic. No observational inputs or fitted parameters.
Keep assertions enabled. This program writes end_forces.csv and mode_projection.csv.
"""


def verify_geometry():
    """Symbolic checks in the conformal bulk, with the original metric sign."""
    import sympy as sp
    S=sp.S
    x,j=sp.symbols("x j",real=True)
    W=sp.Function("w")(x)
    e=sp.Function("e")(x)
    h=sp.Function("h")(x)
    pressure=sp.Function("Pi")(x)
    xi,C=sp.symbols("xi C")
    # Coordinates r,x,y,z. The diagonal mixed stress has orthonormal entries.
    # Generate the Christoffel terms from the conformal connection.
    scale=-sp.diff(W,x)/(4*W)
    def gamma(a,b,c):
        return scale*(int(a==b and c==1)+int(a==c and b==1)-int(b==c and a==1))
    def divergence(z,b):
        return (int(b==1)*sp.diff(z[b],x)+sum(gamma(a,a,b)*(z[b]-z[a]) for a in range(4)))
    volume=2/W
    kinetic=W*(e**2-1)/4
    mixed=-W*e*(e-C)/2
    optical=W*pressure/2
    # Entries in T_star units. The source field and interaction are at finite drive.
    z=[kinetic+mixed+optical,kinetic+mixed-optical,-kinetic+mixed,-kinetic+mixed]
    assert sp.expand(sum(z)+2*W*e*(e-C))==0
    assert all(sp.simplify(divergence(z,b))==0 for b in (0,2,3))
    dz=volume*divergence(z,1)
    assert sp.simplify(dz-(C-e)*sp.diff(W*e,x)/W+pressure.diff(x))==0
    assert sp.simplify(dz.subs({pressure.diff(x):-xi*sp.diff(W*e,x)*h,C:e-xi*W*h}))==0

    # Source normalizations and left-node reaction, C=1.
    Q,Z,v=sp.symbols("Q Z v")
    w,wp,E,Ep=sp.symbols("w wp E Ep")
    p=sp.Matrix([w,E,Q,Z])
    arg=xi*(wp*E+w*Ep)
    dp=sp.Matrix([wp,Ep,v*Z,-(v+arg)*Q])
    assert sp.expand(sp.Matrix([j*(Q**2+Z**2)/4]).jacobian(p).dot(dp)+arg*j*Q*Z/2)==0
    trace=sp.diff(sum(z).subs(C,1).subs(e,1+j*xi*W*Q*Z/2),j).subs(j,0)
    assert sp.simplify(trace+2*xi*W**2*(Q*Z/2))==0

    # The two distinct dark field strengths force both homogeneous phase coefficients.
    a,b,F=sp.symbols("a b F",nonzero=True)
    A=sp.Matrix([[1,F**2*a/2],[1,F**2*b/2]])
    assert sp.factor(A.det()-F**2*(b-a)/2)==0
    assert sp.simplify(A.inv()*A)==sp.eye(2)
    # Local energy jet. l is the logarithmic conformal displacement from the
    # homogeneous scalar background, f,u scalar increments and g,q gradients.
    # H stands for the zeroth-order scalar density, after the two first
    # derivatives have vanished. mu0 may vanish in the deep regime.
    l,f,u,g,q,B=sp.symbols("l f u g q B")
    H,hff,hfu,huu,sigma,eps,mu0,mu1,k0,k2=sp.symbols(
        "H hff hfu huu sigma eps mu0 mu1 k0 k2")
    scal=H+(hff*f**2+2*hfu*f*u+huu*u**2)/2
    grad=(sigma*eps*g**2+mu0*q**2)/2
    # A cubic term checks the AQUAL antiderivative for mu=mu0+mu1*q.
    # q denotes the nonnegative gradient length before rescaling.
    bulk=(sp.exp(4*l)*scal+sp.exp(2*l)*grad+sp.exp(l)*mu1*q**3/3
          +(k0+k2*f**2/2)*B**2/2)
    tau=-sp.exp(-4*l)*sp.diff(bulk,l)
    expected=-4*scal-2*sp.exp(-2*l)*grad-sp.exp(-3*l)*mu1*q**3/3
    assert sp.simplify(tau-expected)==0
    base={l:0,f:0,u:0,g:0,q:0}
    for y in (l,f,u,g,q,B):
        assert sp.diff(tau,y).subs(base)==0
        assert sp.diff(bulk,l,y).subs(base).subs(H,0)==0
    assert sp.diff(bulk,l).subs(base)==4*H
    assert sp.diff(bulk,l,2).subs(base)==16*H
    assert sp.diff(((x**2-1)**2)/4,x).subs(x,1)==0
    assert sp.diff(((x**2-1)**2)/4,x,2).subs(x,1)==2

    # Arbitrarily many independent equilibrated traces with zero end
    # traction. This tests conservation only, not a material realization.
    ramp=1+2*x
    V=2/ramp
    L=-1/(2*ramp)
    polys=[]
    for k in range(6):
        primitive=x**(k+1)*(1-x)
        axial=primitive/V
        trial=sp.cancel(primitive.diff(x)/(V*L))
        transverse=(trial-axial)/3
        zz=[transverse,axial,transverse,transverse]
        assert all(sp.cancel(divergence(zz,i).subs(W,ramp).doit())==0 for i in range(4))
        assert sp.expand(sum(zz)-trial)==0
        assert axial.subs(x,0)==axial.subs(x,1)==0
        assert sp.integrate(sp.cancel(V*L*trial),(x,0,1))==0
        polys.append(sp.Poly(trial,x))
    assert sp.Matrix([[f.nth(i) for i in range(9)] for f in polys]).rank()==6
    print("Finite-drive stress balance, homogeneous trace rank zero and singular conformal Hessian passed.")
    print("Six independent conserved traces with vanishing end traction passed.")


def verify_order():
    """Exact profile ranks, clamp multipliers, stress balance and stress difference."""
    from pathlib import Path
    import csv
    import numpy as np
    import sympy as p
    from scipy.integrate import solve_ivp

    h, Mult = p.symbols("h Mult")
    # Hessian in the scale and its multiplier. The scale is fixed even
    # when the unbordered dark row vanishes. The positive multiplier
    # term is added in the reference volume.
    K = p.Matrix([[0,1],[1,0]])
    assert K.inv()*p.Matrix([Mult,0])==p.Matrix([0,Mult])

    # Exact nodal jets, after removing the common positive spatial weights.
    vset = [-4,-3,-2,-1,1,2,3,4]
    for xi in [p.S.Zero,p.Rational(1,2),-p.Rational(1,2),p.Rational(1,3)]:
        for N in range(1,9):
            vs=vset[:N]
            zz=[v*(v+2*xi) for v in vs]
            H=p.Matrix(N,N,lambda i,j:xi*vs[j]*(-4*zz[j])**i)
            T=p.ones(1,N).col_join(H)
            d=len(set(zz))
            assert H.rank()==(d if xi else 0)
            assert T.rank()==(d+int(d<N) if xi else 1)

    t,s,k,L = p.symbols('t s k L',real=True)
    z=L**2*t**2+2*s*k*L*t
    f2=p.expand(1-z/3+2*z**2/45)
    X=p.simplify(-3*p.diff(f2,t).subs(t,0)/(2*s))
    assert X==k*L
    assert p.expand(8*X**2/15-3*p.diff(f2,t,2).subs(t,0)/2).subs(s**2,1)==L**2

    def evaluate(xi,clock,sign,freq):
        v=sign*clock*freq
        def rhs(x,y):
            w=1+2*x
            Q,P,_=y
            Z=P-xi*w*Q
            Qp=v*Z
            # Omega^4 (log Omega)' times the required normalized trace.
            return Qp,xi*w*Qp-v*Q,-xi*Q*Z
        sol=solve_ivp(rhs,(0.,1.),(0.,2.,0.),rtol=3.e-14,atol=2.e-16,method='DOP853',max_step=.04)
        assert sol.success
        Q,P,delta=sol.y[:,-1]
        pressure=(Q*Q+(P-3*xi*Q)**2)/4
        f=np.sinc(np.sqrt(complex(v*v+2*xi*v))/np.pi).real
        np.testing.assert_allclose([pressure-1,delta],-2*xi*v*f**2,rtol=1.e-11,atol=1.e-13)
        return delta

    def fit(om,delta,s):
        p=np.polynomial.polynomial.polyfit(om/om[-1],delta/om,7)
        X=-1.5*p[1]/(s*om[-1]*p[0])
        clock=np.sqrt(8*X**2/15-3*p[2]/(p[0]*om[-1]**2))
        return X/clock,clock

    rows=[]
    for xi in [-.72,-.21,0.,.21,.72]:
        for clock in [.8,1.37]:
            for sign in [-1,1]:
                om=np.linspace(.002,.06,19)
                delta=np.array([evaluate(xi,clock,sign,o) for o in om])
                gain=-2.3 if sign==1 else 1.7
                if xi:
                    estimate=fit(om,delta*gain,sign)
                    np.testing.assert_allclose(estimate,[xi,clock],rtol=0.,atol=1.e-7)
                    rows.append([xi,clock,sign,*[format(x,'.7f') for x in estimate]])
                else:
                    assert np.max(abs(delta))==0
                    rows.append([xi,clock,sign,'0','undetermined'])
    with Path(__file__).with_name("end_forces.csv").open('w',newline='') as fp:
        writer=csv.writer(fp,lineterminator='\n')
        writer.writerow(["input_xi","input_clock","sign","recovered_xi","recovered_clock"])
        writer.writerows(rows)
    print("32 exact trace and tensor rank pairs, bordered reaction and end-force expansion passed.")
    print("380 independent wave and end-force checks, 16 recoveries and 4 zero controls passed.")


def verify_span():
    """Coupled curls and complex amplitude, then finite-band spatial rank tests."""
    import numpy as np
    from scipy.integrate import solve_ivp
    from pathlib import Path
    import csv
    # Spatial coordinates are optical lengths. The third model uses
    # log Y=0.13 sin(4x), so gamma=0.52 cos(4x).
    x=np.linspace(0.,1.,129)
    for branch in range(3):
        vs=np.arange(1,9)*np.pi/2
        def rhs(t,state):
            a=(1.2 if branch==0 else 1.2+2*np.cos(5*t))
            g=(.52*np.cos(4*t) if branch==2 else 0.)
            Q,Z,fr,fi=state.reshape(4,-1)
            f=fr+1j*fi
            df=1j*(vs+a/2)*f-(g+1j*a)*f.conj()/2
            return np.r_[vs*Z,-(vs+a)*Q-g*Z,df.real,df.imag]
        y0=np.repeat([0.,2.,1.,0.],8)
        sol=solve_ivp(rhs,(0.,1.),y0,method='DOP853',rtol=1.e-13,atol=1.e-14,t_eval=x)
        assert sol.success
        Q,Z,fr,fi=sol.y.reshape(4,8,-1)
        Y=np.exp(.13*np.sin(4*x)) if branch==2 else 1.
        np.testing.assert_allclose(fr+1j*fi,np.sqrt(Y)*(Z+1j*Q)/2,atol=4.e-12)
        M=Q*Z/2
        np.testing.assert_allclose((2*fr*fi)/Y,M,atol=4.e-12)
        assert np.linalg.svd(M,compute_uv=False)[-1]>.03
    # Consequence of the high spatial frequency projection. Its
    # unchanged local part survives, the Dirichlet inverse decays.
    with Path(__file__).with_name("mode_projection.csv").open('w',newline='') as fp:
        writer=csv.writer(fp,lineterminator='\n')
        writer.writerow(["mode","local_multiplier","compact_part","projected_value"])
        for n in (1,2,4,8,16,32,64,128):
            true=1.
            v=1/(np.pi*n)**2
            writer.writerow([n,true,format(v,'.12g'),format(true+v,'.12g')])
    print("24 continuous-profile curl and complex-amplitude checks passed in three finite rank matrices.")


def verify_embedding():
    """Supported r-normal graph, isolated current, pressure signs and gain-free reconstructions."""
    import numpy as np
    import sympy as sp
    from scipy.integrate import solve_ivp
    from scipy.linalg import solve

    # Patch coordinates (r,x,y,z).  F_star=chi=T_star=1.  At fixed material
    # current alpha_A j=-1, the free flux row is C=e-xi*w*J*h=1.
    om, b0 = sp.symbols("om b0", positive=True)
    f, Fp, t, e, v, xi, J, Q, Z = sp.symbols("f Fp t e v xi J Q Z", real=True)
    D = sp.Matrix([[t*Fp, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
    gamma = om**2*D.T*D
    assert gamma.diff(t).subs(t, 0)==sp.zeros(3)
    area = sp.sqrt(sp.factor(gamma.det()))
    # Pull back A=r e dx + y dz, then wedge with j0=j dy^dz.
    A = sp.Matrix([0,t*f*e,0,sp.Symbol('y')])
    current = -(D.T*A)[0]
    assert current == -t*f*e
    assert sp.simplify(sp.diff(b0*area+current,t,2).subs(t,0)-b0*om**3*Fp**2)==0
    n = sp.Matrix([1,-t*Fp,0,0])/(om*sp.sqrt(1+t*t*Fp**2))
    F = sp.Matrix([[0,e,0,0],[-e,0,0,0],[0,0,0,1],[0,0,-1,0]])
    en = (n.T*F*D).T
    b = area*gamma.inv()[1,1]*gamma.inv()[2,2]*sp.Matrix([1,0,0])
    assert (en-e*b).applyfunc(sp.simplify)==sp.zeros(3,1)
    traction = sp.simplify((en.T*gamma.inv()*b)[0])
    assert sp.simplify(traction-e/om**4)==0

    # Divide the coordinate density by T_star.  The four g entries multiply
    # the respective diagonal components of the inverse reference metric.
    # Differentiate at fixed covariant fields, then insert the source row.
    gr,gx,gy,gz = g = sp.symbols("gr gx gy gz", positive=True)
    det = sp.sqrt(gr*gx*gy*gz)
    w = 2/om**4
    h, pi = Q*Z/2, (Q**2+Z**2)/4
    kinetic = (gr*gx*e**2+gy*gz)/(2*det)
    mixed = -xi*w*e*J*h*det
    maxwell = J*(gy+gz)*(gr*Q**2-gx*Z**2)/(8*det)
    flat = dict.fromkeys(g,1)
    density = kinetic+mixed+maxwell
    E = sp.solve(sp.diff(density,e).subs(flat)-1,e)[0]
    assert sp.simplify(E-1-J*xi*w*h)==0
    def tangent(d):
        return sp.simplify(sp.diff(d.subs(e,E),J).subs(J,0))
    def stress(d):
        return sp.Matrix([tangent(2/om**4*sp.diff(d,u).subs(flat)) for u in g])
    S = xi*w**2*h/2
    assert sp.simplify(tangent(traction)-S)==0
    assert (stress(kinetic)-S*sp.Matrix([1,1,-1,-1])).applyfunc(sp.simplify)==sp.zeros(4,1)
    assert (stress(mixed)+S*sp.ones(4,1)).applyfunc(sp.simplify)==sp.zeros(4,1)
    assert (stress(maxwell)-w*pi/2*sp.Matrix([1,-1,0,0])).applyfunc(sp.simplify)==sp.zeros(4,1)
    # For the electric node, get the fourth jet from the independent
    # matrix exponential of the constant-coefficient weak curl generator.
    x,u = sp.symbols("x u", positive=True)
    L = sp.Matrix([[0,v],[-(v+2*xi),0]])
    y = sum([(x*L)**k/sp.factorial(k) for k in range(5)],sp.zeros(2))*sp.Matrix([0,2])
    p = sp.expand(y.dot(y)/4)
    diff = sp.series((p.subs(v,u)-p.subs(v,-u))/(p.subs(v,u)+p.subs(v,-u)),x,0,5).removeO()
    assert sp.simplify(diff+2*xi*u*x*x-sp.Rational(2,3)*xi*u**3*x**4)==0
    print("Normal graph, current work, three stress tensors and pressure-ratio derivatives passed.")

    def experiment(xi,s,u):
        # Input columns (Q,Z)=2(1,0), 2(0,1), 2(1,1).  Propagate Q and P.
        v = s*u
        def rhs(x,y):
            q,p = y.reshape(2,3)
            theta = xi*(1+2*x)
            dq = v*(p-theta*q)
            return np.r_[dq,theta*dq-v*q]
        sol = solve_ivp(rhs,(0.,1.),2*np.array([1.,0.,1.,xi,1.,1.+xi]),
                        method="DOP853",rtol=1.e-13,atol=1.e-14,max_step=.02,dense_output=True)
        assert sol.success
        def readings(x):
            q,p = sol.sol(x).reshape(2,3,-1)
            z = p-xi*(1+2*x)*q
            return (q*q+z*z)/4
        return readings

    def matrix(raw):
        a,b,c = raw
        P = np.array([[a,(c-a-b)/2],[(c-a-b)/2,b]])
        assert np.linalg.det(P)>0
        return P*np.sign(a)/np.sqrt(np.linalg.det(P))

    # No clock, slope, or optical gain is given to these inversions.
    def ratio(M):
        return (np.trace(M)-2)/(2*(1-M[1,1]))
    def invert(M,s,x):
        if np.linalg.norm(M-np.eye(2))<1.e-10:
            return 0.
        a = ratio(M)
        d = 1+2*a
        if abs(d)<1.e-9:
            return -M[0,1]/(2*x)
        r = d*(1-M[1,1])/(2*a)
        z = (np.arcsin(np.sqrt(r))**2 if d>0 else -np.arcsinh(np.sqrt(-r))**2)/x**2
        return a*s*np.sqrt(z/d)
    def unwrapped(Ms,s,xs):
        # For this finite test only, search at most 20 exact aliases.
        M = max(Ms,key=lambda m:np.linalg.norm(m-np.eye(2)))
        a = ratio(M)
        d = 1+2*a
        assert d>0
        phase = np.array([1-d*(1-m[1,1])/a-1j*s*np.sqrt(d)*m[0,1]/a for m in Ms])
        waves = (np.angle(phase[0])+2*np.pi*np.arange(21))/(2*xs[0])
        errors = abs(np.exp(2j*waves*xs[1])-phase[1])
        valid = (errors<1.e-7)&(waves>0)
        assert valid.sum()==1
        return a*s*waves[valid][0]/np.sqrt(d)

    x0 = .43
    count = 0
    for xi in (-.72,-.39,0.,.39,.72):
        for s in (-1,1):
            for u in (.78,1.44,2.1):
                read = experiment(xi,s,u)
                obs = matrix((1.+x0)*s*read(x0)[:,0])
                assert abs(invert(obs,s,x0)-xi)<2.e-9
                count+=1
    depths = np.array([.8,.8/np.sqrt(2)])
    for xi in (-.7,.51):
        for s in (-1,1):
            for u in (9.7,np.sqrt((np.pi/depths[0])**2+xi**2)-s*xi):
                raw = experiment(xi,s,u)(depths)
                M = [matrix(s*(1+x)*a) for x,a in zip(depths,raw.T)]
                assert abs(unwrapped(M,s,depths)-xi)<2.e-8
    print(f"{count} three-drive pressure inversions and 8 two-depth phase checks passed.")

    # Clamped area Hessian with b0=1 on a one-dimensional mesh.  The
    # applied pressure in graph coordinates is pi_s, after the Omega^4 area
    # and normal conversion.  Both the force and displacement ranks agree.
    grid = np.linspace(0.,1.,65)
    dx = grid[1]
    grad = np.diff(np.eye(len(grid))[:,1:-1],axis=0)/dx
    scale = (2/(1+grid[:-1]+grid[1:]))**.75
    stiffness = dx*grad.T@(scale[:,None]*grad)
    assert np.linalg.eigvalsh(stiffness)[0]>0
    for xi in (-.58,0.,.58):
        pol = 1 if xi>=0 else -1
        P = np.array([experiment(xi,pol,u)(grid[1:-1])[1] for u in (1.,2.5,4.,5.5,7.)]).T
        amplitude = solve(stiffness,dx*P,assume_a="pos")
        for data in (P,amplitude):
            vals = np.linalg.svd(data,compute_uv=False)
            assert (vals>vals[0]*1.e-9).sum()==(1 if xi==0 else 5)
    print("Clamped normal displacements and pressure profiles agree in three rank checks.")


def verify_modes():
    """Synthetic checks of spatial rank and the two-depth reconstruction.

    The optical data come from Q,P integration. Only the two cross ratios,
    their laboratory frequencies and d are used by the inversion. All
    aperture radii, gains and trial inputs here are numerical controls.
    """
    import numpy as np
    from math import pi, cos, cosh, sqrt, factorial
    from scipy.integrate import solve_ivp
    from scipy.optimize import brentq

    d = .32
    w1, w2 = .6, 1.3
    L = pi*pi/4
    nodes, weights = np.polynomial.legendre.leggauss(48)

    def C(t):
        return cos(sqrt(t)) if t >= 0 else cosh(sqrt(-t))

    def optical(clock, xi, s, w):
        v = s*clock*w
        def curls(x, state):
            q, p = state
            theta = xi*(1 + 2*x)
            dq = v*(p - theta*q)
            return (dq, theta*dq - v*q)
        sol = solve_ivp(curls, (0., 1.), [0., 2.], method="DOP853",
                        rtol=6.e-14, atol=2.e-15, max_step=.04, dense_output=True)
        assert sol.success
        def stress(x):
            q, p = sol.sol(x)
            a = 1 + 2*x
            return 2*a*a*xi*q*(p-xi*a*q)/2  # other trace / T_star
        return stress

    def readings(clock, xi, w):
        local = np.zeros((2, 2))
        masked = np.zeros_like(local)
        for j,s in enumerate([1,-1]):
            response = optical(clock,xi,s,w)
            # A common even translated mask within each column.
            radius = .10+.012*s+.01*w
            rho = weights*(1 + (.4+.1*s)*nodes**2)
            rho /= rho.sum()
            for i in range(2):
                x = (1+i)*d
                gain = (1+.30*i+.09*w*i)*s*(.8+.12*s*w)
                local[i,j] = gain*response(x)
                u = x + nodes*radius
                masked[i,j] = gain*(rho @ (response(u)/(1+2*u)**2))
            if xi:
                assert np.allclose(masked[1,j]*local[0,j]*(1+4*d)**2,
                                   masked[0,j]*local[1,j]*(1+2*d)**2,
                                   rtol=3.e-11,atol=1.e-15)
        return local, masked

    def logratio(matrix):
        assert np.linalg.matrix_rank(matrix)==2
        q = matrix[1,0]*matrix[0,1]/(matrix[0,0]*matrix[1,1])
        assert q>0.
        return np.log(q)

    def reconstruct(q1,q2):
        assert q1*q2>0.
        # For b>0 solve C(Aw^2+bw)/C(Aw^2-bw)=exp(-D).
        r1,r2 = np.exp(-abs(q1)), np.exp(-abs(q2))
        def b_from_a(a):
            m = a*w1*w1
            return brentq(lambda b:C(m+b*w1)-r1*C(m-b*w1),
                          0.,(L-m)/w1,xtol=1.e-14)
        def second(a):
            m = a*w2*w2
            b = b_from_a(a)
            if m+b*w2>=L:
                return -r2*C(m-b*w2)
            return C(m+b*w2)-r2*C(m-b*w2)
        assert second(0.)>0.
        a = brentq(second,0.,L/(w2*w2),xtol=1.e-14)
        b = b_from_a(a)
        assert a*w2*w2+b*w2<L
        t = sqrt(a)/(2*d)
        return t,-np.sign(q1)*b/(8*d*d*t)

    def ratio_controls():
        cases = zero = 0
        for t in (.8,1.2,1.35):
            for xi in (-.72,0.,.18,.36,.64):
                samples = [readings(t,xi,w) for w in (w1,w2)]
                if not xi:
                    assert not np.any(samples)
                    zero += 1
                    continue
                for z in (0,1):
                    q1,q2 = [logratio(p[z]) for p in samples]
                    assert q1*xi<0. and q2*xi<0.
                    values = reconstruct(q1,q2)
                    np.testing.assert_allclose(values,(t,xi),rtol=0.,atol=1.e-9)
                    cases += 1
        return cases,zero

    # Disjoint nonmatching positive masks only. The sign test and
    # cross-polarization rank drop survive without a cosine calibration.
    def maskpair(clock, xi, s, w):
        response = optical(clock,xi,s,w)
        values = []
        for i,(center,radius) in enumerate(((.2,.13),(.68,.1))):
            x = center+radius*nodes
            values.append((2*i+1)*(1+s*.2)*float((weights*(1+x*x))@response(x)))
        return np.array(values)
    for xi in (-.3,.3):
        T=1.2
        wp = .72
        wm = wp+2*xi/T
        plus = maskpair(T,xi,1,wp)
        def ratio(w):
            minus = maskpair(T,xi,-1,w)
            return np.log(plus[1]*minus[0]/(plus[0]*minus[1]))
        assert ratio(wp)*xi<0.
        assert abs(ratio(wm))<5.e-12
        wm_fit = brentq(ratio,.1,1.34)
        assert abs((wm_fit-wp)/2-xi/T)<1.e-11
    count,nzero = ratio_controls()
    print(f"{count} two-frequency inversions, {nzero} zero cases and two unequal-mask rank drops passed.")

    # Approximate the band operator in quadrature-weighted bases.
    # Quadrature demonstrates the bound but does not certify the continuum.
    x = (1+nodes[:,None])/2
    z = L*nodes[None,:]
    Y = x*np.sinc(2*x*np.sqrt(z+0j)/pi).real
    W = np.sqrt(weights[:,None]*weights[None,:])/2
    values = np.linalg.svd(W*Y, compute_uv=False)
    for n in (1,2,3,4,5,6,8,10):
        r = pi
        bound = r**(2*n)/factorial(2*n+1)/(1-r*r/((2*n+2)*(2*n+3)))/sqrt(4*n+3)
        Y0 = sum(x*(-4*z*x*x)**k/factorial(2*k+1) for k in range(n))
        assert values[n] <= np.linalg.norm(W*(Y-Y0))+3.e-15 <= bound+8.e-15
    print("Eight truncated-rank bounds passed for the normalized spatial kernel.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions.")
    verify_geometry()
    verify_order()
    verify_span()
    verify_embedding()
    verify_modes()
