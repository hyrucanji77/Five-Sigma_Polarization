"""Simultaneous determination of the electromagnetic coupling, version 3.35.

Run in this directory. Requires numpy, scipy and sympy as in supplement/requirements.txt.
All protocols below are mathematical controls. No astronomical data or fitted inputs.
"""
from pathlib import Path
import csv
import numpy as np
import sympy as sp
from scipy.integrate import solve_bvp, solve_ivp
from scipy.optimize import root
from numpy.polynomial.legendre import leggauss

if not __debug__:
    raise RuntimeError("Run with assertions enabled.")


def near(x, y, tol=3e-10):
    np.testing.assert_allclose(x, y, rtol=tol, atol=tol)


def algebra():
    # A complete bordered tangent with an unknown slope and a derived record.
    k = sp.symbols("k", real=True)
    K = sp.Matrix([[4, 1, 1], [1, 3, -1], [1, -1, 0]])
    z = K.inv() * sp.Matrix([1, 2, 0])
    M = sp.Matrix([[1, -2*k], [-2*k, 1]])
    D = sp.diag(K, M)
    y = D.inv()*sp.Matrix([1, 2, 0, 1, 0])
    assert y[:3, :] == z
    R = D.row_join(D.diff(k)*y)
    v = y.diff(k).col_join(sp.ones(1, 1))
    assert (R*v).applyfunc(sp.factor).is_zero_matrix
    # The common datum is a source coordinate. An independent mixed row is different.
    for row, rank in [([1, 0, 0, 0, 0, 0], 5), ([0, 0, 0, 0, 1, 0], 6)]:
        assert R.col_join(sp.Matrix([row])).subs(k, 0).rank() == rank
    # Dual sheet, projected exterior derivative and angular obstruction.
    d, m, Y = sp.symbols('d m Y', positive=True)
    for eps in (-1, 1):
        C = sp.Matrix([[Y, eps*m], [eps*Y*m/d**2, 1]])
        assert sp.simplify(C.det()-Y*(1-m**2/d**2)) == 0
        assert (C.subs(m,d)*sp.Matrix([-eps*d/Y, 1])).is_zero_matrix
    x, y = sp.symbols('x y', real=True)
    b = sp.Matrix([x, -y, 1])/sp.sqrt(2)
    assert sp.Matrix([2*x, 2*y, 0]).cross(b).subs({x:1, y:0}) != sp.zeros(3,1)
    # Grounded finite stationary response, Taylor coefficients of both reactions.
    t = sp.Symbol('t')
    R = 2*t/sp.log((1-t)/(1-3*t))
    f = sp.series(R,t,0,5).removeO()
    assert sp.expand(f - (1-2*t-t**2/3-2*t**3/3-64*t**4/45)) == 0
    # Dynamic and static covariants of identical profiles.
    a, q = sp.symbols('a q')
    g = q*x + a*x*(1-x)
    avg = lambda expr: sp.integrate(expr,(x,0,1))
    mu = avg(g)
    var = avg(g**2)-mu**2
    assert sp.simplify(mu*(q-mu)-var-(q*q/6-a*a/30)) == 0
    # A universal energy and momentum check for the optical comparisons.
    D, B = [sp.Matrix(sp.symbols(name+'1:4')) for name in ('D','B')]
    E = D/Y + k*B
    H = Y*(B+k*E)
    assert (E.cross(H)-D.cross(B)).applyfunc(sp.simplify).is_zero_matrix
    assert sp.simplify(E.dot(D)-Y*(E.dot(E)-B.dot(B))/2+Y*k*E.dot(B)
                       -Y*(E.dot(E)+B.dot(B))/2) == 0


def terminal(t, tilt, sigma=1., voltage=0., order=48):
    """Full discretized Euler equations and their two-multiplier reduction."""
    x, weights = leggauss(order)
    weights /= 2
    w = 2+x
    N = 1+tilt*x
    assert np.all(1-N*(w*t)**2 > 0)
    I = np.eye(order)
    T = -np.diag(t*w)
    M = np.block([[I, T], [T, np.diag(1/N)]])
    L = np.kron(np.eye(2), np.ones((order,1)))
    P = np.kron(np.eye(2), weights[None,:])
    target = np.array([sigma, voltage])
    joint = np.block([[M,-L],[P, np.zeros((2,2))]])
    sol = np.linalg.solve(joint,np.r_[np.zeros(2*order),target])
    C, D = sol[-2:]
    e, E = np.split(sol[:-2],2)
    G = np.array([[np.ones_like(w),t*N*w],[t*N*w,N]]) @ (weights/(1-N*(t*w)**2))
    near(np.linalg.solve(G,target), [C,D])
    near(e-t*w*E,C)
    near(E/N-t*w*e,D)
    p = e*w
    mean = weights@(N*p)
    var = weights@(N*(p-mean)**2)
    near(D, voltage-t*mean)
    near(C*sigma+D*voltage,weights@(e*e)+voltage**2-2*t*voltage*mean-t*t*var)
    if tilt == 0:
        def R(t):
            if t == 0:
                return 1.
            return 2*t/(np.log1p(-t)-np.log1p(-3*t))
        near(C+D,(sigma+voltage)*R(t))
        near(C-D,(sigma-voltage)*R(-t))
        if voltage == 0 and t != 0:
            derivative = lambda u: -R(u)**2*(weights@(w/(1-u*w)**2))
            near((derivative(t)-derivative(-t))/(4*t),-var/sigma**2)
    return C,D,e,E


def stationary():
    for t in (0.,1/12,1/6,1/4):
        for tilt in (-.6,0.,.6):
            for sigma in (-1.,1.):
                cp,dp,ep,fp = terminal(t,tilt,sigma)
                cm,dm,em,fm = terminal(-t,tilt,sigma)
                near([cp,dp],[cm,-dm])
                near(ep,em)
                near(fp,-fm)
                terminal(t,tilt,sigma,.17)
    # Independent check of the two source variations after solving for the voltage.
    x, wt = leggauss(48)
    w = 2+x
    h = 1.e-4
    for tilt in (-.6,0.,.6):
        N = 1+tilt*x
        m = 2+tilt/3
        g = 1/3-tilt**2/9
        plus = terminal(h,tilt,voltage=1)[2]
        minus = terminal(h,tilt,voltage=-1)[2]
        near((plus-minus)/(2*h),N*w-m,2e-6)
        near((terminal(h,tilt)[2]-1)/h**2,N*w*(w-m)-g,2e-6)


def odds(u,s,q,a):
    def ode(x,v):
        m = v.reshape(2,2)
        return (np.array([[0,1],[-u*u-s*u*(q+a*(1-2*x)),0]]) @ m).ravel()
    sol = solve_ivp(ode,[0,1],np.eye(2).ravel(),method='DOP853',rtol=2e-13,atol=1e-15)
    assert sol.success
    A,B,C,D = sol.y[:,-1]
    near(A*D-B*C,1.)
    return ((D-A)**2+(u*B+C/u)**2)/4


def low_frequency():
    for q,a in [(2,0),(-2,1),(1,20),(0,1),(2,5)]:
        def slope(u):
            r = [odds(u,s,q,a) for s in (-1,1)]
            near(sum(r)/2,q*q/4,5e-6)
            return (r[0]-r[1])/u
        h = 1e-4
        near((4*slope(h/2)-slope(h))/3,q*(q*q/6-a*a/30),2e-8)


def scattering(k,s,intensity,u=2.):
    """One joint solve for the returning wave, magnetic excitation and source flux.
    Column order is real and imaginary parts of U,V followed by the integral of e.
    Left and right leads retain the unloaded endpoint coefficients.
    """
    def fields(x,y,C):
        w = 1+2*x
        U = y[0]+1j*y[1]
        V = y[2]+1j*y[3]
        h = k*w*intensity/2
        e = (C+h*(np.conj(U)*V).real)/(1+h*k*w*abs(U)**2)
        return U,V,e,k*w*e
    def rhs(x,y,c):
        U,V,e,theta = fields(x,y,c[0])
        a = s*u*(V-theta*U)
        b = theta*a-s*u*U
        return np.array([a.real,a.imag,b.real,b.imag,e])
    def bc(yl,yr,c):
        L,G = yl[0]+1j*yl[1],yl[2]+1j*yl[3]
        R,H = yr[0]+1j*yr[1],yr[2]+1j*yr[3]
        l = G-k*L-1j*s*(2-L)
        r = H-(3*k+1j*s)*R
        return np.array([l.real,l.imag,r.real,r.imag,yl[4],yr[4]-1])
    # Continuation is in incident intensity only.
    x = np.linspace(0,1,65)
    U = np.exp(1j*u*x)
    V = (k*(1+2*x)+1j*s)*U
    guess = np.vstack((U.real,U.imag,V.real,V.imag,x))
    c = np.array([1.])
    for power in ([0.] if not intensity else [0.,intensity/2,intensity]):
        intensity = power
        sol = solve_bvp(rhs,bc,x,guess,p=c,tol=3e-9,max_nodes=7000)
        assert sol.success, sol.message
        guess,c = sol.sol(x),sol.p
    C = c[0]
    X,H = leggauss(96)
    X,H = (X+1)/2,H/2
    U,V,e,theta = fields(X,sol.sol(X),C)
    r = complex(*guess[:2,0])-1
    trans = complex(*guess[:2,-1])
    near(abs(r)**2+abs(trans)**2,1.,1e-8)
    near(s*np.imag(np.conj(U)*V),abs(trans)**2,1e-8)
    near(e-k*(1+2*X)*intensity/2*(np.conj(U)*(V-theta*U)).real,C)
    near(H@e,1.,1e-8)
    boundary = 3*abs(trans)**2-abs(1+r)**2-2*(H@abs(U)**2)
    near(1-C,k*s*intensity*boundary/(4*u),1e-8)
    # Independent shooting in (U, U', integral e) with interface jumps.
    def shoot(a):
        R = complex(*a[:2])
        c0 = a[2]
        def data(x,U,P):
            w = 1+2*x
            h = k*intensity*s/(2*u)
            return w,h,c0+h*w*(U.conjugate()*P).real
        def fun(x,y):
            U,P = y[:2]
            w,h,e = data(x,U,P)
            # e'=h[2Re(U*P)+w(|P|²+Re(U*P'))], theta'=k(2e+w e').
            theta_x = k*(2*e+w*h*(2*(U.conjugate()*P).real+
                          w*(abs(P)**2-u**2*abs(U)**2)))/(1+k*w*w*h*s*u*abs(U)**2)
            return [P,-(u**2+s*u*theta_x)*U,e]
        L = 1+R
        h = k*intensity*s/(2*u)
        Z = 1j*u*(1-R)+s*u*k*(1-c0)*L
        P0 = Z-(s*u*k*h)*(L.conjugate()*Z).real*L/(1+s*u*k*h*abs(L)**2)
        ivp = solve_ivp(fun,[0,1],[L,P0,0j],method="DOP853",rtol=2e-12,atol=2e-14)
        assert ivp.success
        T,P,integral = ivp.y[:,-1]
        res = P-(1j*u+s*u*3*k*(1-data(1,T,P)[2]))*T
        return [res.real,res.imag,integral.real-1]
    # A separate initial guess from the *unloaded* linear ramp.
    y = u*u+s*u*2*k
    F = np.sinc(np.sqrt(y)/np.pi)
    r0 = 1j*s*k*F/(np.cos(np.sqrt(y))-1j*(u+s*k)*F)
    shot = root(shoot,[r0.real,r0.imag,1.],tol=1e-10)
    assert shot.success or np.linalg.norm(shot.fun)<1e-10
    near(shot.fun,0.,1e-9)
    near(shot.x,[r.real,r.imag,C],3e-8)
    if not intensity:
        near(r,r0,1e-8)
    return np.array([abs(r)**2,C,np.sqrt(H@(e-1)**2)])


def reaction_kernel(z):
    # Integrate the real entire sine ratio, including its continuation below cutoff.
    x, weights = leggauss(40)
    v = (1+x)/2
    if z == 0:
        return 5/3
    a = np.sqrt(complex(z))
    return ((np.sin(a)/a)**2 + weights@(np.sin(a*v)/a)**2).real


def reaction_checks():
    from scipy.optimize import brentq
    for u in (.01,.75,2.,3.,3.141):
        for k in (-6.,-1.,-.01,0.,.01,1.,6.):
            R = [k*k*reaction_kernel(u*u+2*s*u*k)/2 for s in (-1,1)]
            near(np.sign(R[0]-R[1]),np.sign(k))
            a = brentq(lambda x:x*x*reaction_kernel(u*u-2*u*x)/2-max(R),0.,8.)
            near(np.sign(R[0]-R[1])*a,k)
    for s in (-1,1):
        h = 0.0001
        p0,_,_ = scattering(1.,s,0.)
        c1,c2 = [scattering(1.,s,x)[1] for x in (h,2*h)]
        R = (3-4*c1+c2)/(2*h*(1-p0))
        near(R,reaction_kernel(4+4*s)/2,1e-6)
    near(reaction_kernel(0)/4,5/12)
    near(reaction_kernel(np.pi**2),1/np.pi**2)


def corpus(pdf19,pdf20):
    """Optional page index. Use the supplied Core 19 and 20, 14 December 2026."""
    import re
    import subprocess
    import unicodedata
    def norm(t):
        return ' '.join(unicodedata.normalize("NFKC",re.sub(r'[-‐] *\n *','',t)).lower().split())
    patterns=[r'birefring|axion|magnetoelectric|magneto-electric|polarization rotation|optical activ|faraday rotation|cherni?.?simons|pontryagin|parity.odd',r'electromagn|photon|maxwell|magnetostat|electrodynam|excitation|radiation pressure',r'constitutive|coupling|hodge|interface|polarization|helicity|gauge|chirali|reciprocal|admittance']
    rows = []
    for file,volume,count,total in [(pdf20,20,52,1643),(pdf19,19,53,1689)]:
        raw = subprocess.check_output(['pdftotext','-layout',str(Path(file).resolve()),'-'])
        s = raw.decode('utf8').split('\f')[:-1]
        assert len(s)==total
        entries = re.findall(r'^\s*(\d\d) .*?(?:RG|PP)\s+([0-9,]+)\s*$', '\n'.join(s[2:8]).replace(',',''),re.M)
        ix = [(int(i),int(j)) for i,j in entries]
        assert [i for i,j in ix] == list(range(1,count+1))
        pages = list(map(norm,s))
        for (i,start),(_,end) in zip(ix,ix[1:]+[(None,len(s)+1)]):
            loc = [set(j for j in range(start,end) if re.search(pattern,pages[j-1])) for pattern in patterns]
            rows.append([volume,i,start,end-1]+[' '.join(map(str,sorted(x))) for x in loc+[loc[1]&loc[2]]])
    with Path('corpus_locator.csv').open('w',newline='') as fp:
        w = csv.writer(fp,lineterminator='\n')
        w.writerow(['volume','item','first_page','last_page','direct_terms','field_terms','response_terms','common_pages'])
        w.writerows(rows)


def run():
    algebra()
    print("Exact bordered rank, dual constraints, Taylor terms, profile moments and energy checks passed.")
    stationary()
    print("Finite stationary matrix and independent constrained solves agree, including both signs and tilted clocks.")
    low_frequency()
    print("Static to low-frequency identity passed on five profiles, including two nonmonotone contrasts.")
    reaction_checks()
    print("35 signed load inversions and two forward force derivatives agree with the kernel.")
    rows = []
    for I in [0.,1/16]:
        for k in [-1,0,1]:
            C,D,_,_ = terminal(k/6,0.)
            for s in [-1,1]:
                P,load,norm = scattering(k,s,I)
                rows.append([k,s,I,C,D,P,load,norm])
    for k,s,I,C,D,P,load,norm in rows:
        match = next(x for x in rows if x[:3]==[-k,-s,I])
        near([C,-D,P,load,norm],match[3:],1e-8)
    print("12 wave solves agree with separate shooting, mean reciprocal flux and optical flux balance.")
    print("The two fixed opposite responses exchange circular channels. No fitted or observed inputs.")
    with Path('joint_controls.csv').open('w',newline='') as fp:
        writer = csv.writer(fp,lineterminator='\n')
        writer.writerow(['comparison_kappa','incident_s','wave_amplitude_squared','static_C_at_b_1_over_6',
                         'static_D_at_b_1_over_6','reflected_fraction_u_2','wave_C','wave_rms_e_minus_1'])
        for row in rows:
            writer.writerow([*row[:3],*[format(x if abs(x)>1.e-10 else 0.,'.8f') for x in row[3:]]])


if __name__ == '__main__':
    import sys
    if len(sys.argv)==4 and sys.argv[1]=='--corpus':
        corpus(*sys.argv[2:])
    elif len(sys.argv)==1:
        run()
    else:
        raise SystemExit('Optional usage: --corpus path_to_core19.pdf path_to_core20.pdf')
