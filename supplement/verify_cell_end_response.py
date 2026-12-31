"""Registration before and after the radial solve in Appendix V.

All cell algebra uses exact rational arithmetic and the existing specimen.
Optical assignments are tests. No measured rotation is supplied.
Run with assertions enabled. No downloaded data or companion code needed.
"""
from itertools import product, permutations
import sympy as sp
from mpmath import mp

if not __debug__:
    raise RuntimeError("Enable assertions.")
R = sp.Rational
pairs = [(0,1),(0,2),(0,3),(2,3),(3,1),(1,2)]
I = sp.eye(6)
W = I[[3,4,5,0,1,2],:]
cells = list(product((-1,1),repeat=4))
z = sp.Symbol("z")


def radial(sig):
    J = sp.zeros(6,8)
    for r,(i,j) in enumerate(pairs):
        c = 2*sig[i]*sig[j]
        J[r,2*i+int(sig[i]>0)] = c
        J[r,2*j+int(sig[j]>0)] = -c
    return J


def weight(sig):
    a,b,c,d = sig
    vs = [R(1+a,2),R(b-1,2),R(c,2),d]
    return R(1,2)+((z+sum(vs))**2+z*z+sum(v*v for v in vs))/60


def signature(v):
    J = sp.zeros(4,6)
    for r,(i,j) in enumerate(pairs):
        J[j,r] = v[i]
        J[i,r] = -v[j]
    return (2*J.T*J/sum(x*x for x in v)-I).applyfunc(sp.cancel)


D8 = [radial(sig) for sig in cells]
chi = [[sp.diff(weight(sig),z,k).subs(z,0) for sig in cells] for k in range(3)]
S = [signature(sp.eye(4)[:,k]) for k in range(4)]


def mean(M):
    return sum(M,sp.zeros(6))/16


def projection(Q,metric):
    return sp.Matrix([sp.trace((I+metric)*Q)/6,sp.trace((metric-I)*Q)/6,sp.trace(W*Q)/6])


def solve(metric,drop):
    D = [d[:,[k for k in range(8) if k!=drop]] for d in D8]
    A = sum((u*d.T*metric*d for u,d in zip(chi[0],D)),sp.zeros(7))
    H = sum((u*metric*d for u,d in zip(chi[0],D)),sp.zeros(6,7))
    assert A.rank()==7
    inv = A.inv()
    F = [I-d*inv*H.T for d in D]
    G = sum((u*d.T*metric*f for u,d,f in zip(chi[1],D,F)),sp.zeros(7,6))
    Fz = [-d*inv*G for d in D]
    assert mean(F)==I and mean(Fz)==sp.zeros(6)
    # Restore the redundant equation after gauge fixing.
    for order in (0,1):
        res = sp.zeros(8,6)
        for j,d in enumerate(D8):
            t = chi[order][j]*F[j]
            if order:
                t += chi[0][j]*Fz[j]
            res += d.T*metric*t
        assert res==sp.zeros(8,6)
    Q, Qz, Qzz = [mean([u*f.T*metric*f for u,f in zip(w,F)]) for w in chi]
    assert Q==metric*sum(chi[0])/16-H*inv*H.T/16
    Qzz -= G.T*inv*G/8
    return F,Fz,Q,Qz,Qzz


def rotations():
    for perm in permutations(range(4)):
        for signs in product((-1,1),repeat=4):
            T=sp.eye(4)[:,list(perm)]*sp.diag(*signs)
            if T.det()!=1:
                continue
            U = sp.zeros(6)
            for r,(i,j) in enumerate(pairs):
                for m,(k,l) in enumerate(pairs):
                    U[r,m] = T[i,k]*T[j,l]-T[i,l]*T[j,k]
            yield U


def rolled(sol):
    # Average each of the 192 signed permutations independently.
    vals = [sp.zeros(6),sp.zeros(6)]
    count = [0]*4
    for U in rotations():
        k = S.index(U.T*S[0]*U)
        assert U.T*W*U==W
        for m in (0,1):
            vals[m] += U*sol[k][m]*U.T/192
        count[k] += 1
    assert count==[48]*4
    for m in (0,1):
        a,b,n = projection(vals[m],S[0])
        assert vals[m]==(a-b)*I/2+(a+b)*S[0]/2+n*W
        assert sp.Matrix([a,b,n])==sum((projection(v[m],g) for v,g in zip(sol,S)),sp.zeros(3,1))/4
    return [projection(v,S[0]) for v in vals]


def finite_step():
    # A separate preparation. Independently set p=0 and p=epsilon in
    # two held cells of equal width. Exact transfer in each half, q=1.
    mp.dps=100
    def scalar(x):
        return mp.mpf(int(x.p))/int(x.q)
    def asmp(M):
        return mp.matrix([[scalar(t) for t in row] for row in M.tolist()])
    def tr(M):
        return sum(M[j,j] for j in range(M.rows))
    def raw(g):
        d=[a[:,:7] for a in D8]
        T=[x.row_join(I) for x in d]
        coeff=[asmp(sum((w*J.T*g*J for w,J in zip(v,T)),sp.zeros(13))/16) for v in chi]
        def work(Z):
            H=coeff[0]+Z*coeff[1]+(Z*Z/2)*coeff[2]
            return H[7:,7:]-H[7:,:7]*(H[:7,:7]**-1)*H[:7,7:]
        return work
    src=raw(I)
    mats=[raw(g) for g in S]
    W0=asmp(W)
    def energy(Z,p):
        Q=src(Z)
        return (mp.mpf(829)/420*Z**2+Z**4/280+(tr(Q)+p*tr(W0*Q))/12)
    def optics(Z):
        vals=[m(Z) for m in mats]
        A=sum(tr(asmp(I+g)*Q) for Q,g in zip(vals,S))/24
        C=sum(tr(asmp(g-I)*Q) for Q,g in zip(vals,S))/24
        M=sum(tr(W0*Q) for Q in vals)/24
        return mp.sqrt(C/A),mp.sqrt(A*C),-M
    speed,adm,a0=optics(mp.mpf(0))
    half=mp.pi/(4*speed)
    def layer(state,sign):
        g,Y,alpha=state
        Y,alpha=Y/adm,alpha/adm
        c,s=mp.cos(g*half),mp.sin(g*half)
        return mp.matrix([[c+sign*alpha*s/Y,s/Y],[-(Y**2+alpha**2)*s/Y,c-sign*alpha*s/Y]])
    def direct(p):
        root=mp.findroot(lambda u:mp.diff(lambda t:energy(t,p),u),mp.mpf(0),solver='secant')
        right=optics(root)
        def mixed(sign):
            T=layer(right,sign)*layer((speed,adm,a0),sign)
            return -1/T[0,1]
        return mixed(1)-mixed(-1)
    h=mp.mpf('1e-15')
    slope=(direct(h)-direct(-h))/(2*h)
    print("Independent finite two-layer optical solve at s=1, unit step derivative per q:",
          mp.nstr(slope,17))
    return slope



def compare():
    base = solve(I,7)
    assert base==solve(I,0)
    F,Fz,Q,Qz,Qzz=base
    a,c,a2 = Q.trace()/6,(W*Qz).trace()/6,Qzz.trace()/6
    assert a==R(27741015234702083,48971545556843520)
    assert c==R(353,68016035495616)
    assert a2==R(2276091220013332213185532171,34696358134056717380664145920)
    free,held=[],[]
    assert sum(S,sp.zeros(6))==sp.zeros(6)
    for k,g in enumerate(S):
        v=solve(g,7)
        assert v==solve(g,0)
        free.append(v[2:4])
        r0 = mean([u*f.T*g*f for u,f in zip(chi[0],F)])
        r1 = mean([u*f.T*g*f+w*(h.T*g*f+f.T*g*h)
                   for u,w,f,h in zip(chi[1],chi[0],F,Fz)])
        held.append((r0,r1))
        residual = sum((w*d.T*g*f for d,w,f in zip(D8,chi[0],F)),sp.zeros(8,6))
        print('normal',k,'mixed derivative',sp.N(projection(v[3],g)[2],14),
              'rank of frozen radial residual',residual.rank())
        assert residual.rank()>0
    (A,C,M),(Az,Cz,Mz) = rolled(free)
    (D,G,m),(Dz,Gz,mz) = rolled(held)
    assert M==Az==Cz==0 and A>0 and C>0 and Mz>0
    assert Mz==R(1624230230153565869502319,50952292143407622661249076508187200)
    assert D==G and D>0 and m==mz==Dz==Gz==0
    norm=sp.sqrt(A*C)
    print("192 rotations, both radial gauges and all weak rows passed.")
    print("free A, C, M_z",*(sp.N(y,16) for y in [A,C,Mz]))
    print("constrained A, C, M_z",sp.N(D,16),sp.N(G,16),mz)
    print("relative raw speed, admittance",sp.N(sp.sqrt(C/A),15),sp.N(norm,15))
    print("quarter diagnostic",sp.N(a*Mz/(norm*c),16))
    print("s, z_p, kappa, signed mixed end difference per q")
    for s in (0,1,10,100):
        zp=-c/(2*R(829,210)+s*a2)
        kap=-Mz*zp/norm
        print("0+" if s==0 else s, *(sp.N(y,16) for y in (zp,kap,2*kap/sp.pi)))
        if s==1:
            # Independent derivative of the quarter-period fundamental matrix.
            mp.dps=90
            k=mp.mpf(str(sp.N(kap,88)))
            assert abs(finite_step()/k-1)<mp.mpf("1e-40")
            def response(e):
                def N(sign):
                    x=mp.pi/2
                    u=mp.sqrt(x*x-sign*x*k*e)
                    return -u/(x*mp.sin(u))
                return N(1)-N(-1)
            assert abs(mp.diff(response,0)/(2*k/mp.pi)-1)<mp.mpf('1e-70')


def tilt():
    # The normal is varied relative to the same specimen, not by relabeling
    # both the specimen and the clock together.
    t=sp.Symbol('t')
    g=(signature([1,t,0,0])*(1+t*t)).applyfunc(sp.cancel)
    D = [d[:,:7] for d in D8]
    A=sum((u*d.T*g*d for u,d in zip(chi[0],D)),sp.zeros(7))
    B=sum((u*g*d for u,d in zip(chi[0],D)),sp.zeros(6,7))
    P=sp.Poly(A.det(method='domain-ge'),t)
    b=B[0,:]
    aug=A.row_join(b.T).col_join(b.row_join(sp.zeros(1)))
    Q=sp.Poly(aug.det(method='domain-ge'),t)
    assert P.eval(0)<0<P.eval(1)
    lo,hi=R(884882758,10**9),R(884882759,10**9)
    assert P.count_roots(0,1)==P.count_roots(lo,hi)==1
    assert P.gcd(P.diff()).count_roots(0,1)==0
    assert P.gcd(Q).count_roots(0,1)==0
    Az=sum((u*d.T*g*d for u,d in zip(chi[1],D)),sp.zeros(7))
    v=sp.Matrix([(-1)**i*A.minor_submatrix(0,i).det(method="domain-ge")
                 for i in range(7)]).applyfunc(sp.expand)
    u=(B*v).applyfunc(sp.expand)
    assert (A*v-sp.eye(7)[:,0]*P.as_expr()).applyfunc(sp.expand)==sp.zeros(7,1)
    terms=[sp.Poly(y,t) for y in (v[0],(u.T*W*u)[0],(v.T*Az*v)[0])]
    assert [f.degree() for f in terms]==[12,28,26]
    assert all(P.gcd(f).count_roots(0,1)==0 for f in terms)
    print("Signed derivative double pole: nonzero cofactor, wedge and phase contractions.")
    print("Tilt: single simple singularity on [0,1] in",lo,hi,
          "with nonzero bordered determinant for input 01.")


def ramp():
    a,n,b,E,x,y,z,r,ell=sp.symbols("a n b E x y z r ell",nonzero=True)
    e1,e2,e3=[sp.eye(3)[:,i] for i in range(3)]
    de=r*e2/(2*b*ell)
    db=-x*e3*(1/(2*b)+b*n/a)/ell
    dp=2*((E*e1).dot(db)+(b*e2).dot(de))
    ds=2*((E*e1).dot(de)+(b*e2).dot(db))
    assert dp==r/ell and ds==0
    dd=a*de+n*dp*b*e2
    dh=a*db+n*dp*E*e1
    def curl(v):
        return sum((e.cross(v.diff(coord)) for e,coord in
                    zip((e1,e2,e3),(x,y,z))),sp.zeros(3,1))
    for v,w in ((db,de),(dd,dh)):
        assert v.jacobian([x,y,z]).trace()==0
        assert (v.diff(r)-curl(w)).applyfunc(sp.simplify)==sp.zeros(3,1)
    assert sp.simplify((a/(2*b)+b*n)*dp-dd[1]-a*E*db[0]/b)==0
    print("Local ramp: invariant, divergence, curl and periodic mean identities passed.")


if __name__=="__main__":
    ramp()
    compare()
    tilt()
