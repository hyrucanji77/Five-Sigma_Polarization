"""Exact checks of Appendix G, What Does a Five-Sigma Polarization Rotation Identify?

Requires SymPy. Run with Python 3 without -O. No input data or other local
modules are required. The output CSV uses a unit forcing to check the
linear boundary solver. It is not an estimate of an electromagnetic coupling.
"""
import csv
from itertools import combinations, product
from pathlib import Path
import sympy as sp

I = sp.eye(3)
O = sp.zeros(3)
I6 = sp.eye(6)


def blocks(a, b, c, d):
    return a.row_join(b).col_join(c.row_join(d))


W = blocks(O, I, I, O)
J = blocks(O, I, -I, O)


def zero(q):
    if isinstance(q, sp.MatrixBase):
        for x in q:
            zero(x)
    else:
        assert sp.simplify(q) == 0, q


def stationary():
    # A nonconstant metric star, ordinary source relaxation and a signed control.
    t, eta, xi, Y = sp.symbols('t eta xi Y', real=True)
    v = sp.exp(eta)
    jv = blocks(O, v*I, -I/v, O)
    f = sp.Matrix(sp.symbols("f:6"))
    p = 2*t+t**2
    density = (eta-t)**2/2 - Y*(f.T*W*(jv+xi*p*I6)*f)[0]/2
    at = dict.fromkeys(f, 0)
    at[eta] = t
    variables = [t, *f, eta]
    h = sp.hessian(density, variables)
    h0 = h.subs(at)
    lifts = sp.eye(7).col_join(-h0[7:,:7]/h0[7,7])
    zero((h0*lifts)[7:,:])
    full = -sum((lifts[k,0]*h.diff(u).subs(at) for k,u in enumerate(variables)),
                sp.zeros(8))
    reaction = lifts[:,1:].T*full*lifts[:,1:]
    j = jv.subs(eta,t)
    zero(reaction-Y*W*(j.diff(t)+xi*p.diff(t)*I6))
    zero((reaction-j.T*reaction*j)/2-Y*xi*p.diff(t)*W)
    zero((W*reaction).trace()-6*Y*xi*p.diff(t))
    zero(reaction[0,0]-Y*sp.exp(-t))
    # Nonzero stationary mixed blocks. Compare three lifted derivatives
    # against a fully eliminated nonlinear example on a regular branch.
    u, v, z = sp.symbols('u v z', real=True)
    q = (2+t)*z**2/2 - (t**2+u+t*v+u*v)*z + t*u*v
    args = [t,u,v,z]
    z0 = sp.solve(q.diff(z),z)[0]
    H = sp.hessian(q,args)
    L = sp.eye(3).col_join(-H[3:,:3]/H[3,3])
    projected = sum((L[k,0]*H.diff(w) for k,w in enumerate(args)),sp.zeros(4))
    zero((L[:,1].T*projected*L[:,2])[0].subs(z,z0)-q.subs(z,z0).diff(t,u,v))
    print("Seven lifts, moving star, dual pairs, nonzero mixed block: exact")


def legendre(M):
    A, B, C = M[:3,:3], M[:3,3:], M[3:,3:]
    U = A.inv()
    return blocks(B.T*U, C-B.T*U*B, -U, U*B)


def canonical():
    # Fixed field energy, fixed displacement force and a general anisotropic
    # compatible Hessian with a nonvanishing antisymmetric mixed block.
    t, Y, e, d, b = sp.symbols("t Y e d b",positive=True)
    alpha = t**2-2*t
    L = Y*(e**2-b**2)/2-alpha*e*b
    H = (d+alpha*b)**2/(2*Y)+Y*b*b/2
    zero((e*L.diff(e)-b*L.diff(b))/2-Y*(e**2+b**2)/2)
    zero(H.diff(t).subs(d,L.diff(e))+L.diff(t))
    A = sp.Matrix([[3,1,0],[1,4,1],[0,1,2]])
    skew = sp.Matrix([[0,1,2],[-1,0,3],[-2,-3,0]])/9
    N = alpha*A+skew
    C = (Y**2+alpha**2)*A
    M = blocks(A,N,N.T,C)
    K = legendre(M)
    zero((K-alpha*I6).applyfunc(sp.factor)**2+Y**2*I6)
    for u in [I[:,i] for i in range(3)]+[sp.Matrix([2,3,-1])]:
        a,n,c = [u.dot(X*u) for X in (A,N,C)]
        zero(a*c-n*n-(Y*a)**2)
        zero((n/(Y*a)).diff(t)-alpha.diff(t)/Y)
    print("Energy cancellation, fixed-displacement force and canonical ratios: exact")


def phase():
    a, b, c = sp.symbols('a b c', real=True)
    K = legendre(blocks(a*I,b*I,b*I,c*I))
    zero((K-b*I6/a)**2+(a*c-b*b)/a**2*I6)
    # Exact stationary control S = z^2/2 + (1+z)|u|^2/2.
    u = sp.Matrix(sp.symbols("u:6"))
    s = u.dot(u)
    M = sp.hessian(s/2-s**2/8, list(u))
    zero(M-(1-s/2)*I6+u*u.T)
    h = sp.symbols('h',positive=True)
    Ms = [M.subs(dict(zip(u,h*(I6[:,i]+I6[:,i+3])))) for i in range(3)]
    avg = sum(Ms,sp.zeros(6))/3
    single = legendre(Ms[0])
    tr = sp.factor(single.trace()/6)
    zero(tr+h**2/(3*(1-2*h**2)))
    defect = (single-tr*I6)**2
    assert defect[4,1].subs(h,sp.Rational(1,4)) != 0
    mean = legendre(avg)
    alpha = sp.factor(mean.trace()/6)
    speed2 = (1-h**2)*(1-5*h**2/3)
    Y2 = speed2/(1-4*h**2/3)**2
    zero((mean-alpha*I6).applyfunc(sp.cancel)**2+Y2*I6)
    zero(sp.limit(alpha/(2*h*h*sp.sqrt(Y2)),h,0)+sp.Rational(1,6))
    zero(sp.limit(sp.log(speed2)/(4*h*h),h,0)+sp.Rational(2,3))
    # General weak susceptibility with s varied and p/s fixed.
    s,x,y,p,r,ch = sp.symbols('s x y p r ch',positive=True)
    ac = (ch-r*s/2-r*x*s/3)*(ch-r*s/2-r*y*s/3)
    v2 = ac-(r*p*s/6)**2
    zero((sp.diff(v2,s).subs({s:0,y:1-x})/(2*ch**2))+2*r/(3*ch))
    zero(((-r*p/6)/sp.sqrt(v2.subs(s,0)))/p + r/(6*ch))
    print("Single-cell nonzero trace, failed closure and isotropic closure: exact")
    print("Dimensionless synthetic equilibrium only: slope -1/6, log-speed slope -2/3")


def transfer():
    # Verify the elimination, differential identity and two formal limits
    # of the necessary homogeneous compatibility relation.
    r,w,H,A,k,s = sp.symbols("r w H A k s",nonzero=True,real=True)
    x = s/(1+r*r)
    z = A/(x*(A-r*w))
    a,b,c = 1-z*x,-z*x*r*w,1-z*x*r*r
    zero(b/a-A)
    eq = r*w*(A**2+H-1)+(1-r*r)*A
    zero(eq.subs(H,c/a-A*A))
    P = 2*w*r*x
    L = (A*(1-3*r*r)+2*r*w)/(3*A*(1+r*r))
    zero((r*P.diff(r)-2*P.diff(s)/(3*z))/P-L)
    d = (1-r*r+2*A*r*w)
    T = (A-k)*(A*(1-3*r*r)+2*r*w)*d-3*A**2*(1+r*r)**2
    zero((r*eq.diff(r)+eq.diff(A)*(A-k)*L).subs(H,c/a-A*A)*3*A*(1+r*r)-T)
    m = sp.symbols('m',positive=True)
    # Ratios r=(-1/(w*A))*m and r=w*A*m have m -> 1 at the respective ends.
    zero(sp.limit((T/A**2).subs(r,-m/(w*A)),A,sp.oo).subs(m,1)+4)
    zero(sp.limit((T/(A**2*r**4)).subs(r,w*A*m),A,sp.oo).subs(m,1)+6)
    print("Homogeneous transfer identity and obstruction limits -4, -6: exact")


PAIRS = list(combinations(range(4),2))
TRIPLES = list(combinations(range(4),3))
Q = sp.Matrix(6,6,lambda i,j:sp.LeviCivita(*PAIRS[i],*PAIRS[j]))
F0 = sp.Matrix([1,0,0,0,0,2])


def wedge(a,b):
    return sp.Matrix([a[i]*b[j]-a[j]*b[i] for i,j in PAIRS])


def ball():
    coords = sp.Matrix(sp.symbols('t x y z'))
    t,x,y,z = coords
    def exterior1(a):
        return sp.Matrix([a[j].diff(coords[i])-a[i].diff(coords[j]) for i,j in PAIRS])
    def exterior2(F):
        def part(i,j,k):
            return F[PAIRS.index((j,k))].diff(coords[i])
        return sp.Matrix([part(i,j,k)-part(j,i,k)+part(k,i,j) for i,j,k in TRIPLES])
    dt,dx,dy,dz = [sp.eye(4)[:,i] for i in range(4)]
    jp = sp.diag(1,1,1,-1,-1,-1)*Q
    f1 = (t-z)*wedge(dt-dz,dx)
    f2 = wedge(dt+dz,dy)
    for f in [f1,f2]:
        zero(exterior2(f))
        zero(exterior2(jp*f))
        zero(f.dot(Q*f))
        zero(f.dot(Q*jp*f))
    sig = 2*f1.dot(Q*f2)
    zero(sig+4*(t-z))
    R = sp.symbols('R',positive=True)
    v = (R**2-coords.dot(coords))*(4*dx+2*dy)/3
    D = exterior1(v)
    source = exterior2(sig*F0)
    zero(source-sp.Matrix([0,4,-8,0]))
    zero(exterior2(Q*D)-source)
    zero(exterior2(D))
    zero(D[0]-2*D[5]+8*(t+z)/3)
    test = exterior1((R**2-coords.dot(coords))*dx)
    # Mean squared Cartesian coordinate on the four-ball is R^2/6.
    poly = sp.Poly(D.dot(test).expand(),*coords)
    mean = sum(v*R**2/6 for powers,v in poly.terms() if 2 in powers)
    assert poly.is_homogeneous and poly.total_degree()==2
    zero(mean-8*R**2/3)
    print("Crossed Maxwell waves, four-ball, stress and integrated inverse: exact")


def mesh(M):
    """Galerkin solve on all signed simplices with fixed boundary cochains."""
    cols = M.inv().T
    H, g, constant = sp.zeros(8), sp.zeros(8,1), sp.zeros(8,1)
    volume = abs(M.det())/24
    for signs in product((-1,1),repeat=4):
        dl = [signs[i]*cols[:,i] for i in range(4)]
        dl0 = -sum(dl,sp.zeros(4,1))
        R = sp.zeros(6,8)
        for i in range(4):
            R[:,2*i+int(signs[i]>0)] = 2*wedge(dl0,dl[i])
        center = M*sp.Matrix(signs)/5
        sigma = -4*(center[0]-center[3])
        H += volume*R.T*R
        g += volume*sigma*R.T*Q*F0
        constant += volume*R.T*Q*F0
    zero(constant)
    one = sp.ones(8,1)
    zero(H*one)
    zero(g.dot(one))
    assert H.rank()==7
    co = (H+one*one.T).inv()*g
    zero(H*co-g)
    zero(co.dot(one))
    work = g.dot(co)
    assert work>0
    zero(work-co.dot(H*co))
    # Independent odd-parity reduction using the body current instead of
    # the weak flux and the full eight-edge assembly above.
    G = cols.T*cols
    P = G.trace()*G-G**2
    q = cols.T*sp.Matrix([0,8,4,0])
    t = P.inv()*q/10
    zero(co-sp.Matrix([sign*y for y in t for sign in (-1,1)]))
    zero(work-16*volume*q.dot(P.inv()*q)/25)
    if M==sp.eye(4):
        zero(work-sp.Rational(32,45))
    return work,co


def main():
    if not __debug__:
        raise RuntimeError("Use ordinary Python without -O")
    stationary()
    canonical()
    phase()
    transfer()
    ball()
    affine = sp.Matrix([[100,15,-8,5],[0,92,12,-7],[0,0,108,11],[0,0,0,95]])/100
    target = Path(__file__).resolve().parent/'results'
    target.mkdir(exist_ok=True)
    with (target/'backreaction_mesh.csv').open('w',newline='',encoding='utf-8') as out:
        writer = csv.writer(out,lineterminator='\n')
        writer.writerow(['geometry','rank','constant_load_norm','unit_work_exact','unit_work_decimal']+
                        [f'c{i}{sign}' for i in range(1,5) for sign in ('minus','plus')])
        for name,M in [('unit',sp.eye(4)),('affine',affine)]:
            work,co = mesh(M)
            writer.writerow([name,7,0,str(work),str(work.evalf(14)),*map(str,co)])
            print(f"{name} mesh: rank 7, constant load 0, unit work {work.evalf(12)}")
    print("All identities passed. No empirical or fitted coupling is used.")


if __name__ == '__main__':
    main()
