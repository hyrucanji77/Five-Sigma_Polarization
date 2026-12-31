"""Appendix W. Reciprocal endpoint fields and the two-sign obstruction.

All symbolic tests use only the existing scalar or held local model. The
material slope used for the numerical control is from the 16-cell specimen.
Run with assertions enabled. No sky angle or optical coupling is supplied.
"""
import sympy as sp

if not __debug__:
    raise RuntimeError("Enable assertions.")

I=sp.eye(2)
R=sp.Rational
J=sp.Matrix([[0,1],[1,0]])
x=sp.Symbol("x",positive=True)
eps,w=sp.symbols("eps w",real=True)


def check(A):
    assert all(sp.simplify(sp.expand(t.rewrite(sp.exp)))==0 for t in A)


def boost(t):
    return sp.cosh(t)*I+sp.sinh(t)*J


def project(m):
    return [(sum(a[0,1]+s*a[1,0] for a in m)/2).simplify() for s in (1,-1)]


def ramp():
    # Full solve before differentiation for n/a*=eps*w*r/ell and a=a*.
    # The independent columns are (1,0) and (0,1), in the order (e,b).
    variations=[]
    for sig in (1,-1):
        B=sp.Matrix([[0,sig*x-eps*w],[sig*x,0]])
        mu=sp.sqrt(x*x-sig*x*eps*w)
        assert (B*B-mu**2*I).expand()==sp.zeros(2)
        T=sp.cosh(mu)*I+sp.sinh(mu)/mu*B
        T0=T.subs(eps,0)
        V=T.diff(eps).subs(eps,0)
        check(T0-boost(sig*x))
        check(V+w*sp.Matrix([[sig*sp.sinh(x),sp.cosh(x)+sp.sinh(x)/x],
                             [sp.cosh(x)-sp.sinh(x)/x,sig*sp.sinh(x)]])/2)
        variations.append(boost(-sig*x)*V)
    mat,wrong=project(variations)
    check([mat+w,wrong+w*sp.sinh(2*x)/(2*x)])
    print("Exact finite ramp, both field columns and signs, two projections passed.")


def layer(a,n,sign,r):
    # State (f,d), q=1, length log(r). Use exact rational hyperbolic functions.
    c=(r+1/r)/2
    s=(r-1/r)/2
    B=sp.Matrix([[-sign*n,1],[a*a-n*n,sign*n]])/a
    T=c*I+s*B
    assert sp.cancel(T.det()-1)==0
    return T


def convert(a,n,sign):
    # From (f,d) to (e,b), q=1.
    return sp.Matrix([[-sign*n/a,1/a],[sign,0]])


def steps():
    # Arms of unequal lengths, varying scalar coefficient, nonmonotone pairing.
    l=[R(2),R(3,2),R(5,4),R(7,5)]
    A=[R(1,5),-R(1,2),R(2,3),R(1,4)]
    P=[R(-1,4),R(5,7),R(-1,3),R(3,4)]
    symbolic=[]
    for sig in (1,-1):
        U=I
        for v,av,pv in zip(l,A,P):
            U=(layer(1+eps*av,eps*pv,sig,v)*U).applyfunc(sp.cancel)
        F=convert(1+eps*A[-1],eps*P[-1],sig)*U*convert(1+eps*A[0],eps*P[0],sig).inv()
        F0=F.subs(eps,0)
        M=(F0.inv()*F.diff(eps).subs(eps,0)).applyfunc(sp.cancel)
        assert M.trace()==A[0]-A[-1]
        symbolic.append(M)
    mat,wrong=project(symbolic)
    assert mat==P[0]-P[-1]==-1
    assert wrong==-sum((P[j]-P[j-1])*(sp.prod(l[:j])**2+sp.prod(l[:j])**-2)/2
                       for j in range(1,len(l)))
    print("Independent four-layer potential/flux solve, sum and difference:",
          mat,wrong)


def obstruction():
    # Positive varying coefficients, exact transfer and distinct common
    # real endpoint changes, including one orientation reversal.
    layers=[(R(3,2),R(1),R(2)),(R(4),R(-1),R(3,2)),(R(2),R(1,4),R(5,4))]
    C0=sp.Matrix([[1,2],[2,1]])
    C1=sp.Matrix([[3,1],[-4,2]])
    T=[]
    for sig in (1,-1):
        # From (f,d) to (d,b).
        H=sp.Matrix([[0,1],[sig,0]])
        U=I
        for a,n,r in layers:
            U=layer(a,n,sig,r)*U
        T.append(H*U*H.inv())
    assert all(t>0 for t in T[0]) and all(t>0 for t in T[1].inv())
    V=T[0]*T[1].inv()
    Y=[C1*T0*C0.inv() for T0 in T]
    assert (Y[0]*Y[1].inv()).trace()==V.trace()>2 and V.det()==1
    lower=2*sp.cosh(2*sum(sp.log(r)*sp.sqrt(1-(n/a)**2) for a,n,r in layers))
    assert V.trace()>lower.evalf(40)>2
    check([(boost(x)*boost(x)).trace()-2*sp.cosh(2*x)])
    print("Relative trace after independent end changes:",V.trace(),
          "lower bound",sp.N(lower,12))


def numbers():
    c=R(353,68016035495616)
    a=R(27741015234702083,48971545556843520)
    a2=R(2276091220013332213185532171,34696358134056717380664145920)
    k=-c**2/(a*(R(829,105)+a2))
    print("s=1, q ell=pi/2")
    print("Source off-diagonal sum",sp.N(-k,15))
    print("Inapplicable optical difference, ramp",sp.N(-k*sp.sinh(sp.pi)/sp.pi,15))
    print("Inapplicable optical difference, midpoint step",sp.N(-k*sp.cosh(sp.pi/2),15))
    print("Relative traces: reciprocal",sp.N(2*sp.cosh(sp.pi),15),"optical",-2)


if __name__=="__main__":
    ramp()
    steps()
    obstruction()
    numbers()
