"""Version 3.32, Appendix AF. Run with Python 3.12 and SymPy 1.14.
No fitting, network access or observations. Results go beside this file.
All numeric bounds on the two phase shapes come from program 54.
"""
from pathlib import Path
from math import isqrt, factorial
from fractions import Fraction as Q
import csv
import sympy as s
if not __debug__:
    raise RuntimeError("Enable assertions.")
home=Path(__file__).resolve().parent
t=s.Symbol('t',real=True)
def chk(z):
    if isinstance(z,s.MatrixBase):
        for a in z:chk(a)
    else:
        assert s.simplify(z)==0,z
def at(z):return z.subs(t,0)
def central_pair(Splus,Sminus):
    """Exact real two-by-two matrices at the center. Caller must also test transfer."""
    for M in (Splus,Sminus):
        if M.shape!=(2,2) or M!=M.T or M[0,0]<=0 or M.det()<=0:
            raise ValueError("A central matrix fails positivity or symmetry.")
    D=Splus.det()
    if s.simplify(D-Sminus.det())!=0:
        raise ValueError("Unequal determinants.")
    A=-(Splus-Sminus).det()
    if A<0 or 16*D-A/3<=0:
        raise ValueError("No finite real slope.")
    return s.cancel(A/(16*D-A/3))
def source_checks():
    # Recurrence for a nonlinear stationarity residual and a multiplier.
    a,b=s.symbols('a b')
    g=s.Matrix([a*a+b-2-t,a-b+t*t])
    z=s.Matrix([1,1])
    D=g.jacobian([a,b]).subs({a:1,b:1,t:0})
    for n in range(1,7):
        term=g.subs({a:z[0],b:z[1]}).applyfunc(lambda e:e.expand().coeff(t,n))
        z-=D.inv()*term*t**n
    for v in g.subs({a:z[0],b:z[1]}):
        chk(sum(v.expand().coeff(t,j)*t**j for j in range(7)))
    # The co-moving gradient/Hodge operations use the metric and volume.
    x,r=s.symbols('x r',real=True)
    n=1+t*x
    A=s.eye(4); A[0,0]=n; A[0,1]=r*t
    g=A.T*A; J=n
    chk(g.det()-J**2)
    chk(J.diff(t)-J*s.trace(g.inv()*g.diff(t))/2)
    chk(g.inv().diff(t)+g.inv()*g.diff(t)*g.inv())
    # A moving projected subspace. Differentiate independently by matrix inverse.
    D=s.Matrix([[5+t,1+t,0],[1+t,4-t,t],[0,t,3+t*t]])
    f=s.Matrix([1+2*t,t,1]);h=s.Matrix([t,-2,1-t])
    chi=s.Rational(3,4)
    H=D.row_join(h).col_join(h.T.row_join(s.zeros(1)))
    X=H.inv()*f.row_join(s.zeros(3,1)).col_join(s.Matrix([[0,-2*chi]]))
    U,W=X[:3,0],X[:3,1]; a0,b0=X[3,0],X[3,1]
    P,T,Z=[(u.T*D.inv()*v)[0] for u,v in [(f,f),(h,h),(f,h)]]
    Pc,B,G=P-Z**2/T,2*chi*Z/T,4*chi**2/T
    chk(a0-Z/T);chk(B+(f.T*W)[0]);chk(G-2*chi*b0);chk(Pc-(f.T*U)[0])
    m=f.diff(t)-a0*h.diff(t)
    chk(at(Pc.diff(t)-(2*m.T*U-U.T*D.diff(t)*U)[0]))
    chk(at(B.diff(t)-(U.T*D.diff(t)*W+b0*h.diff(t).T*U-m.T*W)[0]))
    chk(at(G.diff(t)-(W.T*D.diff(t)*W+2*b0*h.diff(t).T*W)[0]))
    # Half-jump of the Hessian of |g|^3/3, along g=(t,0).
    y=s.Symbol("y",real=True)
    Y=s.hessian((t*t+y*y)**s.Rational(3,2)/3,(t,y)).subs(y,0)
    chk(Y-s.diag(2,1)*s.Abs(t))
    # Extra null direction with compatible forcing: t^4/t^2 has no slope.
    chk(at(s.cancel(t**4/t**2).diff(t)))
    print("Stationary recurrence, moving geometry, projected rates and null mode verified")
def optical_checks():
    chi,F,B,G,P,b,g,p=s.symbols("chi F B G P b g p",positive=True)
    v=B+b*t; w=G+g*t
    M=s.Matrix([[P+p*t+v*v/w,2*chi*v/w],[2*chi*v/w,4*chi*chi/w]])
    chk(at(M.diff(t).det())+4*chi**2*(p*g+b*b)/G**2)
    m=2+t/3; variance=s.Rational(1,3)-t*t/9
    e=s.eye(2)
    for slope in (0,-1,1):
        # Prescribed optical laws from Eq. (37), synthetic consistency controls.
        H=[s.Matrix([[1,sign*m*slope],[sign*m*slope,1+(variance+m*m)*slope**2]]) for sign in (1,-1)]
        for J in (e,s.Matrix([[2,-1],[1,3]]),s.Matrix([[0,1],[1,0]])):
            plus,minus=[(J.T*h*J).applyfunc(s.expand) for h in H]
            chk(central_pair(at(plus),at(minus))-slope**2)
            even=(plus+minus)/2;odd=(plus-minus)/2
            chk(odd-(1+t/6)*at(odd));chk(even.diff(t,2))
            B0=at(odd);E0=at(even)
            r2=-(B0.det())/E0.det()
            chk((4-13*r2/3)*slope**2-r2)
            if slope:
                Proj=3*E0.inv()*even.diff(t)/r2
                chk(Proj**2-Proj);chk(Proj.trace()-1);chk(Proj.T*B0*Proj)
                chk((e-Proj).T*B0*(e-Proj))
        # Algebraic normalization by nine checks the inversions only.
        for sign,H0 in zip((1,-1),H):
            S=(H0/9).applyfunc(s.expand)
            for point in (-1,1):assert (e-S).det().subs(t,point)>0
            P=(2-S.trace()-2*sign*S[0,1])/4
            T=(2-S.trace()+2*sign*S[0,1])/4
            Z=(S[1,1]-S[0,0])/4
            G,B,Pc=[s.cancel(val) for val in (4/T,2*Z/T,P-Z*Z/T)]
            rho=s.cancel((B+2)/G)
            chk(rho-(T+Z)/2)
            chk(S[0,0]-1+Pc+G*rho*rho)
            chk(12*rho.diff(t)-slope/9)
            chk(Pc.diff(t)+2*rho*B.diff(t)-rho*rho*G.diff(t))
            chk(-4*Z.diff(t)+192*rho.diff(t)**2/S[0,0])
            gamma=-T.diff(t)/at(T)
            chk(s.cancel(G-at(G)/(1-gamma*t)))
            chk(s.cancel(B-at(B)-at(B.diff(t))*t/(1-gamma*t)))
            chk(s.cancel(Pc-at(Pc)-at(Pc.diff(t))*t+at(B.diff(t))**2*t*t/(at(G)*(1-gamma*t))))
            for n in range(2,7):
                chk(at(G.diff(t,n))-factorial(n)*at(G)*gamma**n)
                chk(at(B.diff(t,n))-factorial(n)*at(B.diff(t))*gamma**(n-1))
                chk(at(Pc.diff(t,n))+factorial(n)*at(B.diff(t))**2*gamma**(n-2)/at(G))
            chk(-S.diff(t).det()-16*(Pc.diff(t)*G.diff(t)+B.diff(t)**2)/G**2)
            chk(-4*Z.diff(t)+s.Rational(4,27)*slope**2)
    # Affine plane example with a flat response in the fixed preparation.
    assert central_pair(e,e)==0
    for bad in (s.diag(-1,1),s.diag(2,1),s.diag(100,s.Rational(1,100))):
        try: central_pair(e,bad)
        except ValueError:pass
        else:raise AssertionError("invalid pair accepted")
    print("Central candidates, signed tilt profiles, inverse rates to order six and rejection tests verified")
def ambiguity_check():
    # Independent optical probe with a relaxed material variable.
    z,x,lam=s.symbols("z x lam")
    w=s.zeros(6); w[:3,3:]=s.eye(3); w[3:,:3]=s.eye(3)
    f=s.Matrix(s.symbols("f0:6"));f0={j:0 for j in f}
    # The mixed term ensures a nonzero internal first optical response.
    first=(z-x)**2/2+z*f[0]+(f.T*f)[0]/2
    L=first-lam*(x+z*z)*(f.T*w*f)[0]/2
    chk((L-first).subs(f0));chk(s.Matrix([s.diff(L-first,k) for k in f]).subs(f0))
    def reduce(Y):
        exact=s.solve(s.diff(Y,z),z)[0]
        return (exact.subs(f0),s.Matrix([exact.diff(k).subs(f0) for k in f]),
                s.hessian(Y.subs(z,exact),tuple(f)).subs(f0))
    a,b,c=reduce(first);u,v,d=reduce(L)
    chk(a-u);chk(b-v);chk(-w.inv()*(d-c)-lam*(x+x*x)*s.eye(6))
    print("Equal unprobed and first-lift data with distinct relaxed quadratic traces verified")
def fixed(num,n=12):
    return f'{num//10**n}.{num%10**n:0{n}d}'
def enclose(a,b,square=False):
    k=10**12
    if square:return fixed(isqrt(a*k*k//1)),fixed(1+isqrt(b*k*k//1))
    return fixed(a*k//1),fixed(-((-b)*k//1))
def numeric():
    # Bounds on P from the N=256 program 54 solve.
    data={'plus':('0.02219704309','0.02219704371'),'minus':('0.02734000957','0.02734001030')}
    old=home.parent/'revision_330/mixed_compliance.csv'
    if old.is_file():
        with old.open() as fp:
            assert {row['phase_shape']:(row['lower'],row['upper']) for row in csv.DictReader(fp)
                    if row['N']=='256' and row['quantity']=='P'}==data
    chi=Q(3,4)
    rows=[]
    for name,vals in data.items():
        lo,hi=map(Q,vals)
        assert 0<lo<hi<chi
        ratio=lambda z:z/(2*chi-z)
        xi2=lambda z:ratio(z)**2/(4-13*ratio(z)**2/3)
        excess=lambda z:chi*ratio(z)/6
        assert 0<xi2(lo)<xi2(hi) and excess(lo)>0
        p=s.Symbol('p',positive=True)
        for sign in (1,-1):
            M=s.Rational(3,4)*s.eye(2)-p*s.Matrix([[1,sign],[sign,1]])/2
            q=s.Matrix([sign,-1])
            chk(M*q-s.Rational(3,4)*q)
            chk((s.Rational(3,4)-p/2)*(p/(s.Rational(3,2)-p))*(1+p/(s.Rational(3,2)-p))/6-
                s.Rational(3,4)*p/(s.Rational(3,2)-p)/6)
        rows.append((name,*enclose(xi2(lo),xi2(hi),True),*enclose(excess(lo),excess(hi)),'rejected'))
    rows.append(('held_unit','0','0','0','0','conditional_zero'))
    rows.append(('released','NA','NA','NA','NA','indefinite'))
    with (home/'identification_checks.csv').open('w',newline='') as fp:
        writer=csv.writer(fp,lineterminator='\n')
        writer.writerow(['control','central_abs_xi_lo','central_abs_xi_hi','excess_per_t_lo','excess_per_t_hi','status'])
        writer.writerows(rows)
    for row in rows:print(*row)
if __name__=='__main__':
    source_checks()
    optical_checks()
    ambiguity_check()
    numeric()
