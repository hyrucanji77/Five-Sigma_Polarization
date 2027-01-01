"""Appendix AB of What Does a Five-Sigma Polarization Rotation Identify?
Python 3.12, SymPy 1.14. No measurements, fitted parameters or downloads.
The transverse bounds use rational arithmetic with directed decimal rounding.
"""
from itertools import product
from pathlib import Path
import csv
import sympy as sp
if not __debug__:
    raise RuntimeError("Run this check with assertions enabled.")
x,y,s,t,u=sp.symbols("x y s t u",real=True)
xi,th,V,b,a=sp.symbols("xi theta V b a",real=True)
Y,L,A,F,chi=sp.symbols("Y L A F chi",positive=True)
def zero(expr):
    assert sp.cancel(expr)==0,expr
def mean(expr):
    return sum(v/(i+1) for (i,),v in sp.Poly(expr,x).terms() if i%2==0)

# Tilt of the collar, row order (r,x) and column order (s,x).
N=1+t*x
J=sp.Matrix([[N,s*t],[0,1]])
G=J.T*J
zero(G.det()-N**2)
shift=G[0,1]/G[1,1]
normal2=G[0,0]-shift**2*G[1,1]
zero(normal2*G[1,1]-N**2)
zero(mean(N)-1)
zero(mean(N*x)-t/3)
phi=x+t*(x**2-1)/2
zero(phi.diff(x)-N)
zero(mean(N*phi))
zero(mean(N*phi**2)-sp.Rational(1,3))
# A second homogeneous clock calibrated at the mark, spatial gradient of normal speed.
dl=-1/(4*(2+x))
zero((t+N*dl)/dl-(1-t*(8+3*x)))
print("Tilt, mean lapse, transported profile, clock sensitivity: exact")

# Optical terminal Hessians from integrating the unreduced action.
M={}
Ks={}
for sign in [-1,1]:
    theta=th+sign*xi*(2+x)
    mu=mean(N*theta)
    e=a+b*(theta-mu)  # electric field in lapse units, a=V/L
    zero(mean(N*e)-a)
    Jopt=Y*mean(N*((e**2-b*b)/2-theta*e*b))
    K=sp.hessian(Jopt,(a,b)).applyfunc(sp.expand)
    Ks[sign]=K
    zero(K[0,0]-Y)
    zero(K[0,1]+Y*(th+sign*xi*(2+t/3)))
    zero(K[1,1]+Y*(1+xi**2*(sp.Rational(1,3)-t**2/9)))
    M[sign]=-A*K[0,1].diff(t)
    zero(M[sign]-A*Y*sign*xi/3)
    zero(K[1,1].diff(t,2)-2*(M[sign]/A)**2/Y)
    for degree in (1,2):
        zero(mean(N*theta.subs(x,phi)**degree)-mean(theta**degree))
    moment=Y*A*mean(x*((e**2+b**2)/2).diff(a,b).subs(t,0))
    zero(moment-M[sign])
    # The determinant of any clamped/released difference at three lapse settings.
    Yc,tc,xc=sp.symbols("Yc tc xc",real=True)
    Kc=K.subs({Y:Yc,th:tc,xi:xc})
    d=(K-Kc).det()
    zero(d+d.subs(t,-t)-2*d.subs(t,0)+2*t*t*Y*Yc*(xi-xc)**2/9)
zero(M[1]-M[-1]-2*Y*A*xi/3)
print("Signed moment contrast / (YA) =",sp.cancel((M[1]-M[-1])/(Y*A)))
print("At trial xi = -1, 0, +1:",[sp.cancel((M[1]-M[-1])/(Y*A)).subs(xi,k) for k in (-1,0,1)])
print("Three-lapse determinant and magnetic curvature identities: exact")

# General layered admittances. Entries W,U,T stand for <N/Y>, <N theta>, <NY(1+theta^2)>.
def terminal(w,m,j):
    return sp.Matrix([[1/w,-m/w],[-m/w,m*m/w-j]])
W,U,T,w0,m0,j0=sp.symbols("W U T w0 m0 j0")
D=(terminal(W,U,T)-terminal(w0,m0,j0)).det()
zero(-D*W*w0-(U-m0)**2+(W-w0)*(T-j0))
p,q,f,g=sp.symbols("p q f g",positive=True)
zero((f-g)**2-(1/p-1/q)*(p*(1+f*f)-q*(1+g*g))-((p-q)**2+(p*f-q*g)**2)/(p*q))
for ys,ts in [([1,3,4],[2,-1,3]),([4,1,2],[-1,3,0]),([1,1,1],[0,1,2])]:
    def layeravg(vals):
        return sum((1+t*h+u*j)*v for h,j,v in zip((-1,0,1),(1,-2,2),vals))/3
    K=terminal(layeravg([sp.Rational(1,z) for z in ys]),layeravg(ts),
               layeravg([z*(1+v*v) for z,v in zip(ys,ts)]))
    base={t:0,u:0}
    qt=K[:,0].diff(t).subs(base); qu=K[:,0].diff(u).subs(base)
    assert K.diff(t,u).subs(base)==(qt*qu.T+qu*qt.T)/K[0,0].subs(base)
print("Variable-admittance determinant, pointwise sum of squares and mixed lapse derivatives: exact")

# Fixed and shear-relaxed source check at the stationary mark, with v the shear.
v=sp.symbols("v",real=True)
for sig in [-1,1]:
    R=chi*mean(N)*((sig*F+a)**2*sp.exp(-2*v)+(F+b)**2*sp.exp(2*v))/2
    base={v:0,a:0,b:0}
    zero(R.diff(v).subs(base))
    zero(R.diff(v,2).subs(base)-4*chi*F**2)
    zero(R.diff(a,b))
    mix=(R.diff(a,b)-R.diff(a,v)*R.diff(v,b)/R.diff(v,2)).subs(base)
    zero(mix-sig*chi)
    zero(mix.diff(t))
print("Shear-relaxed reciprocal contrast / chi = 2, its signed lapse moment = 0")
# An inverse-Hessian derivative including scalar and shear mixing.
H=sp.Matrix([[3+t,1+t],[1+t,4-2*t]])
f0=sp.Matrix([2-t,1+3*t]);g0=sp.Matrix([t,1-t])
def der(vec):
    z=H.inv()*vec
    return (2*vec.diff(t).T*z-z.T*H.diff(t)*z)[0]
zero(((f0+g0).T*H.inv()*(f0-g0))[0].diff(t)-der(f0)+der(g0))
print("Differentiated constrained compliance contractions: exact")

# Continuous variational enclosures on the square via polynomial trial pairs.
def vec(u,v):
    return tuple(sp.Poly(r,x,y).as_dict() for r in (u,v))
def grad(r):
    return vec(r.diff(x),r.diff(y))
def stream(r):
    return vec(r.diff(y),-r.diff(x))
def mulx(u):
    return tuple({(i+1,j):c for (i,j),c in component.items()} for component in u)
def dot(a,b):
    return sum(c*d/((i+k+1)*(j+l+1)) for ai,bi in zip(a,b)
               for (i,j),c in ai.items() for (k,l),d in bi.items()
               if (i+k)%2==0 and (j+l)%2==0)
def mat(P,Q):
    return sp.Matrix([[dot(a,b) for b in Q] for a in P])
def enclosure(n):
    E,B,J,G=[],[],[vec(0,1)],[]
    for i,j in product(range(n),repeat=2):
        r=x**(2*i)*y**(2*j)
        E.append(grad(y*(1-y*y)*r))
        B.append(stream((1-x*x)*(1-y*y)*r))
        J.append(stream(x*(1-x*x)*r))
        G.append(grad(x*y*r))
    assert mat(E,J).is_zero_matrix and mat(B,G).is_zero_matrix
    X=[mulx(z) for z in B]
    U=[vec(0,x)]+[mulx(z) for z in E]
    P=mat(J,X);Q=mat(G,U)
    Rp=mat(X,X)-P.T*mat(J,J).inv()*P
    Rq=mat(U,U)-Q.T*mat(G,G).inv()*Q
    Rt=mat(B,B);Re=mat(E,E)
    z=mat(B,[U[0]])
    for m in (sp.Rational(1,2),sp.Integer(1),sp.Integer(12)):
        lo=m**2*(z.T*(Rt+m*m*Rp).inv()*z)[0]
        hi=m**2*Rq[0,0]-m**4*(Rq[0,1:]*(Re+m*m*Rq[1:,1:]).inv()*Rq[1:,0])[0]
        assert 0 < lo <= hi <= m**2/3
        yield m,lo,hi
def decimal(v,up=False):
    val=int((sp.ceiling if up else sp.floor)(10**9*v))
    return f"{val//10**9}.{val%10**9:09d}"
rows=[]
old={}
for n in [1,2,3,4,5,6]:
    for m,lo,hi in enclosure(n):
        if m in old:
            assert old[m][0]<=lo<=hi<=old[m][1]
        old[m]=(lo,hi)
        row=[n,str(m),decimal(lo),decimal(hi,True),decimal(2*lo/m),decimal(2*hi/m,True)]
        rows.append(row)
        print("Enclosure:",*row)
with Path(__file__).with_name("lapse_moment.csv").open("w",encoding="utf-8",newline="") as fp:
    out=csv.writer(fp,lineterminator="\n")
    out.writerow(["order","trial_abs_xi","eta_lower","eta_upper","abs_transverse_contrast_over_YA_lower","abs_transverse_contrast_over_YA_upper"])
    out.writerows(rows)
