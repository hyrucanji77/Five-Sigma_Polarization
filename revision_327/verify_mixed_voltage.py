"""Appendix AA. Run without -O, using Python 3.12 and SymPy 1.14.
All arithmetic is exact through the assertions. No fit or data input.
The rows are finite polynomial controls, not continuum or sky estimates.
"""
import csv
from pathlib import Path
from itertools import product
import sympy as s
if not __debug__:
    raise RuntimeError("Run with assertions enabled")
x,y,r=s.symbols("x y r",real=True)
t,xi,a,b,V,th,F=s.symbols("t xi a b V theta F", real=True)
Y,L,A=s.symbols("Y L A", positive=True)
def zero(z):
    assert s.cancel(s.expand(z))==0,z
def mean(f):
    return sum(c/(i+1) for (i,),c in s.Poly(s.expand(f),x).terms() if i%2==0)
def avg(f):
    return sum(c/((i+1)*(j+1)) for (i,j),c in s.Poly(s.expand(f),x,y).terms() if i%2==0 and j%2==0)
# Differential of sqrt(det G) times the Gram matrix of dr^dx and dy^dz.
hh=s.symbols("h0:10")
H=s.zeros(4)
i=0
for j in range(4):
    for k in range(j,4):
        H[j,k]=H[k,j]=hh[i]; i+=1
U=s.eye(4)+t*H # inverse metric, unit background after conformal cancellation
def pair(i,j,k,l):
    return U[i,k]*U[j,l]-U[i,l]*U[j,k]
def gram(i,j,k,l):
    p=pair(i,j,k,l)
    return p.diff(t).subs(t,0)-H.trace()*p.subs(t,0)/2
h=gram(0,1,0,1)
zero(h+gram(2,3,2,3))
zero(gram(0,1,2,3))
zero(2*h-H[0,0]-H[1,1]+H[2,2]+H[3,3])
# The mixed source compliance with and without a constrained material mode.
fvec=s.Matrix([2,1,-1]); hvec=s.Matrix([1,2,3])
D=s.Matrix([[5,1,-1],[1,4,2],[-1,2,7]])
con=s.Matrix([[1,-1,1]])
Z=s.Matrix.hstack(*con.nullspace())
assert D.is_positive_definite
K=D.row_join(con.T).col_join(con.row_join(s.zeros(1)))
for R in (D.inv(),K.inv()[:3,:3]):
    if R!=D.inv():
        assert R==Z*(Z.T*D*Z).inv()*Z.T
    for sig in (-1,1):
        J=s.Matrix.hstack(sig*F*(fvec+hvec),F*(fvec-hvec))
        val=-(J.T*R*J)[0,1]
        zero(val+sig*F**2*((fvec.T*R*fvec)[0]-(hvec.T*R*hvec)[0]))
print("Reciprocal metric differential and constrained mixed source response: passed")
# Control-dependent re-embeddings of the same finite tangent chart.
M=s.Matrix([[2,-1],[-1,-3]])
C=s.Matrix([[1,0],[2,1],[-1,3]])
W=s.Matrix([[2,1],[-3,2],[1,-1]])
T=s.eye(2).row_join(s.zeros(2,3)).col_join(W.row_join(s.eye(3)))
B=M.row_join(C.T).col_join(C.row_join(D))
def reduced(U):
    return U[:2,:2]-U[:2,2:]*U[2:,2:].inv()*U[2:,:2]
assert reduced(T.T*B*T)==reduced(B)
print("Change of interior lift leaves both terminal derivatives invariant")
# Variable admittance. Exact layered solve and transverse optimum.
for ys,ts in [([1,2,4],[2,-1,3]),([3,3,3],[-2,1,4]),([2,1,3,2],[1,-3,2,0])]:
    ys=list(map(s.Integer,ys));ts=list(map(s.Integer,ts));n=len(ys)
    mu=sum(ts)/n; c=n/sum(1/v for v in ys)
    g=[c/v for v in ys]
    zero(sum(g)/n-1)
    d=c*(a-b*mu)
    es=[d/v+b*w for v,w in zip(ys,ts)]
    zero(sum(es)/n-a)
    J=sum(v*((E**2-b**2)/2-w*b*E) for v,w,E in zip(ys,ts,es))/n
    zero(J.diff(a,b)+c*mu)
    zero(J.diff(a,2)-c)
    zero(J.diff(b,2)-c*mu**2+sum(v*(1+w*w) for v,w in zip(ys,ts))/n)
    zero(sum(v*z*z for v,z in zip(ys,g))/n-c)
    zero(sum(v*z*w for v,z,w in zip(ys,g,ts))/n-c*mu)
    e=[s.Integer(2*i+1-n)/n for i in range(n)]
    zero(sum(v*((z+u)**2-u**2) for v,z,u in zip(ys,g,e))/n-c)
print("Longitudinal Hessian and transverse optimum: 3 layered controls passed")
# Derivatives of the stationary action, stored energy and its first moment.
lams={};moms={}
for sig in [-1,1]:
    theta=th+sig*xi*(2+x)
    E=V/L+b*(theta-mean(theta))
    J=Y*L*A*mean((E**2-b**2)/2-theta*E*b)
    lams[sig]=J.diff(V,b)
    zero(J.diff(V,2)-A*Y/L)
    zero(J.diff(b,2)+A*L*Y*(1+xi**2/3))
    u=Y*(E**2+b**2)/2
    zero(mean(u).diff(V,b))
    moms[sig]=A*L*mean(x*u).diff(V,b)
    zero(moms[sig]-sig*Y*A*xi/3)
    # General lapse 1+t x at fixed Y, theta and coordinate V,b.
    N=1+t*x
    Q=A*Y*(V/L-b*mean(N*theta))/mean(N)
    zero(Q.diff(t,b).subs(t,0)+moms[sig])
zero(lams[1]-lams[-1]+4*Y*A*xi)
zero(lams[1]-lams[-1]+6*(moms[1]-moms[-1]))
print("Flux contrast / (Y A) =",s.cancel((lams[1]-lams[-1])/(Y*A)))
print("Mixed stored energy = 0. Moment contrast / (Y A) =",s.cancel((moms[1]-moms[-1])/(Y*A)))
# Exact trace-free comparison on x,y controls and the transverse witness.
psi=(1-x**2)*(1-y**2)
w=(psi.diff(y),-psi.diff(x))
zero(avg(x*w[1])-s.Rational(4,9))
zero(avg(w[0]**2+w[1]**2)-s.Rational(64,45))
c2=s.cancel(avg(x*w[1])**2/avg(w[0]**2+w[1]**2))
assert c2==s.Rational(5,36)
print("Witness quotient =",c2)
# Polynomial Galerkin check on y-electrodes. No numerical quadrature.
def vector(u,v):
    return tuple(s.Poly(z,x,y).as_dict() for z in (u,v))
def prod(u,v):
    return sum(c*d/((i+k+1)*(j+l+1)) for ui,vi in zip(u,v)
               for (i,j),c in ui.items() for (k,l),d in vi.items()
               if (i+k)%2==0 and (j+l)%2==0)
def mat(U,W):
    return s.Matrix([[prod(u,v) for v in W] for u in U])
def check(n):
    es=[];vs=[];xvs=[]
    for i,j in product(range(n),repeat=2):
        p=x**(2*i)*y**(2*j)*(1-y**2)
        potential=p*y
        stream=(1-x**2)*p
        v=(stream.diff(y),-stream.diff(x))
        es.append(vector(potential.diff(x),potential.diff(y)))
        vs.append(vector(*v));xvs.append(vector(x*v[0],x*v[1]))
    R=mat(es,es);T=mat(vs,vs);M=mat(es,xvs);k=mat(vs,[vector(0,x)])
    assert R.is_positive_definite and T.is_positive_definite
    assert mat(es,vs).is_zero_matrix and mat(es,[vector(0,x)]).is_zero_matrix
    assert mat(vs,[vector(0,1)]).is_zero_matrix
    Rinv=R.inv()
    for u in (s.Rational(0),s.Rational(1,2),s.Integer(1),s.Integer(12)):
        v=-u*(T+u**2*M.T*Rinv*M).inv()*k
        e=u*Rinv*M*v
        assert R*e==u*M*v and T*v==-u*(k+M.T*e)
        eta=-u*(k.T*v)[0]
        zero(eta-(v.T*T*v+e.T*R*e)[0])
        lower=c2*u**2/(1+u**2)
        assert lower<=eta<=u**2/3
        # Both orientations, opposite material signs and arbitrary held intercept.
        for sign,offset in product((-1,1),[s.Rational(0),s.Rational(-1,3)]):
            sig=1 if offset<=0 else -1
            gap=2*sig*u-offset
            tracecost=eta if sign==1 else u**2/3
            assert abs(gap)+tracecost/2 >=2*u+lower/2
        yield n,n*n,str(u),float(eta),float(lower),float(2*u+lower/2)
rows=[row for n in (1,2,3,4) for row in check(n)]
for row in rows: print("Finite check:",row)
with Path(__file__).with_name("mixed_voltage.csv").open("w",encoding="utf-8",newline="") as fp:
    out=csv.writer(fp,lineterminator="\n")
    out.writerow(["order","modes_per_field","trial_abs_xi","eta_galerkin","eta_lower_bound","minimum_wrong_sign_bound"])
    out.writerows(rows)
