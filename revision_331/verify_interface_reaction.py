"""Appendix AE. Python 3.12 and SymPy 1.14. No fitted inputs.
Run with assertions enabled. Writes interface_reaction.csv beside this script.
Uses the printed AD enclosures, with a tighter check when program 54 data exist.
"""
from pathlib import Path
from fractions import Fraction as Q
from math import isqrt
import csv
import sympy as s
if not __debug__:
    raise RuntimeError("Enable assertions.")
home=Path(__file__).resolve().parent
def check(v):
    if isinstance(v,s.MatrixBase):
        for entry in v: check(entry)
    else:
        assert s.simplify(v)==0,v

v,x,t,L=s.symbols("v x t L",real=True)
F,c,G,k,B,P,e=s.symbols('F c G k B P e',positive=True)
C=4*c*F**2
# Coordinate exponents for an arbitrary diagonal coframe path in the collar
a=s.symbols("a0:4",real=True)
xv=(x+2)*s.exp(4*a[1]*v/3)-2
check(1+xv/2-(1+x/2)*s.exp(4*a[1]*v/3))
for ai in a:
    check(s.exp(-a[1]*v/3)*s.exp((ai+a[1]/3)*v)-s.exp(ai*v))
r=s.Rational
for A in [(0,1,-r(1,2),-r(1,2)),(1,0,-r(1,2),-r(1,2)),(r(1,2),)*2+(-r(1,2),)*2]:
    assert sum(A)==0 and sum(A[:2])==1
    W=c*F**2*(s.exp(-2*v)+s.exp(2*v))/2
    check(W.diff(v,2).subs(v,0)-C)
# Gradient, area and dilation derivatives
z,p,d=s.symbols('z p d',positive=True)
N=z*z+2*p*v+2*d*v*v
q=s.sqrt(N)
M=s.Function('M')
check(M(q).diff(v,2).subs(v,0)-
      (2*d*M(z).diff(z)/z+(M(z).diff(z,2)-M(z).diff(z)/z)*p*p/(z*z)))
check(q.diff(v,2).subs({v:0,z:1})-(2*d-p*p))
J=s.exp(4*v)*M(z*s.exp(-v))
check((J.diff(v,2)-4*J.diff(v)).subs(v,0)-
      (z*z*M(z).diff(z,2)-3*z*M(z).diff(z)))
for exponent,cost in [(0,0),(2,-4),(3,-3),(4,0)]:
    A=s.exp(exponent*v)
    check((A.diff(v,2)-4*A.diff(v)).subs(v,0)-cost)
u=s.symbols('u',positive=True)
check(s.diff(4*u/(1+u*u)**2,u)-4*(1-3*u*u)/(1+u*u)**3)
assert Q(45,100)<Q(16,27)
# Exact work after eliminating ker h. Test a generic two-dimensional complement.
a1,a2,d1,d2,l1,l2=s.symbols("a1 a2 d1 d2 l1 l2",positive=True)
H=s.diag(d1,d2)
l=s.Matrix([l1,l2]); f=s.Matrix([a1,a2])
m=(l.T*H.inv()*f)[0]
D=s.Matrix([[C+k+(l.T*H.inv()*l)[0],l1,l2],[l1,d1,0],[l2,0,d2]])
R=D.inv()
f3=s.Matrix([0,a1,a2]); h3=s.Matrix([-2*c,0,0])
check((f3.T*R*h3)[0]-2*c*m/(C+k))
check((f3.T*R*f3)[0]-(f.T*H.inv()*f)[0]-m*m/(C+k))
check((h3.T*R*h3)[0]-4*c*c/(C+k))
S=c*s.eye(2)-2*F**2*s.Matrix([[P+B*B/(C+k),2*c*B/(C+k)],[2*c*B/(C+k),4*c*c/(C+k)]])
check(S[1,1]-c*(k-C)/(k+C))
check(S.det()-c*((k-C)*(c-2*F**2*P)-2*F**2*B**2)/(C+k))
b1,g1=s.symbols("b1 g1",real=True)
check(s.diff((B+t*b1)/(G+t*g1),t).subs(t,0)-(G*b1-B*g1)/G**2)
delta,odd=s.symbols('delta odd', positive=True)
react=-4*F*odd**2/(3*e)
ks=-(delta**2+odd**2/3)/e
check(3*react/(4*F*ks-react)-odd**2/delta**2)
# Opposite sign boundary helicities and cap geometry
for sign in (-1,1):
    form=s.diag(sign*F*(1+t*x),F)
    check(2*form.det()-2*sign*F**2*(1+t*x))
    check(s.integrate(form.det(),(x,-1,1))/2-sign*F**2)
A0,A1=s.symbols('A0 A1',real=True)
area=r(3,2)*(A0+t*A1)-2*A0/(L*s.sqrt(1+L*L*t*t/4))
check(area.subs({t:0,L:r(4,3)}))
check(area.diff(t,2).subs(t,0)-L*A0/2)
# Solve for the constraint force in the extended AD system. The multiplier
# multiplies the uniform strain, and w=0 is a row of the stationary equations.
cross,uu,vv=s.symbols('Q uu vv',real=True)
sq=s.sqrt(2)
det=uu*vv-cross**2/2
K=s.Matrix([[uu,cross/sq,0,0],[cross/sq,vv,t/2,0],[0,t/2,r(3,2),1],[0,0,1,0]])
rhs=s.Matrix([-r(4,9),0,0,0])
sol=K.inv()*rhs
check(sol[2])
check(sol[3].diff(t).subs(t,0)+sq*cross/(9*det))
check(sol[1]-2*sq*cross/(9*det))
check(K[:3,:3].det().subs(t,0)-r(3,2)*det)
print("Embedding, volume, surface, scalar gradient and dilation identities verified")
print("Shear reduction, positivity threshold, reaction and constraint force verified")
print("Helicity signs and tilted face balance verified")
# Program 54 bounds (readable without external data). Three intervals per shape.
bounds={'plus':[('-0.00347764124','-0.00347762489'),('1.94794101997','1.94794104866'),('0.02219704309','0.02219704371')],
        'minus':[('0.00347762896','0.00347763717'),('1.58151118046','1.58151120216'),('0.02734000957','0.02734001030')]}
old=home.parent/'revision_330/mixed_compliance.csv'
if old.is_file():
    with old.open() as fp:
        rows={(row['phase_shape'],row['quantity']):(row['lower'],row['upper'])
              for row in csv.DictReader(fp) if row['N']=='256'}
    for name,lst in bounds.items():
        assert [rows[name,key] for key in ('cross','detD','P')]==lst
scale=10**30
m0=isqrt(2*scale**2)
roots=(Q(m0,scale),Q(m0+1,scale))
def fmt(a,b):
    h=10**12
    def out(i): return ('-' if i<0 else '')+f'{abs(i)//h}.{abs(i)%h:012d}'
    return out(a*h//1),out(-((-b)*h//1))
data=[]
for name,lst in bounds.items():
    xy,detI,Pi=[[Q(s0) for s0 in pair] for pair in lst]
    assert detI[0]>0 and Pi[-1]<Q(3,4)
    vals=[-a*b/(9*d0) for a in roots for b in xy for d0 in detI]
    targets=[-a*b*b/(24*(Q(3,4)-b/2)) for a in roots for b in Pi]
    assert min(vals)>max(targets) or max(vals)<min(targets)
    for label,I in [('support',vals),('optical_requirement',targets),('released',[Q(0)])]:
        data.append((name,label,*fmt(min(I),max(I))))
        print(*data[-1])
assert Q(4)*Q(3,4)*Q(1,2)==Q(3,2)
print("Released opposite stiffness = -3/4. Required relaxed restoring stiffness > 3/2.")
with (home/'interface_reaction.csv').open('w',newline='') as fp:
    writer=csv.writer(fp,lineterminator='\n')
    writer.writerow(['phase_shape','reaction','lower','upper'])
    writer.writerows(data)
