"""Exact controls for Appendix Z, v3.26 of the polarization paper.

Requires SymPy. Run with assertions enabled. No sky angle or fitted parameter
enters. The Galerkin rows are finite-space checks, not continuum estimates.
"""
import csv
from itertools import product
from pathlib import Path
from functools import lru_cache
import sympy as s

if not __debug__:
    raise RuntimeError("Run without -O")
x, y, z, r = s.symbols("x y z r", real=True)
b, theta, xi, V = s.symbols("b theta xi V", real=True)
Y, A, chi, F0 = s.symbols("Y A chi F0", positive=True)
q = (1-x**2)**3

def mean(f):
    poly = s.Poly(s.expand(f), x)
    return s.expand(sum(a/(i+1) for (i,),a in poly.terms() if i%2==0))

# Wedge signs and densities at the two r-faces (evaluate the outward +r trace).
I = s.eye(3)
W = s.zeros(3).row_join(I).col_join(I.row_join(s.zeros(3)))
e1 = I[:,0]
flux = {}
for sign in (-1,1):
    u = F0*(sign*e1).col_join(e1)
    assert W*u == sign*u
    flux[sign] = A*chi*(W*u)[3]
    for tau in (-1,0,1):
        om4 = 1+x/2+s.Rational(tau,2)*q
        assert s.expand(om4*u.dot(W*u)/F0**2-sign*(2+x+tau*q))==0
assert flux[1]-flux[-1]==2*chi*F0*A
print("Reciprocal flux contrast / (chi Fstar A) =",s.cancel((flux[1]-flux[-1])/(chi*F0*A)))
# A matched magnetic increment has no normal source flux, a dual rescaling does.
for sign in (-1,1):
    delta_g = s.zeros(3,1).col_join(b*e1)
    delta_s = b*(sign*e1).col_join(e1)
    assert (W*delta_g)[3]==0 and (W*delta_s)[3]==sign*b
    assert 2*delta_s[0]==2*sign*b

# Mean-free electric increment at grounded ends, including a variable admittance check.
assert mean(q)==s.Rational(16,35)
assert all(s.diff(q,x,j).subs(x,k)==0 for k in [-1,1] for j in range(3))
def charge(sigma,tau):
    profile = 2+x+tau*q
    law = theta+xi*sigma*profile
    avg = mean(law)
    variance = mean(profile**2)-mean(profile)**2
    electric = V/2+b*(law-avg)
    D = s.expand(Y*(electric-law*b))
    H = Y*(b+law*electric)
    assert s.diff(D,x)==0 and s.simplify(2*mean(electric)-V)==0
    action = 2*A*Y*mean((electric**2-b**2)/2-law*electric*b)
    assert s.expand(s.diff(action,V)-A*D)==0
    assert s.expand(s.diff(action,b)+2*A*mean(H))==0
    corner = sum(i*j*action.subs({V:i*V,b:j*b}, simultaneous=True)
                 for i,j in product([-1,1],repeat=2))/(4*V*b)
    assert s.simplify(corner+Y*A*avg)==0
    invY = (1+x/4)/Y
    cap = A/(2*mean(invY))
    du = cap*(V-2*b*avg)/A
    assert s.simplify(2*mean(invY*du+law*b)-V)==0
    if tau:
        assert variance == s.Rational(81517,175175)
    else:
        assert variance == s.Rational(1,3)
    assert s.simplify(mean(H).subs(V,0)/(Y*b)-1-xi**2*variance)==0
    return (A*D).subs(V,0)

dq = {t:s.simplify(charge(1,t)-charge(-1,t)) for t in (-1,0,1)}
assert s.simplify(dq[0]+4*Y*A*b*xi)==0
assert s.simplify(dq[1]-dq[-1]+s.Rational(64,35)*Y*A*b*xi)==0
print("Normalized electrode difference for the Y fixture:", s.cancel(dq[0]/(Y*A*b)))
print("Normalized four-preparation difference:",s.cancel((dq[1]-dq[-1])/(Y*A*b)))
print("Common variance of the two modulated strengths:",s.Rational(81517,175175))

# Harmonic interpolation between opposite backgrounds, here for N=5.
N = 5
t = s.Symbol("t")
g = 1-2*s.integrate((t*(1-t))**N,(t,0,y))/s.integrate((t*(1-t))**N,(t,0,1))
primitive = s.integrate(g,y)
phi = s.expand_complex(primitive.subs(y,y+s.I*r)).as_real_imag()[1].expand()
assert s.expand(s.diff(phi,y,2)+s.diff(phi,r,2))==0
for point, sign in [(0,1),(1,-1)]:
    for comp,target in ((s.diff(phi,r),sign),(s.diff(phi,y),0)):
        for i in range(N+1):
            for j in range(N+1-i):
                assert s.diff(comp-target,y,i,r,j).subs({r:0,y:point})==0
print("Harmonic bridge: both complete curvature jets through order",N,"agree at the two marks.")

# Check the homogeneous polynomial identity for the curl symbol.
def curl(v):
    return s.Matrix([s.diff(v[2],y)-s.diff(v[1],z),s.diff(v[0],z)-s.diff(v[2],x),
                     s.diff(v[1],x)-s.diff(v[0],y)])
X = s.Matrix([x,y,z])
count=0
for m in range(1,6):
    for i in range(m):
        for j in range(m-i):
            for k in range(3):
                w = X.cross(I[:,k]*x**i*y**j*z**(m-1-i-j))
                assert (X.cross(curl(w))+(m+1)*w).applyfunc(s.expand)==s.zeros(3,1)
                count+=1
print("Curl symbol controls:",count)
# Transverse self-dual profile, grounded weakly driven box.
u = (z+(x*x-y*y)/2)/s.sqrt(2)
G = s.Matrix([u.diff(v) for v in (x,y,z)])
assert sum(u.diff(v,2) for v in (x,y,z))==0
p = s.expand(2*G.dot(G))
assert p==1+x*x+y*y
a = x*x-s.Rational(1,3)
psi = y*(1-y*y)*(1-x*x)*a
wx,wy = s.diff(psi,y),-s.diff(psi,x)
assert s.diff(wx,x)+s.diff(wy,y)==0
assert all(wx.subs(x,v)==0 and wy.subs(y,v)==0 for v in [-1,1])
assert mean(a)==0 and s.diff(p-a,x)==0
def area_mean(f):
    return mean(mean(f).subs(y,x))
num=area_mean(p*a*wx)
den=area_mean(wx**2+wy**2)
c2=s.cancel(num**2/den)
assert (num,den,c2)==(-s.Rational(32,2835),s.Rational(5632,99225),s.Rational(2,891))
print("Normalized pairing, norm squared, squared bound coefficient:",num,den,c2)

# Exact Galerkin static solution. A magnetic stream function fixes normal traces.
# Electric gradients vanish tangentially on the end plates.
@lru_cache(None)
def integral(i,j):
    return s.Rational(1,(i+1)*(j+1)) if i%2==j%2==0 else 0
def poly(expr):
    return s.Poly(expr,x,y).as_dict()
def dot(v,w):
    return sum(a*b0*integral(i+k,j+l) for v0,w0 in zip(v,w)
               for (i,j),a in v0.items() for (k,l),b0 in w0.items())
def mat(V1,V2):
    return s.Matrix([[dot(v,w) for w in V2] for v in V1])
def vec(a,b0):
    return poly(a),poly(b0)
def model(n):
    es,vs,pvs=[],[],[]
    for i,j in product(range(n),repeat=2):
        t0=(1-x**2)*x**(2*i)*y**(2*j)
        U=x*t0
        T=y*(1-y**2)*t0
        es.append(vec(s.diff(U,x),s.diff(U,y)))
        vs.append(vec(s.diff(T,y),-s.diff(T,x)))
        pvs.append(vec(p*s.diff(T,y),-p*s.diff(T,x)))
    R,T,M=mat(es,es),mat(vs,vs),mat(es,pvs)
    g=mat(es,[vec(p,0)])
    d=mat(vs,[vec(p,0)])
    assert mat(es,vs).is_zero_matrix and R.is_positive_definite and T.is_positive_definite
    H=R.inv()
    assert (g.T*H*g)[0]==s.Rational(4,45)
    assert (M.T*H*g)[0]==s.Rational(16,675)
    for coupling in [-1,0,1]:
        z0=s.Integer(coupling)
        v=-(T+z0**2*M.T*H*M).inv()*(z0**2*M.T*H*g)
        u=z0*H*(g+M*v)
        assert T*v+z0*M.T*u==s.zeros(n*n,1)
        assert R*u-z0*(g+M*v)==s.zeros(n*n,1)
        norm2 = (v.T*T*v)[0]
        bound2=c2*z0**4/(1+z0**2)**2
        assert norm2>=bound2
        avg=area_mean(p)+(d.T*v)[0]
        yield (n,n*n,coupling,float(s.sqrt(norm2)),float(s.sqrt(bound2)),float(-2*z0*avg))

rows = [r0 for n in (2,3,4) for r0 in model(n)]
for row in rows:
    print("Finite control:",row)
with Path(__file__).with_name("signed_flux.csv").open("w",newline="",encoding="utf-8") as out:
    csvout=csv.writer(out,lineterminator="\n")
    csvout.writerow(["level","modes_per_field","trial_xi","relative_B_change","lower_bound","volume_flux_contrast_over_YbA"])
    csvout.writerows(rows)
