"""Appendix AC. Python 3.12 and SymPy 1.14. No data downloads or fitted inputs.
All interval arithmetic uses integers or Fractions. Run with assertions enabled.
"""
import csv
from pathlib import Path
import sympy as sp
if not __debug__:
    raise RuntimeError("Please enable assertions.")
t,x=sp.symbols("t x",real=True)
q,h=sp.symbols("xi intercept",real=True)
Y=sp.Symbol("Y",positive=True)
def check(a):
    if isinstance(a,sp.MatrixBase):
        for b in a: check(b)
    else: assert sp.cancel(a)==0,a
def mean(f):
    return sum(v/(i+1) for (i,),v in sp.Poly(f,x).terms() if i%2==0)
def H(sign):
    p=h+sign*q*(2+x)
    N=1+t*x
    return sp.Matrix([[mean(N/Y),mean(N*p)],[mean(N*p),mean(N*Y*(1+p*p))]])
def grounded(B):
    return B[0,1]**2/B[0,0]-B[1,1]
for sign in (-1,1):
    B=H(sign)
    check(B.det()-1-q*q*(sp.Rational(1,3)-t*t/9))
    check(B.diff(t).det()+q*q/9)
    k=grounded(B)
    check(k+Y*(1+q*q*(sp.Rational(1,3)-t*t/9)))
    check(k.diff(t,2)+k.subs(t,0)*2*q*q/(9+3*q*q))
    check((k+k.subs(t,-t)-2*k.subs(t,0))/(2*t*t)+k.subs(t,0)*q*q/(9+3*q*q))
print("Voltage, displacement, determinants and normalized optical curvature: exact")
W,U,T,W1,U1,T1,W2,U2,T2=sp.symbols("W U T W1 U1 T1 W2 U2 T2")
B0=sp.Matrix([[W,U],[U,T]])
B1=sp.Matrix([[W1,U1],[U1,T1]])
B2=sp.Matrix([[W2,U2],[U2,T2]])
v=sp.Matrix([-U/W,1])
check(grounded(B0+t*B1+t*t*B2/2).diff(t,2).subs(t,0)
      +(v.T*B2*v)[0]-2*(U1-W1*U/W)**2/W)
# Check the second derivative before and after the constrained stationary solve.
D=sp.Matrix([[4+t+t*t,1+t],[1+t,3-t+2*t*t]])
C=sp.Matrix([[1-t,t*t],[t+2*t*t,1+2*t]])
A=sp.Matrix([[3+t,2*t],[2*t,2-t*t]])
X=D.inv()*C
F=C.diff(t)-D.diff(t)*X
S=A-C.T*X
check((S.diff(t,2)-A.diff(t,2)+C.diff(t,2).T*X+X.T*C.diff(t,2)
       -X.T*D.diff(t,2)*X+2*F.T*D.inv()*F).subs(t,0))
p,r,l=sp.symbols("P T0 L")
for sign in (-1,1):
    R=sp.Matrix([[p,l],[l,r]])
    J=sp.Matrix([[sign,1],[sign,-1]])
    Q=J.T*R*J
    check(Q-sp.Matrix([[p+r+2*l,sign*(p-r)],[sign*(p-r),p+r-2*l]]))
    check(Q.det()-4*(p*r-l*l))
print("Material Hessian, both loads and all stationary curvature terms: exact")
# Recover oriented slopes after non-diagonal changes of coordinates and scale.
rows=[]
for val in (-3,-1,0,sp.Rational(1,2),1,12):
    for eps in (1,-1):
        R=sp.Matrix([[2*eps,-7],[3*eps,4]])
        def source(s):
            return 5*R.T*H(s).subs({q:val,Y:sp.Rational(3,5),h:-2})*R
        E=(source(1)+source(-1))/2
        O=(source(1)-source(-1))/2
        G=E.diff(t)
        P=E.subs(t,0)-13*G/4
        B=O.subs(t,0)
        check(O-(1+t/6)*B)
        S0=source(1).subs(t,0)
        nu=-source(1).diff(t).det()/S0.det()
        check(9*nu/(1-3*nu)-val**2)
        assert P.is_positive_definite and G.is_positive_semidefinite
        M=P.inv()*B;L=P.inv()*G
        check(G.det());check(M.trace());check((M*L).trace())
        check((M*M).trace()-6*L.trace());check(3*L.trace()/4-val**2)
        J=(B*P.inv()*G-G*P.inv()*B)[0,1]/sp.sqrt(P.det())
        check(J-eps*sp.Rational(8,3)*val**3)
        rows.append(["oriented",str(val),eps,str(nu),str(J),str(sp.sign(J)*eps*sp.sqrt(3*L.trace()/4))])
print("Two-sign reconstruction: exact for 12 trials including both orientations")
# Source controls with the magnetic line preserved. Test a nonzero intercept.
a,b,c,chi,F=sp.symbols("a b c chi F",positive=True)
j=sp.Matrix([[a,c],[0,b]])
A=a*a/Y
u0=a*c/Y+a*b*h
u1=a*b*q
g=sp.Rational(1,3)-t**2/9
Ks=[]
Zs=[]
for sign in (-1,1):
    S=j.T*H(sign)*j
    check(S[0,0]-A)
    check(S[0,1]-u0-sign*u1*(2+t/3))
    check(S.det()-(a*b)**2-u1**2*g)
    K=grounded(S)
    Ks.append(K)
    Zs.append((S[1,1]-S[0,0])/(4*F**2))
    ck=sp.Matrix([[sign,1],[sign,-1]])
    gram=ck.inv().T*(chi*sp.eye(2)-S)*ck.inv()/F**2
    check(gram[0,1]-Zs[-1])
    check(-3*F**2*(gram[0,0]-gram[1,1]).diff(t)-u1)
    check(K.diff(t,2)-2*u1**2/(9*A))
Zbar=(Zs[0]+Zs[1])/2
Zload=F**2*Zbar.diff(t)
check(Zload-u1**2/(3*A))
check(Ks[0].diff(t,2)-2*Zload/3)
check(q**2*(-Ks[0].subs(t,0)-Zload)-3*Zload)
check(Ks[0]-Ks[1])
Ztest=sp.Matrix([t+1,1-2*t])
Wtest=sp.Matrix([2+t,3*t])
G=D.inv()
check((Ztest.T*G*Wtest).diff(t)-Ztest.diff(t).T*G*Wtest-
      Ztest.T*G*Wtest.diff(t)+Ztest.T*G*D.diff(t)*G*Wtest)
print("Flux-preserving transfer and the mixed weight/shear formula: exact")
# Stable elimination and sharp opposite-order threshold at the two tilt endpoints.
z=sp.symbols("z",positive=True)
M=sp.Matrix([[z**2/9,z*(2+t/3)],[z*(2+t/3),z**2*(2-t*t)/9]])
check(M.det().subs(t,1)-z*z*(z-21)*(z+21)/81)
for s in (-1,1):assert M.subs({t:s,z:21}).is_positive_semidefinite
# Abstract compliance controls testing sufficiency of positivity only.
for val in (0,1,-1):
    for sig in (-1,1):
        S=H(sig).subs({q:val,Y:1,h:0})/9
        A=sp.Matrix([[sig,1],[sig,-1]])
        inv=A.inv().T*(sp.eye(2)-S)*A.inv()
        if sig==-1:
            old=inv
        else:
            check(inv-old)
        for tx in (-1,1):
            assert inv.subs(t,tx).is_positive_definite
            assert S.subs(t,tx).is_positive_definite
        check(inv[0,1].diff(t)-sp.Rational(val*val,27))
        check(grounded(S).diff(t,2)-sp.Rational(2*val*val,81))
        check(sp.eye(2)-A.T*inv*A-S)
print("Positive internal compliance controls: exact at 0, +1, -1")
# Kinematics at zero tilt and the stiffness of a single zero-mean shear.
tau,chi,f,u,qn,qm=sp.symbols("tau chi f u qn qm")
for s in (-1,1):
    E=s*f+qn
    B=f+qm
    # Taylor polynomial through second order in strain, exact for the Hessian.
    act=chi*mean((1+t*x)*(E**2*(1-2*u*x+2*u**2*x*x)+B**2*(1+2*u*x+2*u**2*x*x)))/2
    at={u:0,qn:0,qm:0}
    check(act.diff(qm,u).subs(at)-2*chi*f*t/3)
    check(act.diff(qn,u).subs(at)+s*2*chi*f*t/3)
    stiffness=act.diff(u,2).subs(at)-4*chi*f*f*tau
    check(stiffness-4*chi*f*f*(sp.Rational(1,3)-tau))
    a=sp.Matrix([-s,1])*2*chi*f*t/3
    S=chi*sp.eye(2)-a*a.T/stiffness
    check(grounded(S).diff(t,2).subs(t,0)/chi-2/(3-9*tau))
    check(S.diff(t).subs(t,0))
    check(S.diff(t).det())
print("Opposite ordering threshold 21, shear loads, field correction and curvature: exact")
from fractions import Fraction as R
from math import isqrt
from itertools import product
def atan_inv(q,n):
    s=sum(R((-1)**i,q**(2*i+1)*(2*i+1)) for i in range(n))
    return sorted((s,s+R((-1)**n,q**(2*n+1)*(2*n+1))))
a,b=atan_inv(5,24)
c,d=atan_inv(239,9)
Q=10**28
def floor(x):return x.numerator//x.denominator
pl=R(floor((16*a-4*d)*Q),Q)
ph=R(floor((16*b-4*c)*Q)+1,Q)
assert 3<pl<ph<4
def fmt(x,places=10,up=False):
    n=10**places
    k=-floor(-x*n) if up else floor(x*n)
    return f"{k//n}.{k%n:0{places}d}"
def root(x,places,up):
    n=10**places
    k=isqrt(floor(n*n*x))+int(up)
    return fmt(R(k,n),places)
def interval(a,b,p=10):return fmt(a,p),fmt(b,p,True)
def bound(n=256):
    # Midpoint tail bounds and integer division are described in Appendix AC.
    odd=range(1,2*n,2)
    pairs=[(j*j*k*k,j*j+4*k*k) for j,k in product(odd,repeat=2)]
    scale=10**24
    partial=0
    lo=hi=R(0)
    # Lower bound on mass in the retained transverse square.
    mass=sum(scale//(j*j) for j in odd)
    tail=1-64*R(mass,scale)**2/ph**4
    progress=[]
    for pos,i in enumerate(odd):
        m=i*i
        r=sum(scale//(ab*(m+c)) for ab,c in pairs)
        partial+=r//m
        # i^2 times the sum over transverse j,k in the square.
        dl=1-64*m*R(r+n*n,scale)/pl**4-tail*R(m,m+(2*n+1)**2+4)
        dh=1-64*m*R(r,scale)/ph**4
        assert 0<dl<dh<1
        # Bound absolute and reciprocal errors without accumulating large denominators.
        lo+=R(floor(64*scale/(ph**4*m*m*dh)),scale)
        hi+=R(1+floor(64*scale/(pl**4*m*m*dl)),scale)
        if pos+1 in [1,2,4,8,16,32,64,128,256,n]:
            N=pos+1
            progress.append((N,*interval(lo,hi),*interval(lo,hi+5/(pl**2*(2*N)**2))))
    tauL=2048*R(partial,scale)/ph**8
    tauH=2048*R(partial+n*(n*n+1),scale)/pl**8 + 12/(pl**4*(2*n)**3)
    rl,rh=(2/(9*(R(1,3)-t)) for t in (tauL,tauH))
    assert R(2,3)<rl<rh<lo<hi<R(4,5)
    print('Poisson mean',*interval(tauL,tauH,12))
    print('Odd shear curvature',*interval(rl,rh,12))
    print('Rejected curvature-only magnitude',root(9*rl/2,10,False),root(9*rh/2,10,True))
    print('All zero-mean longitudinal shears',*progress[-1][3:])
    return progress
if __name__=='__main__':
    table=bound(256)
    with Path(__file__).with_name("magnetic_curvature.csv").open("w",newline="",encoding="utf-8") as out:
        writer=csv.writer(out,lineterminator="\n")
        writer.writerow(["test","trial_xi","orientation","nu","signed_invariant","recovered_xi"])
        writer.writerows(rows)
        writer.writerow(["test","odd_modes","partial_lo","partial_hi","limit_lo","limit_hi"])
        for row in table:
            writer.writerow(["longitudinal",*row])
