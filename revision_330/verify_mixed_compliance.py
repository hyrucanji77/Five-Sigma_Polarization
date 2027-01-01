"""Appendix AD. Mixed compliance in a constrained phase and shear test.
Python 3.12, SymPy 1.14. Interval bounds use rational and integer arithmetic.
No astronomical measurements, fitted coefficients or network calls.
"""
if not __debug__:
    raise RuntimeError("Run with assertions enabled.")
from fractions import Fraction as F
from math import isqrt
from itertools import product
from pathlib import Path
import csv
import sympy as sp
x,y=sp.symbols("x y",real=True)
def mean(a):
    return sum(c*sp.Rational(1,j+1) for (j,),c in sp.Poly(sp.cancel(a),x).terms() if j%2==0)
# Small rational interval operations with outward rounding.
def floor(a): return a.numerator//a.denominator
SCALE=10**27
def iv(z):
    if isinstance(z,tuple):return z
    return F(z),F(z)
def clip(a,b):
    return F(floor(a*SCALE),SCALE),F(-floor(-b*SCALE),SCALE)
def plus(*terms):
    return clip(sum(iv(t)[0] for t in terms),sum(iv(t)[1] for t in terms))
def mul(*terms):
    a=b=F(1)
    for w in terms:
        l,h=iv(w)
        q=[a*l,a*h,b*l,b*h]
        a,b=clip(min(q),max(q))
    return a,b
def inv(ab):
    a,b=iv(ab)
    assert a>0
    return clip(1/b,1/a)
def root(z):
    n=isqrt(floor(F(z)*SCALE**2))
    return F(n,SCALE),F(n+1,SCALE)
def poly(p,arg):
    v=0
    for c in sp.Poly(p,y).all_coeffs():v=plus(mul(v,arg),F(c))
    return v
def fmt(I,d=11):
    def dec(k):
        n=10**d
        return ('-' if k<0 else '')+f'{abs(k)//n}.{abs(k)%n:0{d}d}'
    return dec(floor(I[0]*10**d)),dec(-floor(-I[1]*10**d))
def ataninv(a,n):
    s=sum(F((-1)**i,(2*i+1)*a**(2*i+1)) for i in range(n))
    return tuple(sorted((s,s+F((-1)**n,(2*n+1)*a**(2*n+1)))))
pi=plus(mul(16,ataninv(5,24)),mul(-4,ataninv(239,9)))
ip=inv(mul(pi,pi))
ell=1+x/2
p=1-5*x**2/3
shapes=[sp.expand(ell*p),sp.expand(ell*p*(1-x))]
def bare(a):
    # Substitute y=sqrt(ell), dx=4y dy.
    Fg=sp.integrate(2*a.diff(x).subs(x,2*y*y-2)**2,y)
    return plus(poly(Fg,root(F(3,2))),mul(-1,poly(Fg,root(F(1,2)))),F(mean((1+1/ell)*a*a/2)))
def symbolic_checks():
    def zero(v):
        if isinstance(v,sp.MatrixBase):
            for entry in v: zero(entry)
        else:
            assert sp.simplify(v)==0,v
    t,s,lam,F0,chi=sp.symbols("t s lam F chi",real=True)
    n=1+t*x
    # Material tilt, cofactor and metric variation in the ambient frame.
    A=sp.eye(4);A[0,0]=n;A[0,1]=s*t
    cof=A.det()*A.inv().T
    B=sp.diag(0,x,x,x);B[1,0]=-s
    zero(cof-sp.eye(4)-t*B)
    for i in range(4):zero(cof[i,0].diff(s)+cof[i,1].diff(x))
    k=sp.diag(-1,-1,1,1)
    grad=sp.Matrix(4,4,sp.symbols('w0:16'))
    zero(n*sp.trace(k*grad*A.inv())-sp.trace((k*cof).T*grad))
    # Stress identity on the two principal planes.
    du,dv,deltaE,deltaB,dc=sp.symbols("du dv deltaE deltaB dc")
    for sign in (-1,1):
        E=(sign*(F0+lam)+lam*deltaE)*(1+du*lam)
        b=(F0+lam+lam*deltaB)*(1+dv*lam)
        pressure=(chi+lam*dc)*(E**2-b**2)/2
        zero(pressure.diff(lam).subs(lam,0)-
             chi*F0*(sign*deltaE-deltaB+F0*(du-dv)))
    # Both source loads, virtual work and the shear factor.
    H=sp.Matrix([[4+t,1+t],[1+t,3-t*t]])
    f=sp.Matrix([1-2*t,t+1]);h=sp.Matrix([3*t-1,t*t+2])
    u,v=H.inv()*f,H.inv()*h
    Z=(f.T*v)[0]
    zero((Z.diff(t)-(f.diff(t).T*v+u.T*h.diff(t)-u.T*H.diff(t)*v)[0]).subs(t,0))
    for sign in (-1,1):
        C=F0*sp.Matrix.hstack(sign*(f+h),f-h)
        zero(C*sp.Matrix([sign,1])-2*F0*f)
        zero(C*sp.Matrix([sign,-1])-2*F0*h)
        S=chi*sp.eye(2)-C.T*H.inv()*C
        zero((S[1,1]-S[0,0]-4*F0**2*Z).subs(t,0))
    u0,u1,e=sp.symbols("u0 u1 e",real=True)
    for sign in (-1,1):
        U=u0+sign*u1*(2+t/3)
        G=sp.Matrix([[e,U],[U,(1+u1**2*(sp.Rational(1,3)-t*t/9)+U**2)/e]])
        for bsign in (-1,1):
            r=sp.Matrix([sign,bsign])
            zero((r.T*G.diff(t)*r)[0].subs(t,0)-2*sign*u1*r[1]*(G.subs(t,0)*r)[0]/(3*e))
        zero(G.diff(t).det()+u1**2/9)
    Y,alpha,beta=sp.symbols('Y alpha beta',positive=True)
    mu=sp.Function('mu')
    Y0=alpha*ell**sp.Rational(1,4)
    div=ell*sp.diff(mu(Y0)/sp.sqrt(ell),x)
    zero(div-(y*mu(y).diff(y)-2*mu(y)).subs(y,Y0)/(8*sp.sqrt(ell)))
    special=y*y*(alpha+beta*sp.log(y))
    zero(y*special.diff(y)-2*special-beta*y*y)
    mu2=y/sp.sqrt(1+y*y)
    zero(y**2*mu2.diff(y,2)-3*y*mu2.diff(y)+4*mu2-
         y*(1+2*y**2+4*y**4)/(1+y**2)**sp.Rational(5,2))
    print("Cofactor, pressure, dual drives, compliance and reference null tests: exact")
    print("Potential divergence, exceptional law and analytic comparison: exact")
    # Hessian prior to the Dirichlet field correction.
    for index,a in enumerate(shapes):
        zero(mean(n*a)-sp.Rational(4,9))
        zero(mean(n*a*(1-1/ell)))
        zero((a.diff(x)+a.diff(x).subs(x,-x))/2-(-1)**index*(1-5*x*x)/2)
        U,V=sp.symbols("U V")
        phi=1/sp.sqrt(2)+U*a
        well=(phi**2-1)**2/4
        weight=(1+phi**2)/2
        block=n*(well/ell+weight*(1+2*V*V*x*x)/2)
        for v0 in (U,V): zero(mean(block.diff(v0).subs({U:0,V:0})))
        zero(mean(block.diff(U,V).subs({U:0,V:0})))
        zero(mean(block.diff(V,2).subs({U:0,V:0}))-sp.Rational(1,2))
        zero(block.diff(U,2).subs({U:0,V:0})-n*a*a*(1+1/ell)/2)
    print("Both constrained equilibria, profile moments and bare Hessian factors: exact")

def solve(N):
    ij=range(1,2*N+1)
    odd=range(1,2*N,2)
    jk=[(j*j*k*k,j*j+4*k*k) for j,k in product(odd,repeat=2)]
    # normalized transverse resolvent for each x-Dirichlet mode
    eig={}
    for i in ij:
        s=sum(SCALE//(b*(i*i+c)) for b,c in jk)
        eig[i]=mul(256,ip,ip,ip,(F(s,SCALE),F(s+N*N,SCALE)))
    w=sum(SCALE//(j*j) for j in odd)
    mass=mul(8,ip,(F(w,SCALE),F(w+N,SCALE)))
    def energy(g):
        # coefficients squared of polynomial g of degree <=3
        assert sp.Poly(g,x).degree()<=3
        g2=sp.diff(g,x,2)
        jumps={k:(F(g.subs(x,-1)-k*g.subs(x,1)),F(g2.subs(x,-1)-k*g2.subs(x,1))) for k in (-1,1)}
        norm=val=0
        for i in ij:
            a,b=jumps[(-1)**i]
            d=plus(a,mul(-4*b,ip,F(1,i*i)))
            sq=mul(F(2,i*i),ip,d,d)
            norm=plus(norm,sq)
            val=plus(val,mul(sq,eig[i]))
        rem=plus(F(mean(g*g)),mul(-1,norm,mass,mass))
        assert rem[1]>=0
        hi=mul(rem,ip,F(4,(2*N+1)**2+5))[1]
        return plus(val,(F(0),hi))
    tau=energy(sp.Integer(1))
    vv=plus(F(1,2),mul(F(-3,2),tau))
    ret=[]
    for name,a in zip(('plus','minus'),shapes):
        g=a.diff(x)
        aa=energy(g)
        ax=mul(F(1,4),plus(energy(g+1),mul(-1,energy(g-1))))
        uu=plus(bare(a),mul(F(-1,3),aa))
        det=plus(mul(uu,vv),mul(F(-1,2),ax,ax))
        assert det[0]>0 and vv[0]>0
        Z=mul(F(1,9),ax,inv(det))
        P=mul(F(8,81),vv,inv(det))
        assert P[1]<F(3,4)
        assert (Z[1]<0 if name=='plus' else Z[0]>0)
        e=plus(F(3,4),mul(F(-1,2),P))
        required=mul(F(1,24),P,P,inv(e))
        assert required[0]>0 and (Z[1]<required[0] or Z[0]>required[1])
        ret.append((name,{'tau':tau,'cross':ax,'Duu':uu,'Dvv':vv,'detD':det,'P':P,'Zprime':Z,'optical_requirement':required}))
    return ret
if __name__=='__main__':
    symbolic_checks()
    with Path(__file__).with_name('mixed_compliance.csv').open('w',newline='',encoding='utf8') as out:
        writer=csv.writer(out,lineterminator='\n')
        writer.writerow(['N','phase_shape','quantity','lower','upper'])
        for n in (16,32,64,128,256):
            for name,vals in solve(n):
                for key,I in vals.items():
                    writer.writerow([n,name,key,*fmt(I)])
                print('N',n,name,'Zprime',*fmt(vals['Zprime']),'required',*fmt(vals['optical_requirement']))
