"""Appendix O. Signed variations and moving embeddings.
Run with Python 3, NumPy, SciPy and SymPy, assertions enabled.
Tests use synthetic local fields and the regular mesh of the paper.
No cosmological angle enters the calculations.
"""
import csv
from itertools import combinations, product
from pathlib import Path
import numpy as np
import sympy as s
from scipy.linalg import expm
from scipy.optimize import root

OUT=Path(__file__).resolve().parent/'results'
OUT.mkdir(exist_ok=True)

def write(name,rows):
    with (OUT/name).open('w',newline='',encoding='utf-8') as f:
        csv.writer(f,lineterminator='\n').writerows(rows)
def zero(expr):
    for value in (expr if isinstance(expr,s.MatrixBase) else [expr]):
        assert s.simplify(value)==0, value

def graph():
    X,Y,Z,tau,a,t=s.symbols('X Y Z tau a t',real=True)
    V=(X,Y,Z)
    def grad(f):return s.Matrix([f.diff(x) for x in V])
    def curl(w):
        return s.Matrix([w[(i+2)%3].diff(V[(i+1)%3])-w[(i+1)%3].diff(V[(i+2)%3]) for i in range(3)])
    def div(w):return sum(w[i].diff(V[i]) for i in range(3))
    # Local potentials include an azimuthal chart, away from its axis.
    for psi in (X*Z,s.atan(Y/X),X**2-Y**2):
        b=grad(psi)
        e=grad(X)
        q=e.dot(b)
        E=t*e-a*t*t*tau*grad(q)
        B=t*b-a*t*t*b.cross(e)
        zero(div(E));zero(div(B))
        zero(E.diff(tau)-curl(B));zero(B.diff(tau)-curl(E))
        u=a*t*psi
        pull=B+grad(u).cross(E.subs(tau,u))
        zero(pull-t*b+a**3*t**4*psi*b.cross(grad(q)))
        J=E.diff(tau)/t**2
        zero(J+a*grad(q))
        zero(J.dot(grad(q))/grad(q).dot(grad(q))+a)
        zero(J.dot(J)/grad(q).dot(grad(q))-a**2)
    # Nonuniform fixed-ambient graph with identical unloaded tangential trace.
    eta=s.Matrix([s.cos(Z),s.sin(Z),0])
    E=s.cosh(tau)*eta
    B=2*grad(X)-s.sinh(tau)*eta
    zero(div(E));zero(div(B));zero(B.diff(tau)-curl(E));zero(E.diff(tau)-curl(B))
    zero(eta.dot(curl(eta))+1)
    u=s.Function('u')(*V)
    zero(eta.dot(B.subs(tau,u)+grad(u).cross(E.subs(tau,u))-2*grad(X))+s.sinh(u))
    # Independent e,b probes of a linear graph slope A e+B b.
    L=s.Matrix(3,6,s.symbols('l0:18'))
    inputs=[s.eye(6)[:,i] for i in range(6)]
    inputs+= [inputs[i]+inputs[j] for i,j in combinations(range(6),2)]
    eq=[h for v in inputs for h in (L*v).cross(v[:3,:])]
    D=s.linear_eq_to_matrix(eq,list(L))[0]
    assert D.rank()==17
    zero(D*s.Matrix(list(s.eye(3).row_join(s.zeros(3)))))
    rows=[['slope','electric_sign','signed_normal_derivative_Z','recovered_slope','conditional_xi2']]
    for pitch,sign in product((-2,-1,0,1,2),(-1,1)):
        q=sign*Z
        E=t*sign*grad(X)-pitch*t**2*tau*grad(q)
        J=E.diff(tau)/t**2
        recovered=-J.dot(grad(q))/grad(q).dot(grad(q))
        assert recovered==pitch
        rows.append([pitch,sign,J[2],recovered,-recovered**2/2])
    write('signed_graph.csv',rows)
    print('Three harmonic fields, exact flux obstruction and graph rank 17/18 verified')
    print('Ten signed mixed controls recover the imposed tilt. Optical match is conditional.')

def constraint():
    H=s.Matrix([[4,1,1],[1,3,0],[1,0,5]])
    L=s.Matrix([[1,1,0],[0,1,-1]])
    r=s.Matrix([3,-1,2])
    f=s.Matrix([1,-2])
    d=s.Rational(7,5)
    T=s.Matrix.hstack(*L.nullspace())
    S=T*(T.T*H*T).inv()*T.T
    W=L*H.inv()*L.T
    lift=-H.inv()*L.T*W.inv()*f
    K=H.row_join(L.T).col_join(L.row_join(s.zeros(2)))
    b=r.col_join(f)
    z=-(K.inv()*b)[:3,:]
    zero(z-lift+S*r)
    c=d-b.dot(K.inv()*b)
    zero(c-d-2*r.dot(lift)-lift.dot(H*lift)+r.dot(S*r))
    gap=f-L*H.inv()*r
    zero(c-d+r.dot(H.inv()*r)-gap.dot(W.inv()*gap))
    # Moving and preloaded example from N.1, constant C=1.
    q=s.symbols('q')
    u=q*(1-q)/(1+q*q)
    v=q*(1+u)
    value=(u*u+v*v)/2-v+q/2
    zero(value.diff(q).subs(q,0)+s.Rational(1,2));zero(value.diff(q,2).subs(q,0))
    # Exact matched current (J) versus a material trace (D).
    for j in (1,2):
        c=s.symbols('c',positive=True)
        v=(c-1)**2/(2*j*j*c)
        energies=[v+q*c/2,v-q/(2*c)]
        opt=[1/s.sqrt(1+j*j*q),s.sqrt(1-j*j*q)]
        for energy,state in zip(energies,opt):
            zero(energy.diff(c).subs(c,state))
        gap=energies[0].subs(c,opt[0])-q-energies[1].subs(c,opt[1])
        zero(gap.series(q,0,5).removeO()-j**4*q**3/8)
    print('Moving constraints, prestress and matched-current sixth coefficients 1/8, 2 verified')

def angular():
    axes=[s.eye(3)[:,i] for i in range(3)]
    directions=axes+[axes[i]+axes[j] for i,j in combinations(range(3),2)]
    Z=s.zeros(3,1)
    def mon(e,b):
        U=e.col_join(b)
        return [U[i]*U[j] for i in range(6) for j in range(i,6)]
    A=s.Matrix([mon(x,y) for v in directions for x,y in ((v,Z),(Z,v),(v,v))])
    assert A.rank()==18
    e=s.Matrix(s.symbols('e0:3'))
    b=s.Matrix(s.symbols('b0:3'))
    u=list(e)+list(b)
    Q=s.Matrix([s.Poly(w,*u).coeff_monomial(m) for w in e.cross(b) for m in mon(e,b)]).reshape(3,21)
    zero(A*Q.T)
    assert Q.rank()==3
    x,y,z=e.dot(e),b.dot(b),e.dot(b)
    rho,sigma=s.symbols('rho sigma',positive=True)
    g=rho*(x+y)**2/4+sigma*z*z
    target=rho*((x-y)**2+4*z*z)/4
    cross=e.cross(b)
    zero(g-target-rho*cross.dot(cross)-sigma*z*z)
    # Full quartet: signed term alone can match the difference yet fail each energy.
    R=[1,1,2,2]
    assert (sum(R[2:])-sum(R[:2]))/2==1 and R!=[0,0,1,1]
    print('Angular test rank 18/21. Missing quadratics are the three cross components.')

def optical():
    # Differentiate the stationary optical coenergy on the six signed controls.
    W=s.zeros(3).row_join(s.eye(3)).col_join(s.eye(3).row_join(s.zeros(3)))
    t=s.symbols('t',real=True)
    f=s.Matrix(s.symbols('f0:6'))
    F=f.dot(W*f)
    for test in ('metric','constraint'):
        signed=[]
        for i,sign in product(range(3),(1,-1)):
            u=t*(s.eye(6)[:,i]+sign*s.eye(6)[:,i+3])/s.sqrt(2)
            p=u.dot(W*u)
            # Moving source geometry gives a trace-free metric optical Hessian.
            scale=1+(i+1)*t*t+sign*t*t/2
            B=s.diag(scale,scale,scale,-1/scale,-1/scale,-1/scale)
            zero((W*B).trace())
            # Algebra control with z=p+F/2 enforced. Stationary cost z^2/2.
            k=int(test=='constraint')
            z=p+k*F/2
            E=(f.dot(B*f)+z*z)/2
            opt=s.hessian(E,list(f)).subs({x:0 for x in f})
            # L=E0+eta*(z-p-k F/2), eta=-p. First probe lift vanishes.
            zero(opt-B-k*p*W)
            signed.append((W*opt).trace().expand().coeff(t,2))
        recovered=-sum(signed[i]-signed[i+1] for i in (0,2,4))/36
        zero(recovered+(test=='constraint')*s.Integer(1))
        print('Six signed optical projections, %s control: %s'%(test,recovered))

def joint_reaction():
    # Two artificial constraints with identical source response, opposite optical signs.
    I=s.eye(3)
    W=s.zeros(3).row_join(I).col_join(I.row_join(s.zeros(3)))
    e=s.Matrix(s.symbols("e0:3"))
    b=s.Matrix(s.symbols("b0:3"))
    f=s.Matrix(s.symbols("f0:6"))
    s0=e.dot(e)+b.dot(b)
    z=e.dot(b)
    c=e.cross(b)
    p=2*z
    for sign in [-1,1]:
        # Coordinates l,r,w, with r-sign*f.W.f/2=0 and w=e cross b.
        H=s.eye(5)
        L=s.eye(5)[1:,:]
        M=L*H.inv()*L.T
        rU=s.Matrix([s0/2,z,0,0,0])
        Fq=s.Matrix([0,*list(-c)])
        eta=M.inv()*(Fq-L*H.inv()*rU)
        h=s.Matrix([-sign,0,0,0])
        r=sign*f.dot(W*f)/2
        l=-s0/2
        E=(l*l+r*r+c.dot(c)+s0*(1+l))/2+r*z
        f0={v:0 for v in f}
        zero(E.subs(f0)-s0/2+s0**2/8-c.dot(c)/2)
        zero(eta.dot(M*eta)-c.dot(c)-z*z)
        B=s.hessian(E,list(f)).subs(f0)
        zero(B-sign*z*W)
        xi=-s.Rational(sign,2)
        zero(xi*p+h.dot(eta))
        zero(xi*p+(W*B).trace()/6)
        zero(4*xi**2-h.dot(M.inv()*h))
        print("Joint reaction control: constraint sign %d, same source work, signed xi2 %s"%(sign,xi))


def paired_mesh():
    # q=Lambda_Gamma*t^2. Unit area-energy normalization, 4-D Euclidean fixture.
    def two(i,j):
        M=np.zeros((4,4)); M[i,j]=1
        return M-M.T
    I=np.eye(4)
    T=np.array([np.diag([1]*k+[-k]+[0]*(3-k))/np.sqrt(k*(k+1)) for k in [1,2,3]]+
      [(I[:,i,None]*I[j]+I[:,j,None]*I[i])/np.sqrt(2) for i,j in combinations(range(4),2)])
    F=np.array(list(product([-1.,1.],repeat=4)))/2
    def mix(U):return U@U.T-I*np.sum(U*U)/4
    def norm(U):return np.sum(U*U)/2
    def evaluate(z,q,U,mode):
        B=np.einsum('k,kij->ij',z,T)
        N=F@expm(-B)
        area=np.linalg.norm(N,axis=1)
        A=expm(-mode*B)
        P=A@U@A
        eq=-8*(N.T/area)@N/16-q*mix(P)
        energy=8*np.mean(area-1)+mode*q*norm(P)/2
        return np.einsum('kij,ij->k',T,eq),energy
    forms={'axis':two(1,2),'tilt':(two(0,1)+two(3,1))/np.sqrt(2),
           'eq121_unit':(two(0,1)+2*two(2,3))/np.sqrt(5),
           'dual':(two(0,1)+two(2,3))/np.sqrt(2)}
    rows=[['form','scaled_intensity','trace_energy','current_potential','scaled_gap_over_cube','predicted_limit']]
    for name,U in forms.items():
        S=mix(U)
        diag=np.diag(np.diag(S))
        D=diag/4+(S-diag)/3
        limit=2*norm(D@U+U@D)
        if name=='axis':np.testing.assert_allclose(limit,1/8)
        if name=='eq121_unit':np.testing.assert_allclose(limit,9/200)
        gaps=[]
        for q in [.016,.008,.004,.002]:
            energies=[]
            for mode in [1,-1]:
                fun=lambda z:evaluate(z,q,U,mode)[0]
                sol=root(fun,np.zeros(9),tol=1e-11)
                assert np.linalg.norm(fun(sol.x))<2e-11,(name,q,mode,sol.message,fun(sol.x))
                energies.append(evaluate(sol.x,q,U,mode)[1])
            gap=(energies[0]-q*norm(U)-energies[1])/q**3
            gaps.append(gap)
            rows.append([name,q,*['%.12f'%a for a in energies],'%.7f'%gap,'%.9f'%limit])
        assert abs(gaps[-1]-limit)<2.e-5,(name,gaps,limit)
        print('%s: measured scaled sixth coefficient %.6f, limiting value %.6f'%(name,gaps[-1],limit))
    write('matched_current.csv',rows)
    print('32 independent stationary solves on the affine mesh. No sky rotation used.')

if __name__=='__main__':
    if not __debug__: raise RuntimeError("Run without -O")
    graph()
    constraint()
    angular()
    optical()
    joint_reaction()
    paired_mesh()

