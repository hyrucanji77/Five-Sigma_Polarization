"""Exact and numerical tests for Appendix M.

Python 3, NumPy, SciPy and SymPy. No fit to a polarization angle.
The two weight laws below are explicit identification controls.
All distances and loads in those controls are in the units of Appendix L.4.
"""
from pathlib import Path
import ast
import csv
import hashlib
import numpy as np
import sympy as s
from scipy.linalg import eigh, expm
from scipy.optimize import root

HERE = Path(__file__).resolve().parent
OUT = HERE/'results'
OUT.mkdir(exist_ok=True)


def zero(x):
    for a in x if isinstance(x, s.MatrixBase) else [x]:
        assert s.simplify(a) == 0, a


def close(x,y,eps=2.e-10):
    np.testing.assert_allclose(x,y,atol=eps,rtol=eps)


def write(name,rows):
    with (OUT/name).open("w", newline="",encoding="utf-8") as f:
        csv.writer(f,lineterminator="\n").writerows(rows)


def audit():
    f=HERE/'source'/'reciprocal_foam_2d_prototype.py'
    if f.exists():
        raw=f.read_bytes()
        assert hashlib.sha256(raw).hexdigest()=='c9f1c15b2481b34e4b268ffbc4f6a274bf8a0635ccfadc2232390a7be57f1ba6'
        fn=next(n for n in ast.parse(raw).body if isinstance(n,ast.FunctionDef) and n.name=='main')
        d={n.targets[0].id:n.value.value for n in fn.body if isinstance(n,ast.Assign)
           and isinstance(n.targets[0],ast.Name) and isinstance(n.value,ast.Constant)}
        assert (d['eps'],d['m_u2'],d['m_psi2'])==(.042,7.,10.)
        print("Prototype hash and constants confirmed without executing its update")
    else:
        print("Optional archived prototype absent. Using the printed coefficients only.")
    print("Bare 2-D controls, not matched decay data: %.9f %.9f %.9f" %
          (np.sqrt(2)/.042,np.sqrt(7),np.sqrt(10)))


def exact():
    a,d,h,m,c,y,z,t,q,g=s.symbols("a d h m c y z t q g",positive=True)
    b=s.symbols('b',real=True)
    T=s.Matrix([[h,b],[b,m]])
    A=s.diag(d,a)
    G=s.Matrix([g,0])
    N=T-y*G*G.T/c
    zero((T-z*A).det()-((h-z*d)*(m-z*a)-b*b))
    zero((N+q*A).det()/(T+q*A).det()-1+y*G.dot((T+q*A).inv()*G)/c)
    zero(T.inv()[0,0]/N.inv()[0,0]-N.det()/T.det())
    disc=s.sqrt((a*h-d*m)**2+4*a*d*b*b)
    roots=[(a*h+d*m+i*disc)/(2*a*d) for i in (-1,1)]
    for r in roots:
        zero((T-r*A).det())
    zero((roots[0]*roots[1]).subs(m,0)+b*b/(a*d))
    # Rationalize the slow root before taking the regulator to zero.
    small=2*(h*m-b*b)/(a*h+d*m+disc)
    zero(small-roots[0])
    zero(small.subs(a,0)-(h-b*b/m)/d)
    zero((a*roots[1]).subs(a,0)-m)
    zero((T+q*A).det().subs(m,0)/(a*q)-h-d*q+b*b/(a*q))
    # Unregularized p=3 gradient law gives finite approach to a decoupled minimum.
    F,k,x=s.symbols('F k x',positive=True)
    w=k*F**2*m*x**3/36
    zero(2*w.diff(x)**3/(3*k*F**2)-m*w*w/2)
    # Two-field example and exact modal contributions.
    Q=s.Matrix([[t+2,-2],[-2,2]])
    A0=s.diag(2,1)
    for i in (-1,1):
        l=(6+t+i*s.sqrt((t-2)**2+32))/4
        zero((Q-l*A0).det())
        zero((l.diff(t)/l).subs(t,1)-(1-i*5/s.sqrt(33))/2)
    p=s.symbols("p",real=True)
    X=s.symbols("X",positive=True)
    for j in (1,2):
        v=j*p/s.sqrt(1+p)
        u=s.sqrt(1+v**2/4)+v/2
        zero(u*(u-v)-1)
        zero((u**2).diff(p).subs(p,0)-j)
        zero((v**2)/(2*j*j)-p*p/(2*(1+p)))
        V=(X-1)**2/(2*j*j*X)
        zero(V.diff(X).subs(X,1/s.sqrt(1+j*j*y))+y/2)
        zero(V.diff(X,2)-1/(j*j*X**3))
    # The one-orientation projection leaves an exact nonnegative remainder.
    k1,k2=s.symbols('k1 k2',real=True)
    gvec=s.Matrix([k1,k2])
    C=T.inv()
    e=s.Matrix([1,0])
    shift=-C*gvec/2
    zero(-2*T*shift-gvec)
    zero(shift.dot(T*shift)-shift[0]**2/C[0,0]-k2*k2/(4*m))
    zero(gvec.dot(C*gvec)-4*shift.dot(T*shift))
    print("Characteristic roots, singular limit, cubic tail, compliance, modal fractions: exact")


A=np.diag([2.,1.])
phase=np.array([1.,0.])


def wall(j,y):
    # Directly solve both material stationarity equations and evaluate the Hessian.
    def chi(p):
        v=j*p/np.sqrt(1+p)
        return np.exp(2*np.arcsinh(v/2))
    def grad(p):
        c=chi(p)
        return j*(2+p)*c**1.5/((1+p)**1.5*(1+c))
    def hess(p):
        c=chi(p)
        g=grad(p)
        return g*(1/(2+p)+1.5*g/c-1.5/(1+p)-g/(1+c))
    def equations(Z):
        p,v=np.expm1(Z[0]),Z[1]
        return [0.5*(1-(1+p)**(-2))+2*(p-v)+y*grad(p)/2,2*(v-p)]
    sol=root(equations,[-.4,-.4] if y>0.25 else [0.,0.],tol=1.e-12)
    p,v=np.expm1(sol.x[0]),sol.x[1]
    close(equations(sol.x),[0.,0.],1.e-11)
    c=chi(p)
    close(c,(1+j*j*y)**(-.5))
    g=grad(p)
    H=np.array([[2+(1+p)**(-3)+y*hess(p)/2,-2],[-2,2]])
    J=H-y*g*g/c*np.outer(phase,phase)
    close(H[0,0]-2,g*g/(j*j*c**3))
    close(J[0,0]-2,(H[0,0]-2)*c*c)
    return p,c,g,H,J


def endpoint(H,L):
    # Solve u'=A^{-1}p, p'=Hu and integrate the full state on [0,L].
    Z=np.zeros((2,2))
    I=np.eye(2)
    F=expm(L*np.block([[Z,np.linalg.inv(A),Z],[H,Z,Z],[I,Z,Z]]))
    P=np.linalg.solve(F[0:2,2:4],F[0:2,0:2])
    Q=np.linalg.solve(F[2:4,2:4],F[2:4,0:2])
    close(P@np.linalg.inv(A)@Q,H)
    theta=eigh(P,Q,eigvals_only=True)[::-1]
    assert min(theta)>1
    measured=np.arctanh(1/np.sqrt(theta))/L
    close(measured**2,eigh(H,A,eigvals_only=True))
    init=np.linalg.solve(Q,phase)
    end=F@np.r_[init,-phase,[0.,0.]]
    close(end[2:4],np.zeros(2))
    close(end[4:6],np.linalg.solve(H,phase))
    return end[4],measured


def values(j,y):
    p,c,g,H,J=wall(j,y)
    l,Q=eigh(H,A)
    n=eigh(J,A,eigvals_only=True)
    assert n[0]<=l[0]+1e-12 and l[0]<=n[1]+1e-12 and n[1]<=l[1]+1e-12
    R=n.prod()/l.prod()
    close(R,1/(1+j*j*y))
    for z in [0.,.1,1.,4.]:
        observed=np.prod((n+z)/(l+z))
        predicted=1-y/c*sum((Q.T@(phase*g))**2/(l+z))
        close(observed,predicted)
    if y>0:
        residues=np.array([-np.prod(n-w)/np.prod(np.delete(l-w,i)) for i,w in enumerate(l)])
        close(residues,y/c*(Q.T@(phase*g))**2)
    return p,c,g,H,J,np.sqrt(l),np.sqrt(n),R


def checks():
    rows=[['control','y','equilibrium_phase','weight','phase_derivative','T_slow','T_fast',
           'N_slow','N_fast','squared_product_ratio','phase_compliance_T','phase_compliance_N']]
    checks=[['control','y','L','phase_T','phase_N','ratio','max_abs_rate_error']]
    fmt=lambda xs:[f"{v:.10f}" for v in xs]
    for j in (1,2):
        for y in (0.,.01,.05,.1,.25,.5,1.,2.,3.):
            p,c,g,H,J,t,n,R=values(j,y)
            C=H[1,1]/np.linalg.det(H)
            B=J[1,1]/np.linalg.det(J)
            close(C/B,R)
            rows.append([j,y]+fmt([p,c,g,*t,*n,R,C,B]))
            for L in (.25,.5,1.):
                left,r=endpoint(H,L)
                right,sN=endpoint(J,L)
                close(left/right,R)
                err=max(np.max(abs(r-t)),np.max(abs(sN-n)))
                assert err<2.e-10
                checks.append([j,y,L]+fmt([left,right,left/right])+[f"{err:.1e}"])
        def logshift(y):
            *_,t,n,R=values(j,y)
            return np.log(n/t)
        # Positive intensities only, fourth-order forward derivative.
        h=1.e-4
        dr=sum(w*logshift(i*h) for i,w in enumerate([-25,48,-36,16,-3]))/(12*h)
        target=-j*j/4*np.array([1+5/np.sqrt(33),1-5/np.sqrt(33)])
        close(dr,target,5.e-10)
        # Reconstruct the signed gradient using only a tangential shift
        # and the integrated phase compliance of the unloaded free slab.
        dy=sum(w*wall(j,i*h)[0] for i,w in enumerate([-25,48,-36,16,-3]))/(12*h)
        phase_C,_=endpoint(wall(j,0.)[3],.5)
        close(-2*dy/phase_C,j,5.e-10)
        close(-2*dy**2/phase_C,dr.sum(),1.e-9)
        print(f"Single orientation {j}: phase slope {dy:.8f}, weight derivative {-2*dy/phase_C:.8f}")
        print(f"Control {j}: slow {dr[0]:.8f} fast {dr[1]:.8f}, total {dr.sum():.8f}")
    write("decay_spectra.csv",rows)
    write("response_slabs.csv",checks)
    print("18 equilibrium spectra and 54 independent transfer-matrix reconstructions passed.")
    print("No calibrated physical weight derivative, mass block or measured spectrum supplied.")


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError("Run without -O")
    audit()
    exact()
    checks()

