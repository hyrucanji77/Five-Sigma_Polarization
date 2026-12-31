"""Six field columns and two independent derivative tests for Appendix R.

No sky data. The unit-slope control is a prescribed optical coefficient.
Components are ordered as 01,02,03,23,31,12. Three-forms are 023,031,012,123.
The source coordinate and the conformal optical chart are distinct.
"""
from pathlib import Path
import csv
import sympy as s
import numpy as np
from scipy.integrate import solve_ivp

if not __debug__:
    raise RuntimeError("Enable assertions before running the checks.")
I = s.eye(3)
O = s.zeros(3)
Id = s.eye(6)
tau = s.symbols("tau",real=True)
out = Path(__file__).resolve().parent / "results"

def blocks(a,b,c,d):
    return (a*I).row_join(b*I).col_join((c*I).row_join(d*I))

def zero(x):
    if isinstance(x,s.MatrixBase):
        for a in x:
            zero(a)
    else:
        assert s.simplify(s.trigsimp(x))==0, x

def cross(v):
    a,b,c=v
    return s.Matrix([[0,-c,b],[c,0,-a],[-b,a,0]])

def wedge(n):
    v=s.Matrix(n[1:])
    return (-cross(v)).row_join(n[0]*I).col_join(O[:1,:].row_join(v.T))

W=[wedge(s.eye(4)[:,i]) for i in range(4)]
J=blocks(0,1,-1,0)

def contract(L):
    return s.Matrix([(A.T*L).trace()/3 for A in W])

def check_shear():
    for eps in (1,-1):
        b=I[:,0]
        mats=[]
        for v in Id.columnspace():
            w=eps*v[:3,:]-v[3:,:]
            T=b*w.T+w*b.T-2*b.dot(w)*I/3
            zero((T.T*T).trace()-2*w.dot(w)-s.Rational(2,3)*b.dot(w)**2)
            mats.append(T.reshape(9,1))
        T=s.Matrix.hstack(*mats)
        assert (T.T*T).eigenvals()=={0:3,4:2,s.Rational(16,3):1}
        assert T*I.col_join(eps*I)==s.zeros(9,3)
    print("Fixed duality sign: rank 3. Squared singular values 4, 4, 16/3. Unit cost 40/3.")

def check_lift():
    h,hp,gamma,q,E,B=s.symbols("h hp gamma q E B",real=True,nonzero=True)
    Jr=blocks(0,1/h,-h,0)
    L=(hp-h*gamma)*W[0][:,3:].row_join(O.col_join(s.zeros(1,3)))+q*(h+1/h)*W[0]
    zero(contract(L)-s.eye(4)[:,0]*q*(h+1/h))
    zero(-contract(L*Jr)-s.eye(4)[:,0]*(gamma-hp/h))
    for v in I.columnspace():
        F=(E*v).col_join(B*v)
        # Spatial d terms must be included: curl(B omega/h)=qB omega/h.
        rhs=(hp*E+h*(q*B-gamma*E)+q*B/h)*v
        zero(L*F-rhs.col_join(s.zeros(1,1)))
    for z in (-1,1):
        X=blocks(s.cosh(z*tau),s.sinh(z*tau),s.sinh(z*tau),s.cosh(z*tau))
        zero(X.det()-1)
        # -d(J f)=(E'+curl B) in the magnetic three-form rows.
        R=X[:3,:].diff(tau)+z*X[3:,:]
        zero(R.col_join(s.zeros(1,6))-2*z*W[0]*X)
    for direction in [I[:,0],I[:,1],I[:,2],s.Matrix([2,3,6])/7]:
        R=s.I*cross(direction)
        assert set(R.eigenvals())=={-1,0,1}
        for eps in (-1,1):
            for sign in (-1,1):
                v=(R-sign*I).nullspace()[0]
                zero(direction.dot(v))
                k=s.Matrix([eps*sign,*list(s.I*direction)])
                assert wedge(k).col_join(wedge(k)*J).rank()==6
    print("Direct lift: full signed contractions +2 and -2. Complex characteristic test passed.")

def check_jets():
    q,u,S,A,Sp,Ap=s.symbols("q u S A Sp Ap",real=True)
    cols=[]; s2=[]; s3=[]
    for sign in (1,-1):
        c=q*sign
        d2=-q*q+c*(S-u*A)
        d3=-Ap*c*u-A*d2+c*Sp+(c*S-q*q)*c*u
        s2.append(d2);s3.append(d3)
        cols.append(s.Matrix([u+tau*(S-c-A*u),1+tau*c*u]))
    zero(s.Matrix.hstack(*cols).det().diff(tau).subs(tau,0)+2*q*(1+u*u))
    L=(s2[0]-s2[1])/(2*q)
    M=(s3[0]+s3[1])/(2*q*q)
    zero(sum(s2)+2*q*q)
    zero((L+u*M)/(1+u*u)-S)
    zero((M-u*L)/(1+u*u)-A)
    # The six stationary point values have rank three. No common map for both signs.
    X=blocks(u,u,1,1)
    R=((1+u*u)*q*I).row_join(-(1+u*u)*q*I)
    assert X.rank()==3 and X.col_join(R).rank()==6
    # Inversion on a nonsimple held probe, in a compatible orientation.
    f=s.Matrix([2,-1,3,4,1,1])
    g=f-s.Rational(3,4)*J*f
    T=s.Matrix.hstack(*[wi*g for wi in W])
    assert T.det()!=0
    beta=s.Matrix([3,4,-1,5])
    Rf=wedge(beta)*g
    v=s.Matrix([Rf[3],-Rf[0],-Rf[1],-Rf[2]])/g[:3,:].dot(g[3:,:])
    gv=(-v[1:,:].dot(g[:3,:]))
    spatial=v[0]*g[:3,:]-cross(v[1:,:])*g[3:,:]
    zero(s.Matrix([gv,*spatial])-beta)
    print("Initial rank recovery and two-derivative inversion passed. One-field contraction passed.")

def exact_columns():
    t=tau
    rows=[]; jets=[]
    for name,alpha,B in [
        ("metric",s.S.Zero,[s.cos(t)+s.sin(t),s.cos(t)-s.sin(t)]),
        ("unit_control",t,[1+t,s.cos(s.sqrt(2)*t)-s.sin(s.sqrt(2)*t)/s.sqrt(2)]),
        ("reciprocal",None,[s.exp(t),s.exp(-t)])]:
        E=[B[0].diff(t),-B[1].diff(t)]
        X=blocks(E[0],E[1],B[0],B[1])
        assert X.subs(t,0)==blocks(1,1,1,1)
        C=blocks(1,0,0,-1)
        zero(X[3:,:].diff(t)-X[:3,:]*C)
        R=(X[:3,:].diff(t)+X[3:,:]*C).col_join(s.zeros(1,6))
        d2=[b.diff(t,2).subs(t,0) for b in B]
        d3=[b.diff(t,3).subs(t,0) for b in B]
        L=(d2[0]-d2[1])/2; M=sum(d3)/2
        jets.append([name,*d2,*d3,L,M,sum(d2)])
        if alpha is None:
            assert sum(d2)==2 and L==M==0
            assert X.subs(t,0).col_join(R.subs(t,0)).rank()==6
            continue
        Z=(J+alpha*Id)*X
        assert Z.subs(t,0)==J*X.subs(t,0)
        zero(Z[3:,:].diff(t)-Z[:3,:]*C)
        zero(R-alpha.diff(t)*W[0]*X)
        zero(L-alpha.diff(t));zero(M-alpha.diff(t))
        assert sum(d2)==-2
        assert X.det().diff(t,3).subs(t,0)==-384
        at=s.pi/4
        if name=="metric":
            zero(X.subs(t,at)-s.sqrt(2)*blocks(0,1,1,0))
            zero(Z.subs(t,at)-s.sqrt(2)*blocks(1,0,0,-1))
            assert X.subs(t,at).det()==-8
        elif name=="unit_control":
            assert abs(float(X.subs(t,at).det()))>1
        for what,matrix in [("X",X),("Z_over_Y",Z)]:
            for j in range(6):
                rows.append([name,what,j+1,*matrix[:,j].subs(t,at)])
    for fn,fields,values in [
        ("optical_columns.csv",["law","matrix","column","01","02","03","23","31","12"],rows),
        ("optical_jets.csv",["law","bpp_plus","bpp_minus","bppp_plus","bppp_minus","L","M","sum_bpp"],jets)]:
        with (out/fn).open('w',encoding='utf-8',newline='') as fp:
            wr=csv.writer(fp,lineterminator='\n')
            wr.writerow(fields);wr.writerows(values)
    print("Optical six-column check: det(X_metric)=-8 at pi/4. Signed slopes 0 (metric), 1 (input control).")

def variable_circle():
    # Integrate using conserved excitation variables V=-Y e + alpha b.
    # Reconstruct e and b, differentiate numerically and recover both forms.
    signs=np.array([1.,-1.])
    def materials(t):
        return np.tanh(t),1/np.cosh(t)
    def flow(t,z):
        alpha,y=materials(t)
        b=z[:2]; e=(alpha*b-z[2:])/y
        return np.r_[signs*e,signs*(y*b+alpha*e)]
    sol=solve_ivp(flow,[0.,.95],[1.,1.,-1.,-1.],method="DOP853",
                  rtol=2e-13,atol=2e-14,dense_output=True,max_step=.015)
    assert sol.success
    def field(t):
        alpha,y=materials(t)
        b,V=np.split(sol.sol(t),2)
        return np.array([(alpha*b-V)/y,b])
    for t in np.linspace(.1,.9,9):
        alpha,y=materials(t)
        M=field(t)
        h=.0004
        D=(field(t-2*h)-8*field(t-h)+8*field(t+h)-field(t+2*h))/(12*h)
        assert abs(np.linalg.det(M))>.15
        assert np.max(np.abs(D[1]-signs*M[0]))<1e-9
        X=np.kron(M,np.eye(3))
        R=np.vstack([np.kron(D[0]+signs*M[1],np.eye(3)),np.zeros((1,6))])
        L=R@np.linalg.inv(X)
        a=-alpha; signed=y
        target=np.array(a*W[0]*J+signed*W[0],float)
        assert np.max(np.abs(L-target))<1e-9
    print("Held circle control: both one-forms and all four rows of six columns agree within 1e-9 at nine marks.")

if __name__=="__main__":
    out.mkdir(exist_ok=True)
    check_shear()
    check_lift()
    check_jets()
    exact_columns()
    variable_circle()

