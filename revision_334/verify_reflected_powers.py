"""Appendix AH. Python 3.12 with NumPy, SciPy and SymPy.
All profiles, fields and matrices here are analytical or synthetic checks.
The output CSV contains no measured or inferred physical coupling.
"""
from pathlib import Path
import csv
import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp
from numpy.polynomial.legendre import leggauss

if not __debug__:
    raise RuntimeError("Run with assertions enabled.")
here = Path(__file__).resolve().parent
I = np.eye(2)
R = np.array([[0., -1.], [1., 0.]])
Id4 = np.eye(4)
face_sign = np.diag([-1., -1., 1., 1.])
e = {s: np.array([1, 1j*s])/np.sqrt(2) for s in [-1, 1]}

def check(a,b,tol=3.e-10):
    np.testing.assert_allclose(a,b,atol=tol,rtol=tol)

def scatter(N,u):
    """Dimensionless outward derivative map in equal optical units."""
    return np.linalg.solve(1j*u*Id4-N,1j*u*Id4+N)

def incident_powers(r):
    return np.array([np.linalg.norm(r@e[s])**2 for s in [-1,1]])

def held(z):
    """Source map in units of constant weight divided by source length."""
    d,b = (1.,-1.) if z == 0 else (z/np.tanh(z),-z/np.sinh(z))
    return np.kron(np.array([[d,b],[b,d]]), I)

def direct_source(u,z):
    # Independent propagation of the real stationary fundamental solution.
    from scipy.linalg import expm
    T=expm([[0.,1.],[z*z,0.]])
    A,B,C,D=T.ravel()
    N=np.kron(np.array([[A,-1.],[-1.,D]])/B,I)
    check(N,held(z))
    powers=incident_powers(scatter(N,u)[:2,:2])
    h=1. if z==0 else np.sinh(z)/z
    m=(z*z+u*u)*h/(2*u)
    check(powers,[m*m/(1+m*m)]*2)
    assert min(powers)>0
    return powers

def boundary_checks():
    rng=np.random.default_rng(20261231)
    for k in range(1000):
        u=rng.uniform(.1,3.12)
        B=rng.standard_normal((1+k%4,4))
        N=B.T@B
        S=scatter(N,u)
        check(S.conj().T@S,Id4)
        check(S.T,S)
        r=S[:2,:2]
        P=incident_powers(r)
        K=np.linalg.norm(N,2)
        assert min(P)+1.e-10>=u*u/(u*u+K*K)
        check(e[-1].conj()@r@e[-1],e[1].conj()@r@e[1])
        check(P[0]-P[1],abs(e[1].conj()@r@e[-1])**2-abs(e[-1].conj()@r@e[1])**2)
    for u in [.25,1.,2.,2.95]:
        check(direct_source(u,0),u*u/(u*u+4))
        check(direct_source(u,u),np.tanh(u)**2)
        wave=(u/np.sin(u))*np.kron([[np.cos(u),-1.],[-1.,np.cos(u)]],I)
        check(wave@face_sign@wave,-u*u*face_sign)
        assert (np.linalg.eigvalsh(wave)>0).sum()==2
        S=scatter(wave,u)
        check(S[:2,:2],0.)
        check(S[2:,:2],np.exp(1j*u)*I)
        assert np.linalg.norm(scatter(wave,u/2)[:2,:2])>1.e-6

def pencil_check():
    u=sp.Symbol("u",real=True)
    C=sp.kronecker_product(sp.Matrix([[3,sp.sqrt(5)],[sp.sqrt(5),3]]),sp.eye(2))
    assert min(C.eigenvals())>0
    N=C-u**2*sp.eye(4)
    signature=sp.diag(-1,-1,1,1)
    polynomial=sp.expand((N-sp.I*u*signature).det())
    assert sp.expand(polynomial-((u*u-1)*(u*u-4))**2)==0
    for x in [1,2]:
        A=N.subs(u,x)
        assert sp.simplify(A*signature*A+x*x*signature)==sp.zeros(4)
        check(scatter(np.array(A,dtype=float),x)[:2,:2],0.)

def front_checks():
    # Integrate homogeneous polynomial terms in the characteristic triangle.
    # R acts as i on real transverse pairs encoded as y+i z.
    x,t,v,g=sp.symbols('x t v g',real=True)
    h=sp.Symbol('h')
    for n in [0,1,2]:
        a,b=(t-x)**n,sp.Integer(0)
        front=sp.Integer(0)
        for level in range(1,7):
            H=sp.expand(a+b)
            a=sp.expand(-sp.I*g/2*sp.integrate(
                H.subs({t:t-x+v,x:v}, simultaneous=True),(v,0,x)))
            b=sp.expand(-sp.I*g/2*sp.integrate(
                H.subs({t:t+x-v,x:v}, simultaneous=True),(v,x,(t+x)/2)))
            front += b.subs(x,0)
        assert sp.expand(front).coeff(t,n+1)==-sp.I*g/(4*(n+1))
        if n==0:
            assert sp.expand(front).coeff(t,2)==-g*g/16
        # Convert to the large-Laplace-frequency reflection series.
        # Incoming t^n has transform n!/z^(n+1); h=1/z.
        k=sp.sqrt(1+sp.I*g*h)
        exact=sp.series((1-k)/(1+k),h,0,7).removeO()
        src=sum(front.expand().coeff(t,n+m)*sp.factorial(n+m)/
                sp.factorial(n)*h**m for m in range(1,7))
        assert sp.expand(src-exact)==0

def ramp_amplitude(u,q,s):
    w=complex(u*u+s*u*q)
    k=np.sqrt(w)
    F=1 if w==0 else np.sin(k)/k
    trans=1/(np.cos(k)-1j*(u+s*q/2)*F)
    return 1j*s*q*F*trans/2,trans

nodes,weights=leggauss(48)
def solve_wave(u,q):
    """Two real-axis launches in the same frame. Unit spatial coordinate X/L."""
    def ode(x,y):
        U,V=y.reshape(2,2,2)
        return np.array([V,-(u*u*I+1j*u*q*R)@U]).ravel()
    y1=np.stack((I,1j*u*I)).ravel()
    sol=solve_ivp(ode,(1.,0.),y1,rtol=1.e-13,atol=1.e-14,
                  method="DOP853",dense_output=True)
    assert sol.success
    U0,V0=sol.y[:,-1].reshape(2,2,2)
    t=np.linalg.inv((U0+V0/(1j*u))/2)
    r=U0@t-I
    check(r.conj().T@r+t.conj().T@t,I)
    check(r@R,R@r)
    data=sol.sol((nodes+1)/2).T.reshape(-1,2,2,2)@t
    U,V=data[:,0],data[:,1]
    area=np.dot(weights/2,np.linalg.det(U))
    check(r.T-r,q*area*R)
    assert abs(area)>1.e-7
    P=incident_powers(r)
    a,b=r[:,0]
    for j,s in enumerate([-1,1]):
        check(P[j],abs(a)**2+abs(b)**2+2*s*np.imag(np.conj(a)*b))
        rs,ts=ramp_amplitude(u,q,s)
        check(r@e[s],rs*e[s])
        check(t@e[s],ts*e[s])
        # Independent normalized translation force integrated through the layer.
        us=U@e[s]
        vs=V@e[s]
        dnorm=2*np.real(np.sum(us.conj()*vs,axis=1))
        force=s*q/(4*u)*np.dot(weights/2,dnorm)
        check(force,P[j])
        check(P[j],s*q/(4*u)*(abs(ts)**2-abs(1+rs)**2))
        # Positive-side layer impedance map away from its Dirichlet poles.
        w=complex(u*u+s*u*q)
        k=np.sqrt(w)
        f=1 if w==0 else np.sin(k)/k
        if abs(f)>1.e-7:
            c=np.cos(k)
            N=np.array([[c,-1],[-1,c]])/f
            check(N@np.array([1+rs,ts]),1j*u*np.array([rs-1,ts]))
            check(np.linalg.det(N),-w)
        # Contrast of an early pulse, evaluated with unit length.
        front=-q/4
        check(P[j],abs(ramp_amplitude(u,-4*front,s)[0])**2)
    check(P[0]-P[1],-4*np.imag(np.conj(a)*b))
    if q!=0:
        assert (P[0]-P[1])*q>0
    return r,P


def gap_checks():
    # Early kernel recovered independently from the Laplace series.
    from scipy.special import j1
    from scipy.integrate import quad
    for g in [-2.,-1.,-.1,.1,1.,2.]:
        a=g/2
        def ab(t):
            H=j1(a*t)/t if t else a/2
            return -H*np.sin(a*t),-H*np.cos(a*t)
        for lag in [.05,.31,1.65]:
            A,B=ab(lag)
            h=1.e-4
            vals=[np.array(ab(lag+i*h)) for i in (-2,-1,1,2)]
            dA,dB=(vals[0]-8*vals[1]+8*vals[2]-vals[3])/(12*h)
            check((B*dA-A*dB)/(A*A+B*B),a,2.e-9)
        for z in [3.,7.]:
            val=quad(lambda t: np.exp(-z*t)*ab(t)[0],0,np.inf,epsabs=1.e-13)[0]
            cross=quad(lambda t: np.exp(-z*t)*ab(t)[1],0,np.inf,epsabs=1.e-13)[0]
            for s in (-1,1):
                k=np.sqrt(z*z-1j*s*g*z)
                check(val-1j*s*cross,(z-k)/(z+k))
        for h in [.01,.04]:
            hgap=sum(w*v*ab(2*h+(i-j)*h/2)[1] for i,w in zip(nodes,weights)
                     for j,v in zip(nodes,weights))*h/4
            eta=3*abs(g)*h/2
            assert eta<=1/7 and abs(hgap)>=abs(g)*h/8
            assert abs(hgap+g*h/4)<=abs(g)*h/4*3*eta/(1-eta)

def force_hessian():
    # Independent nonlinear constrained test of the total force formula.
    u,v,x,y=sp.symbols('u v x y')
    Z=(u,v)
    c=(x,y)
    D=sp.Matrix([u-v+v**2-x,3*v-y+2*x])
    phi=(u+y)**2+u*v+2*u
    val={w:0 for w in Z+c}
    J=D.jacobian(Z).subs(val)
    W=(-J.inv()*D.jacobian(c).subs(val)).col_join(sp.eye(2))
    lam=J.T.inv()*sp.Matrix([phi.diff(w) for w in Z]).subs(val)
    adj=W.T*sp.hessian(phi-lam.dot(D),Z+c).subs(val)*W
    sol=(y-2*x)/3
    exact=phi.subs({u:x+sol-sol**2,v:sol})
    assert adj==sp.hessian(exact,c).subs(val)

def main():
    boundary_checks()
    pencil_check()
    front_checks()
    gap_checks()
    force_hessian()
    rows=[]
    for z in [0.,2.]:
        rows.append(["stationary_comparison",2.,z,None,*direct_source(2.,z),"incompatible"])
    count=0
    for u in [.25,1.,2.,3.]:
        for q in [0.,.25,1.,2.,4.,(np.pi**2-u*u)/u]:
            r,P=solve_wave(u,q)
            other,Q=solve_wave(u,-q)
            check(other,r.T)
            check(P,Q[::-1])
            count+=2
            if u==2. and q in [0.,1.,2.]:
                rows.append(["optical_control",u,None,q,*P,"assigned"])
                if q!=0.:
                    rows.append(["optical_control",u,None,-q,*Q,"assigned"])
    with (here/"reflected_powers.csv").open("w",encoding="utf-8",newline="") as f:
        writer=csv.writer(f,lineterminator="\n")
        writer.writerow(["model","omega_L","source_k_ell","input_q","power_minus","power_plus","status"])
        for row in rows:
            writer.writerow([("0.000000000000" if abs(x)<1e-13 else f"{x:.12f}")
                             if isinstance(x,float) else x for x in row])
    print("Static slab and sharp bound verified, including 1000 semidefinite matrices")
    print("Finite pencil bound attained at two frequencies with four real variables")
    print("Reflectionless indefinite maps matched at four designated frequencies")
    print("Characteristic expansions for three pulse onsets agree through six orders")
    print("Early kernels, 18 signed delay inversions, 12 window bounds and the force adjoint verified")
    print(count,"two-column wave solves checked against the force, flux, transpose and ramp identities")
    print("Controls only. No inferred electromagnetic coupling.")
if __name__=="__main__":
    main()
