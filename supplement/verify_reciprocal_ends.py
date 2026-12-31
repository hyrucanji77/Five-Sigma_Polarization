"""End responses of a held effective source slab and a separate optical slab.

Run with assertions enabled. All layer choices are mathematical tests of the
identities. The final numbers use only the previously computed specimen.
"""
import sympy as S
from mpmath import mp

if not __debug__:
    raise RuntimeError("Enable assertions.")


def symbolic():
    x,h = S.symbols("x h", positive=True)
    n = S.symbols("n", real=True)
    M = S.Matrix([[-x*n,1],[x**2*(h**2-n**2),x*n]])/h
    assert (M**2-x**2*S.eye(2)).applyfunc(S.cancel)==S.zeros(2)
    Fr = (S.cosh(x)-S.sinh(x)/x)/S.sinh(x)**2
    Fo = (S.sin(x)/x-S.cos(x))/S.sin(x)**2
    # Unit length and action calibration, n = n_p epsilon r, alpha = -n.
    # Derivatives from the exact finite-amplitude constant-gradient solves.
    for kind,F,sign in [(S.sinh,Fr,-1),(S.sin,Fo,+1)]:
        def N(sigma):
            k=S.sqrt(x**2+sign*sigma*x*n)
            return -k/kind(k)
        assert S.simplify((N(1)-N(-1)).diff(n).subs(n,0)/x+F)==0
        assert S.series(F,x,0,4).removeO()==S.Rational(1,3)+sign*7*x*x/90
    print("Layer generator, exact ramp responses and low-mode expansions passed.")


def hyper(z):
    return (mp.cosh(z)-mp.sinh(z)/z)/mp.sinh(z)**2


def wave(z):
    return (mp.sin(z)/z-mp.cos(z))/mp.sin(z)**2


def layers():
    mp.dps=80
    q,a0=map(mp.mpf,("2.63","0.92"))
    w=list(map(mp.mpf,("0.17","0.39","0.21","0.43")))
    a=list(map(mp.mpf,("1.3","1.05","0.91","1.44")))
    n=list(map(mp.mpf,("-0.18","0.32","-0.12","0.09")))
    m=len(w)

    def solve(sigma,a,n):
        # Assemble exact layer actions in their nodal values, then eliminate
        # the internal potentials. Separate endpoint stiffnesses test that
        # one-end terms cannot change the other derivative.
        H=mp.zeros(m+1,m+1)
        H[0,0],H[m,m]=5+sigma,6-2*sigma
        T=mp.eye(2)
        for j,(t,A,b) in enumerate(zip(w,a,n)):
            assert A>abs(b)
            d=q*A*mp.coth(q*t)/a0
            H[j,j]+=d-sigma*q*b/a0
            H[j+1,j+1]+=d+sigma*q*b/a0
            H[j,j+1]=H[j+1,j]=-q*A*mp.csch(q*t)/a0
            # Independent propagation with continuous momentum
            M=mp.matrix([[-sigma*q*b,1],[q*q*(A*A-b*b),sigma*q*b]])/A
            T=(mp.eye(2)*mp.cosh(q*t)+M*(mp.sinh(q*t)/q))*T
        V=mp.zeros(m+1,2)
        V[0,0]=V[m,1]=1
        V[1:m,:]=-H[1:m,1:m]**-1*(H*V)[1:m,:]
        mixed=(V.T*H*V)[0,1]
        assert abs(mixed+1/(a0*T[0,1]))<mp.mpf("1e-74")
        return mixed,V

    plus,u=solve(1,a,n)
    minus,v=solve(-1,a,n)
    jump=mp.fsum((n[j]-n[j-1])*u[j,0]*v[j,1] for j in range(1,m))
    assert abs(plus-minus+2*q*jump/a0)<mp.mpf("1e-74")
    assert abs(solve(1,a,[n[0]]*m)[0]-solve(-1,a,[n[0]]*m)[0])<mp.mpf("1e-74")
    print("Four-layer action elimination, transfer matrix, jumps and constant n passed.")

    # A signed step profile and an additional common scalar variation
    P=[0,mp.mpf("0.66"),mp.mpf("0.41"),1]
    def diff(eps):
        aa=[a0+eps*s for s in a]
        nn=[eps*p for p in P]
        return solve(1,aa,nn)[0]-solve(-1,aa,nn)[0]
    x=q*sum(w)
    f=mp.fsum((P[j]-P[j-1])*(mp.cosh(x)-mp.cosh(2*q*sum(w[:j])-x))
              for j in range(1,m))/mp.sinh(x)**2
    assert abs(mp.diff(diff,0)/q+f/a0)<mp.mpf("1e-70")
    print("Signed step preparation, with scalar changes, passed.")


def control():
    mp.dps=80
    # Verify numerical consequences of the analytic mode comparison
    prev=mp.mpf(1)
    for j in range(1,128):
        z=mp.pi*j/128
        ratio=hyper(z)/wave(z)
        assert 0<ratio<prev
        prev=ratio
    assert abs(hyper(100)*mp.exp(100)-mp.mpf("1.98"))<mp.mpf("1e-74")
    z=(2*10**10+mp.mpf(1)/3)*mp.pi
    assert abs(wave(z)+mp.mpf(2)/3)<mp.mpf("2e-11")
    print("First-band ratio and high-mode controls passed.")

    # Exact material inputs independently obtained in verify_phase_response.py
    K=mp.mpf(829)/210
    c1=mp.mpf(353)/68016035495616
    A=mp.mpf(27741015234702083)/48971545556843520
    a2=mp.mpf(2276091220013332213185532171)/34696358134056717380664145920
    slope=c1**2/(A*(2*K+a2))   # s = 1, matched spatial work
    z=mp.pi/2
    vals=[slope*hyper(z),slope*wave(z),hyper(z)/wave(z)]
    assert abs(vals[0]-mp.mpf("1.1775960061e-24"))<mp.mpf("5e-35")
    assert abs(vals[1]-mp.mpf("3.8025029325e-24"))<mp.mpf("5e-35")
    assert abs(vals[2]-mp.mpf("0.3096897036"))<mp.mpf("5e-11")
    print("s=1, q ell = pi/2")
    print("source derivative / q          ",mp.nstr(vals[0],18))
    print("matched optical derivative / q ",mp.nstr(vals[1],18))
    print("source / matched optical       ",mp.nstr(vals[2],18))


if __name__=="__main__":
    symbolic()
    layers()
    control()
