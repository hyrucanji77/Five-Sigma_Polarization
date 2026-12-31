"""Stationary shape work and the two optical registrations in Appendix U.

Run with assertions enabled. No sky angles or new adjustable parameters.
All table values use the exact specimen constants checked independently
in verify_phase_response.py and verify_weight_registration.py.
"""
import sympy as S
from mpmath import mp

if not __debug__:
    raise RuntimeError("Enable assertions.")


def source_jump():
    a, n, d, b, e, k, D, B, j = S.symbols("a n d b e k D B j", nonzero=True)
    W = a*(e**2+b**2)/2+n*e*b
    assert S.diff(W,e) == a*e+n*b
    G = (W-e*d).subs(e, (d-n*b)/a)
    assert S.simplify(G-(-d**2+(a*a-n*n)*b*b+2*n*d*b)/(2*a)) == 0
    # d on the other side is d+j so that [d]+j=0.
    A, m = S.symbols("A m", nonzero=True)
    jump = G-G.subs({a:A,n:m,d:d+j}, simultaneous=True)
    probe = jump.subs({d:d+k*D, b:b+B}, simultaneous=True)
    assert S.simplify(S.diff(probe,D,B)-k*(n/a-m/A)) == 0
    print("Translated interface, prescribed current, mixed contrast: exact")


def slab():
    # Solve the Dirichlet problem at FIXED remote potential traces, varying
    # only the interface position x in each independent shape derivative.
    mp.dps = 85
    q, length, mark, k = map(mp.mpf, ("2","1.8","0.7","1.1"))
    al, ar, nl, nr, j = map(mp.mpf, ("1.7","1.4","0.32","-0.17","0.21"))
    def prepared(D,B):
        d = k*D+mp.mpf("0.6")
        b = B+mp.mpf("0.2")
        def outer(distance,a,n,y):
            return (b*mp.cosh(q*distance)+(y-n*b)*mp.sinh(q*distance)/a)/q
        left = outer(-mark,al,nl,d)
        right = outer(length-mark,ar,nr,d+j)
        def layer(t,u,v,a,n):
            return q/2*(a*((u*u+v*v)*mp.coth(q*t)-2*u*v/mp.sinh(q*t))
                        + n*(v*v-u*u))
        def interior(x):
            return (al*q*left/mp.sinh(q*x)+ar*q*right/mp.sinh(q*(length-x))-j)/(
                    q*(al*mp.coth(q*x)+ar*mp.coth(q*(length-x))+nl-nr))
        assert abs(interior(mark)-b/q)<mp.mpf("1e-78")
        def stationary(x):
            f = interior(x)
            return layer(x,left,f,al,nl)+layer(length-x,f,right,ar,nr)+j*f
        def density(a,n,y):
            return (a*b*b-(y-n*b)**2/a)/2
        predicted = density(al,nl,d)-density(ar,nr,d+j)
        actual = mp.diff(stationary,mark)
        assert abs(actual-predicted)<mp.mpf("1e-77")
        return actual
    mixed = sum(u*v*prepared(u,v) for u in (-1,1) for v in (-1,1))/4
    assert abs(mixed-k*(nl/al-nr/ar))<mp.mpf("1e-77")
    print("Independent stationary two-layer solve with nonzero sheet current: error < 1e-77")


def optical():
    d, h2, mh1, b, me2, e1 = S.symbols("d h2 mh1 b me2 e1")
    L,C,k,a = S.symbols("L C k a",positive=True)
    u,n,e = S.symbols("u n e",real=True)
    # Representative order (D3,H2,-H1), (B3,-E2,E1).
    E = S.Matrix([e1,-me2,L*(d+u*b)])
    B = S.Matrix([(-mh1-u*e1)/C, (h2+u*me2)/C, b])
    H = C*B+u*E
    D = E/L-u*B
    action = E.dot(E)/(2*L)-C*B.dot(B)/2-u*E.dot(B)
    shape = action-E[2]*D[2]+B[0]*H[0]+B[1]*H[1]
    deriv = S.diff(shape,u).subs(u,0)
    M = S.Matrix([S.diff(deriv,t) for t in (d,h2,mh1)]).jacobian([b,me2,e1])
    assert S.simplify(M-S.diag(-L,1/C,1/C)) == S.zeros(3)
    assert S.simplify((E.dot(D)+B.dot(H))-E.dot(E)/L-C*B.dot(B))==0
    assert S.simplify(E.cross(H)-C*E.cross(B))==S.zeros(3,1)
    # All six spatial data reduce to three copies of this pair.
    Eo = k*k*(d+u*b)/a
    C0 = (a*a-n*n)/a
    qo = (Eo**2*a/(k*k)+C0*b*b)/2
    G = (a*b*b-(k*d-n*b)**2/a)/2
    shape_pair = G-G.subs(n,-n)
    action_pair = -qo+qo.subs({u:-u,n:-n}, simultaneous=True)
    root = S.solve(S.diff(shape_pair-action_pair,d,b), u)
    assert root == [-n/k]
    er = (k*d-n*b)/a
    assert S.simplify(Eo.subs(u,root[0])-k*er)==0
    Ho = (C0*b+u*Eo).subs(u,root[0])
    assert S.simplify(Ho+n*er+a*b-(a+C0)*b)==0
    W = a*(er**2+b**2)/2+n*er*b
    assert S.simplify(W-qo.subs(u,0))==0
    assert S.simplify(S.diff(W,d,b))==0
    for sign in (0,-1,1):
        mixed = S.diff(qo.subs(u,sign*n/k),d,b)
        assert S.simplify(mixed-k*sign*n/a)==0
        probe_E = Eo.subs({u:sign*n/k, d:0, b:1})
        source_e = er.subs({d:0,b:1})
        assert S.simplify(probe_E-k*source_e-mixed-k*n/a)==0
    print("Timelike mixed signature (-,+,+), spatial action, magnetic derivative,")
    print("second flux obstruction and equal-energy comparison: exact")


def numbers():
    R=S.Rational
    K=R(829,210)
    c=R(353,68016035495616)
    A=R(27741015234702083,48971545556843520)
    a2=R(2276091220013332213185532171,34696358134056717380664145920)
    s,p,z = S.symbols("s p z")
    # Jet sufficient for the linear response at the symmetric state.
    work=K*z*z/2+s*(A+a2*z*z/2)/2+p*c*z/2
    zp=S.diff(S.solve(S.diff(work,z),z)[0],p)
    slope=S.factor(-c*zp/A)
    assert S.simplify(slope-c*c/(A*(2*K+s*a2)))==0
    print("s       B_p (spatial)       kappa_o (spatial)      B_p (equal work)")
    for t in (0,1,10,100):
        kappa=slope.subs(s,t)
        print("0+" if t==0 else t, S.N(A*kappa,16), S.N(kappa,16), 0)
        assert kappa>0


if __name__=="__main__":
    source_jump()
    slab()
    optical()
    numbers()
