"""Two-end work in Appendix U.

The reciprocal and optical problems are distinct. Unit coefficients used
in the checks are controls of identities only. No measured angle is used.
Run with assertions enabled. mpmath is a dependency of SymPy.
"""
import sympy as sp
from mpmath import mp

if not __debug__:
    raise RuntimeError("Enable assertions.")


def reciprocal():
    a, b, q, chi = sp.symbols("a b q chi", positive=True)
    x, y, j0, j1, r0, r1 = sp.symbols("x y j0 j1 r0 r1")
    s = sp.symbols("sigma")
    # General determinant-one transfer from the left to the right end.
    c = sp.symbols("c")
    T = sp.Matrix([[a, b], [c, (1+b*c)/a]])
    d0 = (y-a*x)/b
    d1 = T[1, 0]*x + T[1, 1]*d0
    # Positive source energy on the solution, linear prescribed currents,
    # and two arbitrary local quadratic terms as a sensitivity check.
    W = (y*d1-x*d0)/2+j0*x+j1*y+s*q*(r0*x*x+r1*y*y)/2
    assert sp.simplify(W.diff(x,y)+1/b)==0
    assert sp.simplify(W.diff(x)+d0-j0-s*q*r0*x)==0
    # Constant weight, with q times length called u.
    u = sp.symbols("u", positive=True)
    M = sp.Matrix([[sp.cosh(u), sp.sinh(u)/(chi*q)],
                   [chi*q*sp.sinh(u), sp.cosh(u)]])
    assert sp.simplify(M.det()-1)==0
    assert sp.simplify(-1/M[0,1]+chi*q/sp.sinh(u))==0
    print("Reciprocal mixed Hessian, fixed current and separate end terms passed.")


def linear_control():
    # t in [0,1], constant L=C=a, alpha=eps*t.
    # f'' + (a^2 q^2 - sigma q a eps) f=0.
    x, eps = sp.symbols("x eps",real=True)
    q = sp.symbols("q",positive=True)
    def N(s):
        k = sp.sqrt(x*x-s*x*eps)
        return -q*k/(x*sp.sin(k))
    value = sp.diff(N(1)-N(-1),eps).subs({eps:0,x:sp.pi/2})
    assert sp.simplify(value*sp.pi/(2*q)-1)==0
    print("Quarter-period calibration from the exact finite optical solve passed.")


def optical_N(q,eps,sig,n):
    # Integrate the unmodified momentum equations at arbitrary precision.
    # L=1+eps*t, C=1+eps*t^2, alpha=eps*t^3, reference L=C=1.
    # f' = L(D+sig*q*alpha*f), D' = -q^2*C*f - sig*q*alpha*f'.
    # Solve f(0)=0, D(0)=1; the mixed derivative is -1/f(1).
    f,d,df=[mp.zero],[mp.one],[]
    def at(v,i):
        return v[i] if i>=0 else mp.zero
    g=sig*q*eps
    for j in range(n):
        df.append(d[j]+eps*at(d,j-1)+g*(at(f,j-3)+eps*at(f,j-4)))
        dd=-q*q*(f[j]+eps*at(f,j-2))-g*at(df,j-3)
        f.append(df[-1]/(j+1))
        d.append(dd/(j+1))
    return -1/mp.fsum(f)


def optical():
    mp.dps=95
    eps=mp.mpf("1e-22")
    for q in (mp.pi/2, mp.mpf("1.3"), 2*mp.pi+mp.pi/3):
        # Signed amplitude derivative from four independent solves.
        def answer(n):
            return mp.fsum(s*h*optical_N(q,h*eps,s,n)
                          for h in (-1,1) for s in (-1,1))/(2*eps)
        val=answer(160)
        assert abs(val-answer(200))<mp.mpf("1e-50")
        kernel=mp.quad(lambda t: 3*t*t*(mp.cos(q*(2*t-1))-mp.cos(q)),[0,1])
        assert abs(mp.sin(q)**2*val/q-kernel)<mp.mpf("1e-38")
    print("Cubic profile with varying L,C: direct momentum solve and signed kernel agree to 1e-38.")


def limit():
    t=sp.Symbol("t",real=True)
    x=sp.Symbol("x",positive=True)
    part=sp.integrate(3*t**2*sp.cos(x*(2*t-1)),(t,0,1))
    assert sp.simplify(part-3*(sp.sin(x)/x+sp.cos(x)/x**2-sp.sin(x)/x**3)/2)==0
    m=sp.Symbol("m",positive=True, integer=True)
    reading=sp.simplify(-2*(part-sp.cos(x)).subs(x,2*sp.pi*m+sp.pi/3))
    assert sp.limit(reading,m,sp.oo)==1
    print("Cubic-profile unit-slope estimates at harmonics 6m+1:")
    for k in (1,10,100,1000):
        print("m =",k,"  estimate =",reading.subs(m,k).evalf(10))


def terminal_scan():
    t,z,w,T=sp.symbols('t z w T',positive=True)
    k=sp.Symbol('k',real=True)
    # The two arbitrary components permit a nonmonotonic preparation.
    b,c=sp.symbols('b c',real=True)
    u=t/T
    P=u+b*u*(1-u)+c*u*u*(1-u)
    F=P.diff(t)
    # Use the cosine kernel directly before differentiating in z.
    a=2*w
    phase=a*t-w*z
    primitive=(F*sp.sin(phase)/a+F.diff(t)*sp.cos(phase)/a**2-
               F.diff(t,2)*sp.sin(phase)/a**3-P*sp.cos(w*z))
    assert sp.expand(primitive.diff(t)-F*(sp.cos(phase)-sp.cos(w*z)))==0
    H=k*(primitive.subs(t,z)-primitive.subs(t,0))
    numerator=sp.expand(H.diff(z,2)+w*w*H)
    recovered=sp.simplify(numerator/(2*w*sp.sin(w*z)))
    assert sp.simplify(recovered-k*F.subs(t,z))==0
    assert sp.simplify(sp.limit(recovered,z,0)-k*F.subs(t,0))==0
    assert sp.simplify(sp.integrate(recovered,(z,0,T))-k)==0
    print("Single-frequency terminal scan: arbitrary normalized cubic, zero-end limit and slope passed.")


if __name__=="__main__":
    reciprocal()
    linear_control()
    optical()
    limit()

    terminal_scan()
