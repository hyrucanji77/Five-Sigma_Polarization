"""Closed current sheet with a shared normal displacement.

The source test uses exact hyperbolic Dirichlet matrices for both layers.
The check solves for the common trace and displacement together. The
constrained example compares a moving tangent basis to a bordered solve.
"""
import sympy as sp

if not __debug__:
    raise RuntimeError("Run with assertions enabled.")


def check(M):
    assert all(sp.cancel(x) == 0 for x in M)


def solve_sheet(current, left=3, right=3):
    q, chi = sp.Integer(2), sp.Rational(5, 3)
    # l=exp(q h) and r=exp(q (ell-h)), with external traces held fixed.
    l, r = sp.symbols("l r", positive=True)
    x = sp.Matrix(sp.symbols("x0:2"))
    y = sp.Matrix(sp.symbols("y0:2"))
    f = sp.Matrix(sp.symbols("f0:2"))
    j = sp.Matrix(current)
    def normal(W):
        return q * (l * sp.diff(W, l) - r * sp.diff(W, r))

    def layer(t, a, b):
        return chi*q/2 * ((t*t+1)*(a.dot(a)+b.dot(b))-4*t*a.dot(b))/(t*t-1)

    work = layer(l, x, f)+layer(r, f, y)+j.dot(f)
    z = list(x)+list(y)+list(f)
    base = {l:sp.Integer(left), r:sp.Integer(right)}
    # Choose matching incident x,y along with j, stationarity in h requires
    # a zero derivative of u0*x+u1*y-|j|g/2 for a unit vector along j.
    sh = lambda t:(t-1/t)/2
    ch = lambda t:(t+1/t)/2
    u0, u1 = sh(r)/sh(l*r), sh(l)/sh(l*r)
    g = sh(l)*sh(r)/(chi*q*sh(l*r))
    offset = sp.cancel(normal(g)/(2*normal(u1))).subs(base)
    base.update(dict(zip(x,[0,0])))
    base.update(dict(zip(y,offset*j)))
    hess_f = sp.hessian(work,f).subs(base)
    lin = sp.Matrix([work.diff(t).subs(base).subs({f[0]:0, f[1]:0}) for t in f])
    trace = -hess_f.inv()*lin
    base.update(dict(zip(f,trace)))
    check(trace-(u0*x+u1*y-g*j).subs(base))
    assert normal(work).subs(base)==0
    H0 = sp.hessian(work,z).subs(base)
    cross = sp.Matrix([normal(work.diff(t)).subs(base) for t in z])
    H = H0.row_join(cross).col_join(cross.T.row_join(
        sp.Matrix([[normal(normal(work)).subs(base)]])))
    # Unknowns are the two trace variables plus the translation.
    W = H[:4,:4]-H[:4,4:]*H[4:,4:].inv()*H[4:,:4]
    Kr = normal(normal(u1))*offset-normal(normal(g))/2
    K = Kr.subs(base)*j.dot(j)
    assert K>0
    bare = -chi*q/sh(l*r).subs(base)
    lam = -normal(u0).subs(base)*normal(u1).subs(base)/K
    E = bare*sp.eye(2)+lam*j*j.T
    check(W[:2,2:]-E)
    if left==right:
        assert offset==0 and K == j.dot(j)*q/(chi*sh(l*r).subs(base))
        t = sp.Integer(left)
        check(E-bare*sp.eye(2)-chi*q*ch(t)*j*j.T/(2*sh(t)*j.dot(j)))
        check(E*j-chi*q*sh(t)*j/(2*ch(t)))
        perp = sp.Matrix([-j[1], j[0]])
        check(E*perp-bare*perp)
    assert E[0,0]-E[1,1] == lam*(current[0]**2-current[1]**2)
    return E


def projection():
    p = sp.symbols("p",real=True)
    J = sp.Matrix([[p,1,0]])
    T = sp.Matrix([[1,0],[-p,0],[0,1]])
    H = sp.diag(2+p,1,3-p)
    R = sp.Matrix([[1,0],[1+p,2],[p,1]])
    check(J*T)
    bordered = H.row_join(J.T).col_join(J.row_join(sp.zeros(1)))
    C = bordered.inv()[:3,:3]
    Z, K = T.T*R,T.T*H*T
    B = K.inv()
    check(C-T*B*T.T)
    Zp = T.diff(p).T*R+T.T*R.diff(p)
    derivative = Zp.T*B*Z+Z.T*B*Zp-Z.T*B*K.diff(p)*B*Z
    check((R.T*C*R).diff(p)-derivative)
    invisible = J.subs(p,0).T*sp.Matrix([[1,-2]])
    M = invisible.T*C*invisible
    check(M.subs(p,0))
    check(M.diff(p).subs(p,0))
    assert M.diff(p,2).subs(p,0)[0,0]>0
    # Diagonal equality can disappear when two independent loads survive.
    R2 = sp.Matrix([[sp.sqrt(2),0],[0,0],[0,sp.sqrt(3)]])
    V = R2.T*C*R2
    check(V.subs(p,0)-sp.eye(2))
    assert (V[0,0]-V[1,1]).diff(p).subs(p,0)==-sp.Rational(5,6)
    print("Moving constraint and shape Hessian: exact projected derivative")
    print("Matched full correction: first derivative vanishes")
    print("Equal diagonal entries in rank two: difference derivative -5/6")


if __name__ == "__main__":
    unequal = solve_sheet([2,-3])
    check(unequal-solve_sheet([4,-6]))
    equal = solve_sheet([1,-1])
    assert equal[0,0]==equal[1,1] and equal[0,1]!=0
    solve_sheet([2,-3],3,4)
    print("Coupled sheet and trace solve: center and off-center exact")
    print("Center response independent of nonzero current magnitude")
    print("Equal diagonal entries, nonzero mixing:", equal[0,1])
    projection()
