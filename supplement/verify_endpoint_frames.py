"""Endpoint calibration and moving magnetic receivers in Appendix W.

Purely symbolic material pullbacks on a flat torus, followed by a separate
two-launch test of the sign contraction. Run with assertions enabled.
"""
import sympy as sp

if not __debug__:
    raise RuntimeError("Enable assertions.")


def mean(a):
    """Exact normalized Fourier zero coefficient in x,y,z."""
    # Each term is a trigonometric polynomial. Write exp(i*x) as X and
    # exp(-i*x) as X**-1, etc., then extract the constant Laurent term.
    X,Y,Z = sp.symbols("X Y Z")
    d = {}
    for v,V in zip((x,y,z),(X,Y,Z)):
        for k in (1,2):
            d[sp.sin(k*v)]=(V**k-V**(-k))/(2*sp.I)
            d[sp.cos(k*v)]=(V**k+V**(-k))/2
    a=sp.expand(a.xreplace(d))
    assert not a.has(x,y,z)
    return sp.expand(a.coeff(X,0).coeff(Y,0).coeff(Z,0))


t,x,y,z,e,b=sp.symbols("t x y z e b",real=True)
g=1+t+t**2
J=sp.Matrix([[0,-1],[1,0]])
dT=2+t**3
shift=sp.Matrix([dT+t*sp.sin(x)*sp.cos(z)+sp.cos(2*z),
                 t**2*sp.sin(x)+sp.cos(y)+t*sp.sin(z),
                 sp.sin(x)+sp.sin(y)*sp.cos(2*z),
                 (1+t)*sp.sin(z)+sp.cos(x)*sp.sin(y)])
coords=(t,x,y,z)
gradient=shift.jacobian(coords)


def frame(sign):
    w=sp.Matrix([sp.cos(z),-sign*sp.sin(z),0])
    assert mean(w.dot(w))==1
    # Order t,x,y,z.  F = dt ^ E + star B, q=1.
    F=sp.zeros(4)
    for r,(i,j) in enumerate(((2,3),(3,1),(1,2))):
        F[0,r+1]=g*e*w[r]
        F[i,j]=b*w[r]
    F=F-F.T
    def deriv(F):
        return F.diff(t)-sign*g*b*F.diff(e)+sign*g*e*F.diff(b)
    # Direct coordinate variation X'^T F(X) X' at a moving endpoint.
    pulled=gradient.T*F+F*gradient+shift[0]*deriv(F)
    for i in range(1,4):
        pulled+=shift[i]*F.diff(coords[i])
    db=mean(w.dot(sp.Matrix([pulled[2,3],pulled[3,1],pulled[1,2]])))
    de=mean(w.dot(sp.Matrix([pulled[0,k] for k in (1,2,3)])))/g
    assert sp.cancel(deriv(db)-sign*g*de)==0
    C=sp.diag(sp.diff(g*dT,t)/g,0)+sign*g*dT*J
    assert (sp.Matrix([de,db])-C*sp.Matrix([e,b])).applyfunc(sp.cancel)==sp.zeros(2,1)
    return C


def skew(A):
    return A[0,1]-A[1,0]


def receiver_test():
    u,v,k=sp.symbols("u v k")
    total=0
    for sign in (-1,1):
        C=frame(sign)
        initial=sp.Matrix([[1,2],[3,-1]])
        # A rational rotation, two linearly independent launch columns.
        R=(3*sp.eye(2)+4*sign*J)/5
        final=R*initial
        B=sp.Matrix([[0,k],[0,0]])
        # Include arbitrary changes of the chosen launch columns.
        A=sp.Matrix([[3,-8],[-2,5]])
        eps=sp.Symbol("eps")
        C0=C.subs(t,0)+sp.diag(5,-1)+u*J
        C1=C.subs(t,1)+sp.diag(-2,3)+v*J
        U0=initial+eps*(A+C0*initial)
        U1=final+eps*(R*A+R*B*initial+C1*final)
        delta=(U1*U0.inv()).diff(eps).subs(eps,0)
        M=R.T*delta
        assert sp.simplify(skew(M)-skew(B)-skew(C1-C0))==0
        total+=skew(M)/2
    assert sp.expand(total)==k-2*(v-u)
    print("Both pullbacks with nonuniform tilt and shear: exact")
    print("Magnetic derivative and normal projection: exact for both signs")
    print("Two independent launches per sign: common sampling motion cancels")
    print("Rotations theta_1 and theta_0 add -2*(theta_1-theta_0)")


if __name__=="__main__":
    receiver_test()
