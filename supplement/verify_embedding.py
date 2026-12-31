"""Exact checks of Appendix J. Inputs are synthetic or symbolic.
Python 3 and SymPy, no network or external inputs. Run without -O.
The pitch is varied to test identifiability, never fitted to a sky angle.
"""
import csv
from pathlib import Path
import sympy as s


def check(expr):
    for v in expr if isinstance(expr, s.MatrixBase) else [expr]:
        assert s.factor(s.trigsimp(v)) == 0, v


def geometry():
    R,t = s.symbols("R t",positive=True)
    P,Z,a = s.symbols("P Z a",real=True)
    lam = 1 + a**2*t**2/R**2
    X = s.Matrix([a*t*P,R*s.cos(P),R*s.sin(P),Z])
    var = R,P,Z
    J = X.jacobian(var)
    g = (J.T*J).applyfunc(s.trigsimp)
    n = s.Matrix([1,a*t*s.sin(P)/R,-a*t*s.cos(P)/R,0])/s.sqrt(lam)
    check(n.dot(n)-1)
    check(J.T*n)
    check(g-s.diag(1,R**2*lam,1))
    II = (-J.T*n.jacobian(var)).applyfunc(s.trigsimp)
    check(II-II.T)
    S = g.inv()*II
    check(S.trace())
    check((S*S).trace()-2*a**2*t**2/(R**4*lam**2))
    # Compare the intrinsic curvature of dR^2 + L(R)^2 dphi^2 to Gauss.
    L = s.sqrt(g[1,1])
    check(-L.diff(R,2)/L-S[:2,:2].det())
    # Hodge of B=t dZ wedge dR/R on the graph.
    check(g[1,1]*t/(R*s.sqrt(g.det()))-s.sqrt(lam)*t)
    print("Graph pullback, unit normal, second form, Gauss and magnetic Hodge: exact")

    # Original material coframe. The shift changes under changing b.
    e = s.Matrix(s.symbols("e1:4"))
    b = s.Matrix(s.symbols("b1:4"))
    F = s.zeros(4)
    for (i,j),f in zip([(0,1),(0,2),(0,3),(2,3),(3,1),(1,2)],list(e)+list(b)):
        F[i,j],F[j,i] = f,-f
    P = s.eye(4)
    P[0,1:] = a*b.T
    G = P.T*P
    check(G.det()-1)
    check(G.inv()[0,0]-1-a*a*b.dot(b))
    Fa = P.inv().T*F*P.inv()
    check(Fa[0,1:].T-e)
    check((Fa.T*Fa).trace()/2-e.dot(e)-b.dot(b)-a*a*e.cross(b).dot(e.cross(b)))
    check(P.inv().T*(P.T*F*P)*P.inv()-F)
    print("Translated graph, shifted norm and passive pullback control: exact")


def carrier():
    t,R,a,k = s.symbols("t R a k",positive=True)
    y = t**2/R**2
    L = 1+a**2*y
    f = (1+k*y)**(-s.Rational(1,2))
    J = t*s.diff(f*s.sqrt(L),R)
    check(J.subs(a,s.sqrt(k)))
    check(s.limit(J/t**3,t,0)-(k-a**2)/R**3)
    Pww = t*s.diff(f,R)/(R*L*f)
    check(Pww.subs(a,s.sqrt(k))-k*t**3/(R**4*(1+k*y)**2))
    # Normal-normal Hessian independently from the cylindrical connection.
    # tau, R, phi; P_w vanishes at w=0 and P_R=-t/R.
    grad = s.Matrix([1,0,-a*t/R**2])
    H = s.Matrix([[Pww,0,-a*t*Pww],[0,t/R**2,0],
                  [-a*t*Pww,0,a*a*t*t*Pww-t]])
    jet = grad.dot(H*grad)/L
    check(jet-L*Pww+a*a*t**3/(R**4*L))
    check(R*s.sqrt(L)*f*jet-J)
    print("Cubic current, two normal derivatives and exact projected bulk jet: exact")

    # Independent cubic expansion of the local magnetic bulk solution.
    # f_aux solves (1+v^2) f''+5v f'+4f=0, so R^-2 f(w/R) is harmonic.
    v = s.symbols("v",real=True)
    aux = 1/(1+v*v)-v*s.asinh(v)/(1+v*v)**s.Rational(3,2)
    check((1+v**2)*aux.diff(v,2)+5*v*aux.diff(v)+4*aux)
    check(aux.subs(v,0)-1)
    check(aux.diff(v).subs(v,0))
    check(aux.diff(v,2).subs(v,0)+4)
    # P=-t log R+k t^3(1-aux(w/R))/(4R^2). The term from Lambda-1
    # first enters at t^5. At cubic order only f'(0)=-k/2 survives.
    check(s.diff(R*s.diff(k/(4*R**2),R),R)/R
          +s.diff(R*(-k/(2*R**2))*(-1/R),R)/R)
    print("Explicit analytic series through cubic order for arbitrary tilt: exact")



def constrained_energy():
    c,c0,k,y,A = s.symbols('c c0 k y A',positive=True)
    B = s.symbols('B',real=True)
    V=(c-c0)**2/(2*k*c)
    root=c0/s.sqrt(1+k*y)
    check(V.diff(c).subs(c,root)+y/2)
    check(V.diff(c,2)-c0**2/(k*c**3))
    check((3*V.diff(c,2)+c0*V.diff(c,3)).subs(c,c0))
    # Derive the two derivatives from the constrained stationarity equation.
    P,Q = s.symbols('P Q',real=True)
    delta=P*y+Q*y**2/2
    force=A*delta+B*delta**2/2+y/2
    coeffs=s.solve([force.diff(y,n).subs(y,0) for n in [1,2]],[P,Q],dict=True)[0]
    prod=((1+delta.subs(coeffs)/c0)*s.sqrt(1+y/(A*c0)))
    check(prod.diff(y).subs(y,0))
    check(prod.diff(y,2).subs(y,0)+(3+c0*B/A)/(4*(A*c0)**2))
    check(prod.diff(y,2).subs({y:0,B:-3*A/c0}))
    check(prod.diff(y,2).subs({y:0,B:0})+3/(4*(A*c0)**2))
    print("Constrained potential, equilibrium derivative and fifth-order current: exact")



def normal_generator():
    e = s.Matrix(s.symbols("e1:4"))
    b = s.Matrix(s.symbols("b1:4"))
    x,y,z = e.dot(e),b.dot(b),e.dot(b)
    q = x*y-z**2
    w,wp = s.symbols("w wp")
    # Differentiation at a freely prescribed 1-jet of the strain.
    E = e+w*s.Matrix([q.diff(v) for v in e])/2
    H = b+w*s.Matrix([q.diff(v) for v in b])/2+wp*q*b
    factor = 1+w*(x+y+w*q)+(1+w*y)*wp*q
    check(E.cross(H)-factor*e.cross(b))
    N,M = s.symbols("N M")
    U,V = [s.Matrix(s.symbols(prefix+"1:4")) for prefix in ("u","v")]
    check(M*e.dot(U.cross(b))-N*e.dot(V.cross(b))-(N*V-M*U).dot(e.cross(b)))
    k = s.symbols('k',positive=True)
    check(factor.subs({w:k,wp:0})-(1+k*(x+y)+k*k*q))
    # The alternative energy satisfies the momentum identity but differs off axis.
    other = (s.sqrt((1+k*x)*(1+k*y))-1)/k
    ea = s.Matrix([other.diff(v) for v in e])
    ha = s.Matrix([other.diff(v) for v in b])
    check(ea.cross(ha)-e.cross(b))
    print("Local Hamiltonian bracket, sign, full matching and counterexample: exact")


def waves():
    f,d,L,Y,k,l = s.symbols('f d L Y k l',positive=True)
    A,C = s.diag(f*L,f*L,f),s.diag(f,f,f+2*Y*d)
    I = s.eye(3)
    for axis,expected in [(2,[f**2*L,f**2*L]),(0,[f**2,f*L*(f+2*Y*d)])]:
        R = s.Matrix.hstack(*[I[:,axis].cross(I[:,j]) for j in range(3)])
        B = -R*C*R*A
        v = s.symbols('v')
        check(B.charpoly(v).as_expr()-v*(v-expected[0])*(v-expected[1]))
    U = (1+k*Y)**(-s.Rational(1,2))
    check(U/(U+2*Y*U.diff(Y))-1-k*Y)
    check(s.diff(U**2*(1+l*Y),Y).subs(Y,0)-l+k)
    check(s.diff(U*(1+l*Y)*(U+2*Y*U.diff(Y))-U**2,Y).subs(Y,0)-l+k)
    check(L-1/L-(L-1)*(L+1)/L)
    # Full six-component Hessian on the pure magnetic axis for the matched energy.
    v = s.Matrix(s.symbols("a:6"))
    e,b = v[:3,:],v[3:,:]
    full = (s.sqrt(1+k*v.dot(v)+k*k*e.cross(b).dot(e.cross(b)))-1)/k
    axis = dict(zip(v,[0,0,0,0,0,s.sqrt(Y)]))
    M = s.hessian(full,v).subs(axis)
    check(M-s.diag(A,C).subs({L:1+k*Y,f:U,d:U.diff(Y)}))
    print("Six-component Hessian, both propagation directions and inverse metric ratio: exact")


def table():
    Y = s.symbols("y",nonnegative=True)
    rows=[]
    for label,F,L in [('frozen',s.Integer(1),s.Integer(1)),
                      ('fixed_metric',1/s.sqrt(1+Y),s.Integer(1)),
                      ('matched',1/s.sqrt(1+Y),1+Y),
                      ('same_slope_only',1/s.sqrt(1+Y),1+Y/(1+Y))]:
        g = s.diff(F,Y)
        values = [L, F**2*L, g/F+L.diff(Y)/(2*L), F**2,
                  F*L*(F+2*Y*g), 1/L, s.diff(s.cancel((L-1)/Y),Y)]
        if label in ('matched','frozen'):
            check(values[1]-1)
            check(values[2])
            check(values[4]-values[3])
        if label=='same_slope_only':
            check(values[2].subs(Y,0))
            assert values[2].subs(Y,1)!=0 and values[-1].subs(Y,0)!=0
        for y in [0,s.Rational(1,16),s.Rational(1,4),s.Rational(1,2),1]:
            rows.append([label,y]+[s.factor(v.subs(Y,y)) for v in values])
    out=Path(__file__).resolve().parent/"results"
    out.mkdir(exist_ok=True)
    with (out/"embedding_controls.csv").open("w",newline="",encoding="utf-8") as fp:
        writer=csv.writer(fp,lineterminator="\n")
        writer.writerow(["synthetic_rule","y","lambda","parallel_speed_squared",
                         "log_product_derivative","transverse_1_squared",
                         "transverse_2_squared","induced_metric_speed_ratio",
                         "graph_integrability_residual"])
        writer.writerows(rows)
    print("20 exact synthetic rows, including equal-slope and unequal-transfer controls.")
    print("No physical slope, measured rotation or cosmological profile supplied.")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Run without -O to enable all checks")
    geometry()
    carrier()
    constrained_energy()
    normal_generator()
    waves()
    table()
