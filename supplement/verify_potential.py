"""Appendix K. Exact constrained-source and phase-gradient tests.

Run with Python 3 and SymPy, without -O. All controlled examples use exact
rational inputs. No observed rotation or fitted constitutive law enters.
Optional source cross-check uses the archived prototype as data only.
"""
import ast
import csv
import hashlib
from itertools import product
from pathlib import Path
import sympy as S

BASE = Path(__file__).resolve().parent
ZERO = S.Integer(0)
ONE = S.Integer(1)


def check(x):
    for t in x if isinstance(x, S.MatrixBase) else [x]:
        assert S.simplify(t) == 0, t


def archived_diagnostic():
    path = BASE/'source'/'reciprocal_foam_2d_prototype.py'
    if path.exists():
        blob = path.read_bytes()
        assert hashlib.sha256(blob).hexdigest() == (
            'c9f1c15b2481b34e4b268ffbc4f6a274bf8a0635ccfadc2232390a7be57f1ba6')
        tree = ast.parse(blob.decode())
        main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'main')
        values = {n.targets[0].id: S.Rational(str(n.value.value)) for n in main.body
                  if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)
                  and isinstance(n.value, ast.Constant) and type(n.value.value) in (int, float)}
        assert [values[k] for k in ('eps', 'sigma', 'c_b', 'c_n')] == [
            S.Rational(21, 500), 1, S.Rational(7, 10), S.Rational(9, 20)]
        print("Archived prototype: original hash and constants verified without running it")
    else:
        print("Optional archived prototype absent. Using the printed constants only.")
    p = S.symbols('phi', real=True)
    eps, cb = S.Rational(21,500), S.Rational(7,10)
    W = (p*p-1)**2/4
    c = cb*(1-p*p)**2/2
    check(W/eps-S.Rational(2500,147)*c)
    for sign in [-1,1]:
        check(c.subs(p,sign))
        check(c.diff(p).subs(p,sign))
        check(W.diff(p,2).subs(p,sign)/eps-S.Rational(1000,21))
    print("2-D diagnostic: well curvature 1000/21, V slope 2500/147, interior curvature 0")
    print("At both pure phases the diagnostic weight and its phase derivative vanish")


def volume_controls():
    c,c0,L,y = S.symbols('c c0 L y', positive=True)
    p = S.symbols('phi',real=True)
    W = (p*p-1)**2/4
    for j in (1,2):
        a = j*(p*p-1)
        u = S.sqrt(1+a*a)+a
        chi = c0*u**2
        k = 8*j*j*c0/L
        check(u*(S.sqrt(1+a*a)-a)-1)
        check(chi-c0-2*a*c0*u)
        check((2*a*c0*u)**2-2*k*chi*L*W)
        for sign in [-1,1]:
            check(chi.subs(p,sign)-c0)
        check(chi.diff(p).subs(p,1)-4*j*c0)
        U = (c-c0)**2/(2*k*c)
        check(U.diff(c,2).subs(c,c0)-1/(k*c0))
        check(U.diff(c,3).subs(c,c0)+3/(k*c0**2))
        check(U.diff(c).subs(c,c0/S.sqrt(1+k*y))+y/2)
        check((chi.diff(p).subs(p,1))**2/(L*W.diff(p,2).subs(p,1))-k*c0)
        print(f"Well control {j}: V'' chi0^2/L = {S.factor(U.diff(c,2).subs(c,c0)*c0**2/L)}, "
              f"conditional xi2 L/chi0 = {S.factor(-k*L/(2*c0))}")
    # Series pair with internal field redistribution, unit mean drop.
    z,b = S.symbols("z b")
    cost=2*((1+z)*b**2+(1-b)**2)
    bs=S.solve(cost.diff(b),b)[0]
    C=S.factor(cost.subs(b,bs))
    V=S.factor(S.solve(C-c,z)[0]**2/2)
    v=1/C.diff(z).subs(z,0)
    check(V.diff(c,2).subs(c,1)-4)
    check(V.diff(c,3).subs(c,1)-24)
    check(C.diff(z,2).subs(z,0)*v**2+cost.diff(b,2).subs(z,0)*(v*bs.diff(z).subs(z,0))**2)
    check(V.diff(c,3).subs(c,1)+3*V.diff(c,2).subs(c,1)*C.diff(z,2).subs(z,0)*v**2)
    print("Series pair: second/third derivatives 4, 24. Required third derivative -12")


def mesh(name,B):
    # Continuous piecewise-affine phase on the sixteen simplices.
    # Mass and gradient stiffness divided by total physical volume.
    H = B.inv().T
    M, Sg = S.zeros(9), S.zeros(9)
    for signs in product((-1,1), repeat=4):
        ids = [0]+[1+2*i+int(signs[i]>0) for i in range(4)]
        P = S.eye(9)[:,ids]
        outer = H*S.diag(*signs)
        G = (-outer*S.ones(4,1)).row_join(outer)
        M += P*(S.eye(5)+S.ones(5))*P.T/480
        Sg += P*G.T*G*P.T/16
    ones=S.ones(9,1)
    m=M*ones
    T=(H.T*H).trace()
    check(ones.dot(m)-1)
    check(Sg*ones)
    check(Sg[0,0]-T)
    check(m[0]-ONE/5)
    check(M[0,0]-ONE/15)
    rows=[]
    for tag,r in [('mass',ZERO),('unit',ONE)]:
        A=M+r*Sg
        assert A.is_positive_definite
        # Three separate admissible spaces. Same energy and field normalization.
        conditions={'free':S.zeros(0,9),'fixed_mean':m.T,'pinned_boundary':S.eye(9)[1:,:]}
        for mode,J in conditions.items():
            bordered=A.row_join(J.T).col_join(J.row_join(S.zeros(J.rows)))
            rhs=m.col_join(S.zeros(J.rows,1))
            sol=bordered.inv()*rhs
            w=sol[:9,:]
            check(bordered*sol-rhs)
            check(J*w)
            R=m.dot(w)
            expected={'free':1,'fixed_mean':0,'pinned_boundary':(ONE/25)/(ONE/15+r*T)}
            check(R-expected[mode])
            if R:
                v=w/R
                check(m.dot(v)-1)
                check(v.dot(A*v)-1/R)
            rows.append((name,tag,mode,T,r,R,format(float(R),'.12g'),1/R if R else 'undefined'))
    print(f"{name}: trace {T} = {float(T):.10f}, unit pinned ratio {float(rows[-1][5]):.10f}")
    return rows


def gradients():
    r,a,h,g,c0,l,b=S.symbols("R a h g chi0 ell b",positive=True)
    def lap(f): return S.diff(f,r,2)+S.diff(f,r)/r
    for j in range(5):
        f=r**-2
        for _ in range(j):
            f=lap(f)
        check(f-4**j*S.factorial(j)**2*r**(-2-2*j))
    f=b-c0*l/(2*r*r)
    check(h*f-a*lap(f)+g*g/(2*r**2)-(h*b+(g*g-h*c0*l)/(2*r**2)+2*a*c0*l/r**4))
    u=-g/(2*h*r*r)
    check(h*u-a*(lap(u)+2*g/(h*r**4))+g/(2*r**2))
    D=S.Matrix([[3,1],[1,2]])
    A=S.diag(1,2)
    q=S.Matrix([1,0])
    X=S.symbols('X')
    R=q.dot((D-X*A).inv()*q)
    check(R.subs(X,0)-S.Rational(2,5))
    check(R.diff(X).subs(X,0)-q.dot(D.inv()*A*D.inv()*q))
    assert R.diff(X).subs(X,0)>0
    print("Radial gradient obstruction, compensation by normal curvature and two-field test: exact")


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError("Run without -O")
    archived_diagnostic()
    volume_controls()
    gradients()
    skew=S.Matrix([[100,15,-8,5],[0,92,12,-7],[0,0,108,11],[0,0,0,95]])/100
    rows = mesh('regular',S.eye(4))+mesh('affine',skew)
    path = BASE/'results'/'potential_controls.csv'
    path.parent.mkdir(exist_ok=True)
    with path.open('w',newline='',encoding='utf8') as f:
        out=csv.writer(f,lineterminator='\n')
        out.writerow(('mesh','control','restriction','trace','gradient_over_mass',
                      'relative_susceptibility','decimal','relative_curvature'))
        out.writerows(rows)
    print("12 exact mesh controls. No calibrated physical curvature is supplied.")

