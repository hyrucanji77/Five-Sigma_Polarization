"""Appendix I of What Does a Five-Sigma Polarization Rotation Identify?

Synthetic algebra and boundary work on two four-dimensional meshes.
Run with ordinary Python and SymPy. No sky data, network or inputs.
Canonical two-form order here is 01,02,03,23,31,12. G is Euclidean.
"""
from pathlib import Path
from itertools import product, combinations
import csv
import sympy as S

I = S.eye(3)
pairs = ((0,1),(0,2),(0,3),(2,3),(3,1),(1,2))
u = S.Matrix(S.symbols('e1:4 b1:4',real=True))
e,b = u[:3,:],u[3:,:]
x,y,z = e.dot(e), b.dot(b), e.dot(b)
s,p,q = x+y,2*z,x*y-z*z
F = S.zeros(4)
for (i,j),entry in zip(pairs,u):
    F[i,j],F[j,i] = entry,-entry


def zero(expr):
    for a in expr if isinstance(expr,S.MatrixBase) else [expr]:
        assert S.factor(a)==0,a


def vals(v):
    return dict(zip(u,v))


def work_contrast(cross1,cross2,plus,minus):
    """Four cubic coefficients of normalized outward work in the paper's order."""
    return S.factor((cross1+cross2-plus-minus)/S.Integer(4))


def stress():
    M = F*F.T-s*S.eye(4)/2
    n = S.eye(4)[:,0]
    t = M[1:,0]
    zero(t-e.cross(b))
    zero(M*M-(s*s-p*p)*S.eye(4)/4)
    zero(t.dot(t)-q)
    zero(q-(s*s-p*p)/4+M[0,0]**2)
    N = n*n.T
    K = N*M-M*N
    zero((K.T*K).trace()-2*q)
    chi,fs = S.symbols('chi Fstar',positive=True)
    J = -chi*fs*e
    w = S.Matrix(S.symbols("w:3"))
    zero(-(w.T*(fs*F[1:,1:])*J)[0]-chi*fs**2*w.dot(t))
    L = chi*fs**2*x
    zero(4*L*fs**2*y/(chi*fs**4)-p*p-4*q)
    # Equal oriented invariants in the methods-paper control and its rotation.
    R = S.eye(4)
    R[0,0]=R[2,2]=R[2,0]=1/S.sqrt(2)
    R[0,2]=-R[2,0]
    A = F.subs(vals([1,0,0,2,0,0]))
    B = R*A*R.T
    zero(R.det()-1)
    for m,mag in ((A,0),(B,S.Rational(9,4))):
        v = [m[i,j] for i,j in pairs]
        zero(S.Matrix([s-5,p-4,q-mag]).subs(vals(v)))
    print('Stress square, commutator, oriented current and rotated fixture: exact')


def channels():
    # Equalities for arbitrary mixed internal Hessian and three load vectors.
    a,h,c = [S.Matrix(S.symbols(r+'0:3')) for r in 'ahc']
    d1,d2,d3,d4,d5,d6 = S.symbols("d1:7")
    Dinv = S.Matrix([[d1,d2,d3],[d2,d4,d5],[d3,d5,d6]])
    norm = lambda v: v.dot(Dinv*v)
    W = [-2*norm(v) for v in [a+h,a-h,a+c,a-c]]
    zero(work_contrast(*W)-norm(c)+norm(h))
    # Show the entire kernel of quadratics that vanish on orthonormal pairs.
    # Integer pairs of equal length suffice by homogeneity.
    rows = []
    for E0 in product((-1,0,1),repeat=3):
        E = S.Matrix(E0)
        if not E.dot(E): continue
        for B0 in product((-1,0,1),repeat=3):
            B = S.Matrix(B0)
            if E.dot(B) or E.dot(E)!=B.dot(B): continue
            v = E.col_join(B)
            rows.append([v[i]*v[j] for i in range(6) for j in range(i,6)])
    # Complete the span with 3-4-5 rotations in a coordinate plane.
    for i,j in combinations(range(3),2):
        E = 3*I[:,i]+4*I[:,j]
        B = 5*I[:,3-i-j]
        for v in (E.col_join(B),B.col_join(E)):
            rows.append([v[a]*v[b] for a in range(6) for b in range(a,6)])
    J = S.Matrix(rows)
    assert J.shape==(54,21) and J.rank()==19
    vs = S.Matrix([u[i]*u[j] for i in range(6) for j in range(i,6)])
    zero(J*S.Matrix([[S.expand(a).coeff(mon) for a in (x-y,p)] for mon in vs]))
    Z = S.zeros(3)
    Wedge = Z.row_join(I).col_join(I.row_join(Z))
    zero((Wedge*S.hessian(x-y,u)/2).trace())
    zero((Wedge*S.hessian(p,u)/2).trace()-6)
    print('Independent load identity and quadratic kernel rank 19 of 21: exact')


def completion():
    k,c0,r = S.symbols("k chi0 r",positive=True)
    C = 1+k*y
    # Use an inverse candidate and check it against the full metric.
    G = S.diag(1/C,I+k*b*b.T)
    Ginv = S.diag(C,I-k*b*b.T/C)
    zero(G.det()-1)
    zero(G*Ginv-S.eye(4))
    zero(-(Ginv*F*Ginv*F).trace()/2-s-k*q)
    T = S.symbols("t",real=True)
    f = c0*(S.sqrt(1+k*(T*T*s+k*T**4*q))-1)/k
    zero(f.diff(T,4).subs(T,0)/24+c0*k*(s*s-4*q)/8)
    # Pure b background. Use second derivatives with the feedback included.
    H = c0*(S.sqrt(1+k*s+k*k*q)-1)/k
    M = S.hessian(H,e).subs(vals([0,0,0,r,0,0]))
    zero(M[1,1]/M[0,0]-1-k*r*r)
    zero(M[0,0]*M[1,1]-c0**2)
    # Alternate constrained representation of the same energy.
    U,V,L = S.symbols('X Y Z')
    gram = S.Matrix([[U,L],[L,V]])
    det = (1+k*U)*(1+k*V)-k*k*L**2
    a = S.sqrt(det)*(S.eye(2)+k*gram).inv()
    zero(a.det()-1)
    zero((a*(S.eye(2)+k*gram)).trace()-2*S.sqrt(det))
    zero(a[0,1]+k*L/S.sqrt(det))
    print('Reciprocal metric, quartic energy, transverse ratio, constrained minimum: exact')


def transfer():
    k,m,d,h,r = S.symbols('k m d h r',real=True)
    # m=|B|^2, d=|D|^2, h=D.B and r=a^-4.
    A,L = k*(m-d),k*h
    Q = 1+A*r-L**2*r**2
    Y = 1/S.sqrt(Q)
    y0 = m*r
    z0 = Y*h*r*(1+k*y0)
    x0 = Y**2*(d*r+2*k*h**2*r**2+k*k*h**2*r**2*y0)
    zero((1+k*x0)*(1+k*y0)-k*k*z0**2-Y**2*(1+k*y0)**2)
    zero(-k*z0/(Y*(1+k*y0))+L*r)
    zero(S.diff(-L*r*Y,r)/Y+L*(1+A*r/2)/Q)
    zero(S.expand(Q-(1+k*m*r)**2).coeff(r,2)+L**2+k*k*m**2)
    print('Corrected conserved flux, admittance, affine obstruction and field derivative: exact')


def wedge(a,b):
    return S.Matrix([a[i]*b[j]-a[j]*b[i] for i,j in pairs])


def assemble(M):
    """Map edge integrals to all constant two-form components on each simplex."""
    # Eight free radial edges and 24 oriented edges on the boundary.
    boundary = [(i,j) for i,j in combinations(range(8),2) if i//2!=j//2]
    points = [sgn*M[:,i] for i in range(4) for sgn in (-1,1)]
    # A=1/2 i_X F, hence integral on (v,w) is 1/2 F(v,w).
    trace = S.Matrix.vstack(*[wedge(points[i],points[j]).T/2 for i,j in boundary])
    ref = M.inv().T
    K = S.zeros(8)
    cells=[]
    for signs in product((-1,1),repeat=4):
        ids = [2*j+int(v>0) for j,v in enumerate(signs)]
        dl = [int(signs[j])*ref[:,j] for j in range(4)]
        dl0 = -sum(dl,S.zeros(4,1))
        B = S.zeros(6,32)
        for i in range(4):
            B[:,ids[i]] = 2*wedge(dl0,dl[i])
            for j in range(i+1,4):
                B[:,8+boundary.index((ids[i],ids[j]))] = 2*wedge(dl[i],dl[j])
        zero(B[:,8:]*trace-S.eye(6))
        K += B[:,:8].T*B[:,:8]
        cells.append(B)
    assert K.rank()==7
    # These simplices have equal volume. This is work per background volume.
    RT = sum((B.T for B in cells),S.zeros(32,6))/len(cells)
    zero(RT[:8,:])
    zero(trace.T*RT[8:,:]-S.eye(6))
    return trace,RT


def boundary_work():
    skew = S.Matrix([[100,15,-8,5],[0,92,12,-7],[0,0,108,11],[0,0,0,95]])/100
    tests = [("cross", [1,0,0,0,1,0]), ("dual",[0,1,0,1,0,0]),
             ("plus",[1,0,0,1,0,0]), ("minus",[1,0,0,-1,0,0])]
    # H_4 only. Each specimen has H_2=s/2. The shear model is the stable
    # elimination of one normalized shear and one normalized scalar.
    models = [('fixed',S.Integer(0),0), ('scalar',-s*s/8,0),
              ('shear',-s*s/8-e.cross(b)[2]**2/2,-1),
              ('angular',-((x-y)**2+p*p)/8,1)]
    rows = []
    for name,M in [('regular',S.eye(4)),('affine',skew)]:
        T,RT = assemble(M)
        for model,h4,required in models:
            grad = S.Matrix([h4.diff(a) for a in u])
            W = []
            for label,data in tests:
                v = S.Matrix(data)
                a = T*v
                linear,cubic = RT*v,RT*grad.subs(vals(data))
                zero(linear[:8,:])
                zero(cubic[:8,:])
                zero(a.dot(linear[8:,:])-2)
                w = a.dot(cubic[8:,:])
                zero(w-4*h4.subs(vals(data)))
                W.append(w)
                rows.append([name,model,label,2,w,-w/2,required])
            contrast = work_contrast(*W)
            zero(contrast-required)
            for row in rows[-4:]:
                row[-1] = contrast
    folder=Path(__file__).resolve().parent/'results'
    folder.mkdir(exist_ok=True)
    with (folder/'traction_work.csv').open('w',newline='',encoding='utf-8') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow(('mesh','synthetic_energy','control','linear_work','cubic_work',
                      'R','four_control_contrast'))
        out.writerows(rows)
    print('32 boundary work checks across 2 meshes, 4 synthetic energies, 4 fields: exact')
    print('Contrasts (fixed, scalar, scalar with shear, angular): 0, 0, -1, +1')
    print('No independent constitutive response or measured sky angle used.')


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError('Run without optimization to enable all checks')
    stress()
    channels()
    completion()
    transfer()
    boundary_work()
