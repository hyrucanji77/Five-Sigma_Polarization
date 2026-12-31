"""Appendix P. Signed derivatives, constrained response and scalar media.
Run normally with Python and SymPy. All assertions use exact arithmetic.
The patterns below are test functions. They are not fitted source profiles.
"""
from itertools import combinations, permutations, product
from functools import lru_cache
import csv
from pathlib import Path
import sympy as s

OUT = Path(__file__).resolve().parent / 'results'
PAIRS = list(combinations(range(4), 2))
W = s.Matrix(6, 6, lambda i, j: s.LeviCivita(*PAIRS[i], *PAIRS[j]))
assert W == W.T and W*W == s.eye(6)


def check(A):
    for a in A if isinstance(A, s.MatrixBase) else [A]:
        assert s.cancel(a) == 0, a


def project(Q):
    return s.cancel((W*Q).trace()/6)


def wedge(v, w):
    return s.Matrix([v[i]*w[j]-v[j]*w[i] for i, j in PAIRS])


def compound(G):
    return s.Matrix.hstack(*(wedge(G[:, i], G[:, j])
                             for i, j in combinations(range(G.cols), 2)))


def save(name, rows):
    OUT.mkdir(exist_ok=True)
    with (OUT/name).open('w', newline='', encoding='utf-8') as f:
        csv.writer(f, lineterminator='\n').writerows(rows)


def local():
    # Six self-dual and anti-self-dual tests of a generic symmetric Hessian.
    Q = s.zeros(6)
    for i, j in combinations(range(7), 2):
        Q[i, j-1] = Q[j-1, i] = s.Symbol('Q%d%d' % (i, j-1))
    pair = s.zeros(2, 1)
    for r, sign in enumerate([1, -1]):
        for i in range(3):
            u = (s.eye(6)+sign*W)[:, i]/s.sqrt(2)
            pair[r] += u.dot(Q*u)
    check((pair[0]-pair[1])/6-project(Q))
    x = s.Symbol('x')
    G = s.Matrix([[1,x,2,0],[1,3,2,1],[0,1,3,x],[0,0,1,2]])
    A = compound(G)
    check(A.T*W*A-G.det()*W)
    check(project(A*A.T))
    check(project(A*s.diag(-1,-1,-1,1,1,1)*A.T))
    T = compound(G[:, :3])
    N = A[:, :3]
    check(T.T*W*T)
    check(N.T*W*N)
    # Two planes can give a nonzero signed projection.
    w = s.Matrix(s.symbols('u:6'))
    u = s.zeros(4)
    for value, (i, j) in zip(W*w, PAIRS):
        u[i, j], u[j, i] = value, -value
    b, d = s.symbols('b d')
    n, m = s.eye(4)[:, 0], s.Matrix([b, d, 0, 0])
    J = s.Matrix.hstack(n, m, u.T*n, u.T*m).det()
    check(J+d*d*(-w[1]*w[4]+w[2]*w[3]))
    check(project(s.hessian(J, list(w)))+2*d*d/3)
    print('Signed projections, metric sectors, one plane and two planes: exact')


def reaction():
    H = s.Matrix([[4,1,1],[1,3,0],[1,0,2]])
    L = s.Matrix([[1,2,1],[0,1,-1]])
    B = H.row_join(L.T).col_join(L.row_join(s.zeros(2)))
    M = L*H.inv()*L.T
    a = s.Matrix(s.symbols('a:5'))
    b = s.Matrix(s.symbols('b:5'))
    c, k, co, h = a[:3, :], a[3:, :], b[:3, :], b[3:, :]
    eye = s.eye(3)
    check(a.dot(B.inv()*b)-c.dot(H.inv()*co)
          +(k-L*H.inv()*c).dot(M.inv()*(h-L*H.inv()*co)))
    p = s.Matrix([1,2,0,0,-2])
    q = s.Matrix([3,-1,2,1,0])
    check((a+B*p).dot(B.inv()*(b+B*q))-a.dot(B.inv()*b)
          -p.dot(b)-q.dot(a)-p.dot(B*q))
    R = s.Matrix([[1,2],[0,3]])
    check((R*h).dot((R*M*R.T).inv()*R*(k-L*H.inv()*c))
          -h.dot(M.inv()*(k-L*H.inv()*c)))
    # Deficit in the bound for three distinct diagonal reactions.
    d = s.Matrix([1,3,-2])
    m = sum((eye[:, i] for i in range(3)), s.zeros(3,1))/3
    v = sum((eye[:, i]-m).dot(eye[:, i]-m) for i in range(3))/3
    proj = eye-d*d.T/d.dot(d)
    check(d.dot(d)-d.dot(m)**2-d.dot(d)*(v+m.dot(proj*m)))
    # Scalar source coordinate r, signed source p=2z and optical p_o.
    z, po = s.symbols('z po')
    for j in [0,-2]:
        r = j*z+po/2
        work = r*r/2+r*z
        check(work.subs(po,0))
        xi = -s.diff(work,z,po)
        assert xi == -s.Rational(1+j,2)
        print('Fixed c_r=1, h_r=-1, k_r=%d, test xi_2=%s' % (-j,xi))
    print('Bordered formula, change of variables, row covariance and deficit: exact')


def mesh():
    x = s.Symbol('x')
    signs = list(product([-1,1], repeat=4))
    matrices = []
    for sig in signs:
        D = s.zeros(6,8)
        for i,t in enumerate(sig):
            D[:, 2*i+int(t>0)] = 2*wedge(-s.Matrix(sig), t*s.eye(4)[:,i])
        check(D*s.ones(8,1))
        matrices.append(D[:, :7])
    def blocks(ids):
        C = [1+x*int(i in ids) for i in range(16)]
        A = sum((w*D.T*D for w,D in zip(C,matrices)), s.zeros(7))
        B = sum((w*D for w,D in zip(C,matrices)), s.zeros(6,7))
        return A,B
    ids = {0,1,2,5}
    A,B = blocks(ids)
    assert A.subs(x,0).is_positive_definite
    check(B.subs(x,0))
    Q = ((1+x/4)*s.eye(6)-B*A.inv(method='DM')*B.T/16).applyfunc(s.cancel)
    theta = s.factor(project(Q))
    check(theta-x**5*(48+9*x-x*x)/(16*(x+4)*(11*x*x+144*x+288)*
                                        (15*x**3+172*x*x+576*x+576)))
    assert s.limit(theta/x**5,x,0)==s.Rational(1,221184)
    assert theta.subs(x,1)==s.Rational(7,5931770)
    assert theta.diff(x).subs(x,1)==s.Rational(636055763,140743581331600)
    Ar, Br = blocks({i^1 for i in ids})
    R = compound(s.diag(1,1,1,-1))
    Qr = (1+x/4)*s.eye(6)-Br*Ar.inv(method='DM')*Br.T/16
    check(Qr-R*Q*R.T)
    check(project(Qr)+theta)
    # Direct stationary systems and recovery by the 21 scalar work values.
    rows = [['contrast','signed_level','signed_derivative','mirror_level',
             'mirror_derivative','anisotropy_squared']]
    for t in [s.Rational(-1,2),0,s.Rational(1,4),s.Rational(1,2),1,2]:
        Z = -A.subs(x,t).inv()*B.subs(x,t).T
        lifts = [s.eye(6)+D*Z for D in matrices]
        Q0 = sum(((1+t*int(i in ids))*P.T*P for i,P in enumerate(lifts)),s.zeros(6))/16
        Qprime = sum((lifts[i].T*lifts[i] for i in ids),s.zeros(6))/16
        check(Q0-Q.subs(x,t))
        check(project(Qprime)-theta.diff(x).subs(x,t))
        def work(u):
            return u.dot(Q0*u)/2
        e = s.eye(6)
        diagonal = [work(e[:,i]) for i in range(6)]
        Qtest = s.diag(*(2*t0 for t0 in diagonal))
        for i,j in combinations(range(6),2):
            Qtest[i,j]=Qtest[j,i]=work(e[:,i]+e[:,j])-diagonal[i]-diagonal[j]
        check(Qtest-Q0)
        anis = Q0-Q0.trace()*e/6-project(Q0)*W
        rows.append([t,project(Q0),project(Qprime),-project(Q0),-project(Qprime),
                     (anis.T*anis).trace()])
    save('signed_cell.csv',rows)
    scale = s.cancel(Q.trace()/6).subs(x,1)
    sensitivity = theta.diff(x).subs(x,1)/scale
    print('Half-sum at x=1: scalar coefficient and conditional contrast sensitivity:',scale,sensitivity)
    y = s.Symbol('y')
    pair_n = (theta.subs(x,1+y)-theta.subs(x,1-y))/2
    check(pair_n.subs(y,0))
    check(pair_n.diff(y).subs(y,0)/scale-sensitivity)
    print('Regular mesh signed level:',theta)
    print('At unit contrast, signed level and derivative:',*rows[-2][1:3])
    # Project a generic symmetric matrix by the proper signed permutations.
    V = s.Matrix(6,6,lambda i,j:s.Symbol('v%d%d'%(min(i,j),max(i,j))))
    average=s.zeros(6)
    count=0
    for perm in permutations(range(4)):
        for sig in signs:
            G=s.eye(4)[:,list(perm)]*s.diag(*sig)
            if G.det()==1:
                U=compound(G)
                average+=U.T*V*U
                count+=1
    assert count==192
    check(average/count-V.trace()*s.eye(6)/6-project(V)*W)
    print('Reflection, stationary work, envelope derivative and 192 rotations: exact')

@lru_cache(None)
def exact_projection(k):
    if not any(k):
        return s.zeros(6)
    v = s.Matrix(k)
    X = s.Matrix.hstack(*(wedge(v,s.eye(4)[:,i]) for i in range(4)))
    P = X*X.T/v.dot(v)
    check(P*P-P)
    check(P*W*P)
    return P


def periodic():
    waves = [(1,0,0,0),(1,1,0,0),(0,1,1,0),(0,0,1,1),(-2,-2,-2,-1)]
    G = s.Matrix(waves)
    assert G.rank()==4 and s.ones(1,5)*G==s.zeros(1,4)
    zero = (0,0,0,0)
    def plus(a,b):
        return tuple(x+y for x,y in zip(a,b))
    rows = [['order','signed_trace_over_6']]
    for order in permutations(range(5)):
        q = zero
        T = s.eye(6)
        for i in order[:-1]:
            q = plus(q,waves[i])
            T = exact_projection(q)*T
        assert plus(q,waves[order[-1]])==zero
        rows.append(['-'.join(str(i+1) for i in order), project(T)])
    save('signed_paths.csv',rows)
    fifth = 2*sum(row[1] for row in rows[1:])
    assert fifth == -s.Rational(58,1755), fifth
    # Independent convolution including both signs and repeated modes.
    modes = waves+[tuple(-v for v in p) for p in waves]
    dp = {zero:s.eye(6)}
    closed=[]
    for n in range(1,6):
        out={}
        for k,T in dp.items():
            for p in modes:
                j=plus(k,p)
                if n==5 and j!=zero:
                    continue
                if n==4 and j not in modes+[zero]:
                    continue
                out[j]=out.get(j,s.zeros(6))+T
        closed.append((-1)**(n-1)*project(out.get(zero,s.zeros(6))))
        if n<5:
            dp={k:exact_projection(k)*T for k,T in out.items() if k!=zero}
    assert closed==[0,0,0,0,fifth], closed
    print('Periodic cell convolution, orders 1 through 5:',closed)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Run with assertions enabled')
    local()
    reaction()
    mesh()
    periodic()
    print('All checks passed. No physical optical coupling or fitted angle used.')
