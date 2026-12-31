"""Exact finite tests of local transfer from a positive reciprocal action.

Each test is an affine source two-form vanishing at the mark. The two
source actions use fixed positive matrices, not parameters of a sky fit.
Run with Python and SymPy, keeping assertions enabled.
"""
import sympy as sp

if not __debug__:
    raise RuntimeError("Enable assertions.")

pairs = [(0,1),(0,2),(0,3),(2,3),(3,1),(1,2)]
I, O = sp.eye(3), sp.zeros(3)
W = sp.Matrix([[O,I],[I,O]])
E = [sp.Matrix(4,6,lambda a,b: sp.LeviCivita(k,*pairs[b],a)) for k in range(4)]
t = sp.Symbol("t", real=True)  # squared optical speed
J = sp.Matrix([[O,t*I],[-I,O]])  # v times J_v, so both blocks polynomial
assert J*J == -t*sp.eye(6)


def source_tests(Q):
    # Standard RREF nullspace in ascending order of free columns.
    L = sp.Matrix.hstack(*(e.col_join(e*W*Q) for e in E))
    basis = [u*sp.ilcm(*(x.q for x in u)) for u in L.nullspace()]
    assert len(basis) == 16
    tests = [basis[-7*j % 16]+basis[(1-7*j) % 16] for j in range(9)]
    assert all(L*u == sp.zeros(8,1) for u in tests)
    return tests


def constraints(u):
    # For row-major vec(A), return the matrix of sum_k E_k A u_k.
    return sum((sp.kronecker_product(e,u[6*k:6*k+6,:].T)
                for k,e in enumerate(E)), sp.zeros(4,36))


def verify(qdiag, minor9, rows5, factor5):
    Q = sp.diag(*qdiag)
    assert min(qdiag)>0
    tests = source_tests(Q)
    D = sp.Matrix.vstack(*(constraints(u) for u in tests))
    assert D*sp.eye(6).reshape(36,1) == D*(W*Q).reshape(36,1) == sp.zeros(36,1)
    cols = [i for i in range(36) if i not in (32,35)]
    v9 = D.extract(range(34),cols).det(method="domain-ge")
    assert v9 == minor9 != 0
    print("Q diagonal",qdiag)
    print("Nine-test minor =",v9,"   rank = 34")
    # A fixed optical complex structure permits a five-test certificate.
    L = D[:20,:]
    stacked = L.col_join(L*sp.kronecker_product(J,sp.eye(6)))
    v5 = stacked.extract(rows5,range(36)).det(method="domain-ge")
    assert sp.expand(v5-factor5)==0
    # Prove strict negativity on the two intervals [0,2) and [2,infinity).
    for f in (-v5.subs(t,2+t),-v5.subs(t,2*t/(1+t))*(1+t)**4):
        assert all(x>0 for x in sp.Poly(sp.cancel(f),t).all_coeffs())
    print("Five-test minor =",sp.factor(v5),"   rank = 36 for every t > 0")


if __name__=="__main__":
    verify([1]*6,-16,[i for i in range(37) if i!=32],-64*(t+1)**2*(t*t-t+2))
    verify([1,2,3,4,5,6],-6469632,range(36),
           -262144*(979*t**4+1894*t**3-4169*t**2-5040*t+12960))
