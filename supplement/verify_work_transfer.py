"""Exact checks for the mixed work calculation and the constraint count."""
import sympy as sp

p = sp.symbols("p", real=True)
I, O = sp.eye(3), sp.zeros(3)
def blocks(a, b, c, d):
    return a.row_join(b).col_join(c.row_join(d))

def check(expr):
    assert all(sp.cancel(t) == 0 for t in expr)

# Noncommuting blocks, with p-dependent mixing and calibration kept fixed.
a = 3
V = sp.Matrix([[1, p, 1], [0, 2, p], [0, 0, 3]])
A = V.T * V
N = sp.Matrix([[p, 1, 2], [1, 0, -p], [0, p, 1]])
Ai = A.inv()
S = Ai * N
R = blocks(A, N, N.T, 4*I+N.T*S)
U = blocks(a*Ai, -S, O, I)
dA = sp.diag(1, 2, 3) + p*(V+V.T)
dN = V + p*N.T
dC = (2+p)*I
Q = R + blocks(dA, dN, dN.T, dC)
check(U.T * R * U - blocks(a*a*Ai, O, O, 4*I))
M = a*Ai*(dN - dA*S)
Mp = a*Ai*(dN.diff(p) - dA.diff(p)*S -
           dA*Ai*(N.diff(p) - A.diff(p)*S)) - Ai*A.diff(p)*M
direct = (U.T * Q * U)[:3, 3:]
check(direct - M)
check(direct.diff(p) - Mp)
print("Anisotropic congruence, mixed block and derivative: exact")

# A moving constraint, with independent preparation and two probe directions.
e, b, z, h, t = sp.symbols("e b z h t")
x, y = sp.Matrix([p, e, b]), sp.Matrix([z, h, t])
allvars = x.col_join(y)
L = (1+p)*z*z/2 + (2+p)*h*h/2 + (e+p*b)*z + b*h + t*(z+p*h-p*b-e)
H = sp.hessian(L, allvars)
Y = -H[3:, 3:].inv()*H[3:, :3]
lift = sp.eye(3).col_join(Y)
stationary = sp.solve([L.diff(v) for v in y], list(y), dict=True)[0]
Lred = L.subs(stationary, simultaneous=True)
mark = {k: 0 for k in [e,b,z,h,t]}
lifted = sum((H.diff(v)*lift[i,0] for i,v in enumerate(allvars)), sp.zeros(6))
check((lift[:,1].T*lifted*lift[:,2]).subs(mark) -
      sp.Matrix([[sp.diff(Lred, p, e, b).subs(mark)]]))
print("Stationary third derivative, moving constraint: exact")

# Stable relaxation with a vanishing first derivative at matching.
T = (p*I).row_join(p*p*I)
corr = -T.T*T
check(corr.diff(p).subs(p, 0))
assert sp.trace(corr[:3, 3:])/3 == -p**3
print("Stable exchange: mixed work = -p**3, derivative at zero = 0")

# Three probe-dependent constraints, unit reference work.
H = blocks(I, I, I, O)
for sign in (1, -1):
    T = blocks(I, O, O, -sign*p*I)
    corr = -T.T*H.inv()*T
    check(corr - blocks(O, sign*p*I, sign*p*I, p*p*I))
    assert corr.diff(p).subs(p, 0).eigenvals() == {-1: 3, 1: 3}
    assert sp.trace(corr[:3, 3:].diff(p))/3 == sign
    print(f"Three moving constraints: mixed slope = {sign:+d}, inertia = (3,3,0)")
