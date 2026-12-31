"""Six current-free optical tangents in the normalized curl chart.

The material coefficient is computed from the S.6 test specimen at s=1.
The three discrete shifts test identifiability. No observed angle is used.
Run this file with assertions enabled. It uses SymPy and the standard library.
"""
from pathlib import Path
import csv
import sympy as sp

if not __debug__:
    raise RuntimeError("Enable assertions")

M, Q = sp.Matrix, sp.Rational
t = sp.symbols("t", real=True)
C, S = sp.cos(t), sp.sin(t)
end = sp.pi/4
P = t/end
J = M([[0, 1], [-1, 0]])
T = sp.sqrt(2)
E = sp.eye(3)


def same(a, b):
    test = a-b
    if not isinstance(test, sp.MatrixBase):
        test = M([test])
    assert all(sp.simplify(sp.trigsimp(x)) == 0 for x in test), test


def tensor(x):
    return sp.kronecker_product(x, E)


def baseline(sig):
    return M([C-sig*S, C+sig*S])


def reading_test():
    # Check the two convolution kernels including arbitrary independent speed
    # and log-admittance variations. Endpoint geometry adds no terms because
    # the relevant unperturbed rows vanish there.
    j = {}
    endpoint = {}
    y, g, c = sp.symbols('y g c')
    for sig in (1,-1):
        x = baseline(sig)
        e, b = x
        rot = sp.eye(2)*sp.cos(end-t)-sig*J*sp.sin(end-t)
        j[sig] = rot*M.hstack(M([b,0]), M([-e,0]), -sig*J*x)
        de, db = sp.symbols('de%d db%d' % (sig, sig))
        e0, b0 = x.subs(t, end)
        endpoint[sig] = (de+g*e0, db, db+(y+g)*b0+c*e0, -de-y*e0+c*b0)
    same((j[1][0,:]-j[-1][1,:])/T, M([[1, -sp.cos(2*t), 0]]))
    dx = (endpoint[1][0]-endpoint[-1][1])/T
    dz = (endpoint[-1][2]+endpoint[1][3])/T
    same((dx+dz)/2, c)
    print("Endpoint kernels for signed, log-admittance and speed variations: 1, -cos(2t), 0.")


def linear_profile():
    # Unit signed slope, zero admittance and cone tangents, P(t)=t/(pi/4).
    # Verify the closed-amplitude solution throughout the optical chart.
    xs, fs, hs, rs = [], [], [], []
    for sig in (1, -1):
        x = baseline(sig)
        f = M([S+t*C+sig*t*S, sig*t*S+S-t*C])/(2*end)
        h = J*f+P*x
        same(f.subs(t,0), sp.zeros(2,1))
        same(h.subs(t,0), sp.zeros(2,1))
        same(x.diff(t), -sig*J*x)
        same(f[1].diff(t), sig*f[0])
        same(h[1].diff(t), sig*h[0])
        r = f[0].diff(t)+sig*f[1]
        same(r, x[1]/end)
        xs.append(x)
        fs.append(f)
        hs.append(h)
        rs.append(r)
    X, dX, dZ = (M.hstack(*cols) for cols in (xs,fs,hs))
    same(X.det(), -2*sp.sin(2*t))
    same(dZ-J*dX, P*X)
    same(M([rs]), M([[0,1]])*X/end)
    X0, X1, Z1 = [tensor(m.subs(t,end)) for m in (X,dX,dZ)]
    same(X0.det(), -8)
    same(X1, tensor(M([[2+sp.pi,2],[2,2-sp.pi]])/(T*sp.pi)))
    same(Z1, tensor(M([[2,2+sp.pi],[sp.pi-2,-2]])/(T*sp.pi)))
    K = (Z1-tensor(J)*X1)*X0.inv()
    same(K,sp.eye(6))
    # First three 3-form rows are dt wedged with the three spatial 2-forms.
    # The final spatial 3-form row is zero for the transverse curl modes.
    R1 = tensor(M([rs]).subs(t,end)).col_join(sp.zeros(1,6))
    W = sp.zeros(3,3).row_join(E).col_join(sp.zeros(1,6))/end
    same(R1*X0.inv(), W)
    for axis in range(3):
        same((X1[axis,axis]-X1[3+axis,3+axis])/T, 1)
        same((Z1[axis,3+axis]+Z1[3+axis,axis])/T, 1)
    print("Both Maxwell equations and the two matrix reconstructions passed. det X0 = -8.")
    return X1, Z1


def write_table(X1, Z1):
    # V''(0), A(0), Theta'(0), A''(0) from Q.3 and S.6.
    stiffness = Q(829,210)
    a = Q(27741015234702083,48971545556843520)
    slope = Q(353,68016035495616)
    a2 = Q(2276091220013332213185532171,34696358134056717380664145920)
    held = -slope**2/(a*(2*stiffness+a2))
    path = Path(__file__).resolve().parent/"results"/"optical_tangents.csv"
    path.parent.mkdir(exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out,lineterminator="\n")
        writer.writerow(["shift_multiple","kappa","matrix","column","curl_sign","axis",
                         "d01","d02","d03","d23","d31","d12"])
        for k in (0,1,2):
            response = (1-k)*held
            for name,m in (("X",X1),("Z",Z1)):
                for i in range(6):
                    row = [k,response.evalf(30),name,i+1,1 if i<3 else -1,i%3+1]
                    writer.writerow(row+[(x*response).evalf(30) for x in m[:,i]])
            print("s = 1, shift multiple =", k, "signed slope =", response.evalf(16))


if __name__ == "__main__":
    reading_test()
    write_table(*linear_profile())
