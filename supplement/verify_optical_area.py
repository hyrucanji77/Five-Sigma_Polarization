"""Exact field-only reconstruction from two transverse pairs with opposite curl.

The third axis is an independent transfer check. Units set the reference speed
and admittance to one. No astronomical input is used.
"""
import sympy as sp

if not __debug__:
    raise RuntimeError("Enable assertions.")

t = sp.symbols("t", real=True, nonnegative=True)
M = sp.Matrix
z = t+t*t/2
g = sp.diff(z,t)
Y = sp.exp(-2*z)
alpha = (1-Y)/2
I = sp.eye(2)


def simple(x):
    return sp.simplify(sp.trigsimp(sp.expand(x)))


def same(a,b):
    d = a-b
    if not isinstance(d,sp.MatrixBase):
        d = M([d])
    assert all(simple(x)==0 for x in d),d


def fields(sig, initial):
    # E is the normal component in the fixed coordinate, e=E/g.
    # In the conformal coordinate z the generator is [[2,1-sig],[sig,0]].
    if sig == 1:
        T = M([[sp.exp(2*z),0],[(sp.exp(2*z)-1)/2,1]])
    else:
        T = sp.exp(z)*(I*sp.cos(z)+M([[1,2],[-1,-1]])*sp.sin(z))
    return sp.diag(g,1)*T*initial


def recover(sig,U):
    E,b = U[0,:],U[1,:]
    D = simple(U.det())
    D0 = D.subs(t,0)
    assert D0!=0
    rho = simple(D/D0)
    same(b.diff(t),sig*E)
    B = simple((E[0]*E[1].diff(t)-E[1]*E[0].diff(t))/D)
    same(E.diff(t),rho.diff(t)/rho*E+B*b)
    f = E/D
    area = simple(D0*(f[0]*f[1].diff(t)-f[1]*f[0].diff(t)))
    same(area, B/rho)
    return rho,B,area


def verify(recombine):
    data = {}
    X0 = M([[1,-1],[1,1]])
    for sig in (1,-1):
        C = {1:M([[1,2],[3,-1]]),-1:M([[0,1],[2,3]])}[sig] if recombine else I
        data[sig] = recover(sig, fields(sig, X0*C))
    r,Bp,ap = data[1]
    s,Bm,am = data[-1]
    same(r,s)
    g2 = simple((Bm-Bp)/2)
    same(g2,g*g)
    same(g/r,Y)
    same((am+ap)/2,alpha.diff(t))
    same((Bm+Bp)/(2*r),alpha.diff(t))
    # The third axis has the same recovered chart, checked at positive curl.
    for sig in (1,-1):
        U = fields(sig,M([sig,1]))
        H = M([[alpha,g2/r],[-1/r,alpha]])*U
        same(U[1,:].diff(t), sig*U[0,:])
        same(H[1,:].diff(t), sig*H[0,:])
    return simple((am+ap)/2)


def finite_test(k, order=40):
    # a=1, n=t, h=k*t. The (E,b) generator has zero trace, so D=D(0).
    # Exact Taylor recurrence for the two independent data at each sign.
    d = 1-k
    integral = 0
    for sig in (1,-1):
        e,b = [M([[1,-1]])],[M([[1,1]])]
        for j in range(order):
            e.append(((d-sig)*b[j]+(sig*b[j-2] if j>1 else sp.zeros(1,2)))/(j+1))
            b.append(sig*e[j]/(j+1))
        def wedge(x,y):
            return x[0]*y[1]-x[1]*y[0]
        D0 = wedge(e[0],b[0])
        for j in range(order+1):
            assert sum(wedge(e[i],b[j-i]) for i in range(j+1))==(D0 if j==0 else 0)
        # Integrate the signed area of the two polynomial electric histories.
        for i in range(order+1):
            for j in range(1,order+1):
                integral += wedge(e[i],e[j])*sp.Rational(j,2*D0*(i+j)*2**(i+j))
    assert abs(integral-sp.Rational(d,2)) < sp.Rational(1,10**28)
    print("Shift",k,"at t=1/2, area integral rounded to 12 decimals:",round(float(integral),12))


if __name__=="__main__":
    d = verify(False)
    same(d,verify(True))
    print("Varying cone, admittance and signed derivative recovered exactly.")
    print("Independent changes of basis and the third-axis Maxwell test passed.")
    print("Signed difference at t=1:", (alpha.subs(t,1)-alpha.subs(t,0)).evalf(15))
    for k in (0,1,2):
        finite_test(k)
