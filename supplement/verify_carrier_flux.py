"""Appendix T. Initial fluxes on one carrier and the two work variations.

All assertions are algebraic. The optical comparisons use no observed angle.
The optional numerical values come from the normalized S.6 preparation.
"""
import sympy as sp

if not __debug__:
    raise RuntimeError("Enable assertions.")

I = sp.eye(3)
M = sp.Matrix
R = sp.Rational


def zero(matrix):
    assert all(sp.cancel(x) == 0 for x in matrix)


def block(a,b,c,d):
    return M([[a*I,b*I],[c*I,d*I]])


def spatial_constraints():
    # Trace-free affine carrier tests at a zero of the input field.
    tests = []
    for i in range(3):
        for j in range(3):
            if i != j:
                tests.append(I[:,i]*I[j,:])
    tests += [sp.diag(1,-1,0),sp.diag(0,1,-1)]
    A = M.vstack(*(T.T.reshape(1,9) for T in tests))
    assert A.rank() == 8 and A.nullspace() == [I.reshape(9,1)]
    assert sp.diag(A,A,A,A).rank() == 32
    print("Four spatial blocks: 32 restrictions, leaving four scalars.")
    # For a polynomial response to a scalar profile allow derivatives
    # through order 2. Require k dot m(k) = 0 identically.
    k = sp.symbols("k1:4")
    basis = [1,*k]+[k[i]*k[j] for i in range(3) for j in range(i,3)]
    coeff = sp.symbols("a:30")
    response = M(3,10,coeff)*M(basis)
    p = sp.Poly(M(k).dot(response),*k)
    assert [p.coeff_monomial(x) for x in k] == [coeff[j] for j in (0,10,20)]
    print("For a quadratic spatial symbol the degree-one equations kill the uniform response.")


def work_test():
    a,n,a0,al = sp.symbols("a n a0 alpha",real=True)
    kap = sp.symbols("kappa")
    x = sp.symbols("D1:4 B1:4")
    D,B = M(x[:3]),M(x[3:])
    L,C = a0*a0/a,(a*a-n*n)/a
    e = (a0*D-n*B)/a
    args = M(x)
    Q = (a*(e.dot(e)+B.dot(B))/2+n*e.dot(B))
    assert sp.cancel(Q-(L*D.dot(D)+C*B.dot(B))/2) == 0
    XF = e.col_join(B).jacobian(args)
    ZF = (n*e+a*B).col_join(a*e+n*B).jacobian(args)
    zero(XF-block(a0/a,-n/a,0,1))
    zero(ZF-block(a0*n/a,C,a0,0))
    def tangent(f):
        return (a0*kap*f.diff(n)).subs({a:a0,n:0})
    zero(tangent(XF)-block(0,-kap,0,0))
    zero(tangent(ZF)-block(a0*kap,0,0,0))
    Qopt = (L*(D+al*B).dot(D+al*B)+C*B.dot(B))/2
    grad = M([sp.diff(Qopt,xj) for xj in x])
    X = grad[:3,:].col_join(B).jacobian(args)
    Z = grad[3:,:].col_join(-D).jacobian(args)
    K = Z*X.inv()
    zero(K-block(al,C,-1/L,al))
    zero((K-al*sp.eye(6))**2+sp.eye(6)*C/L)
    def q(i,sign):
        return Qopt.subs(dict(zip(x,list(I[:,i])+list(sign*I[:,i]))))
    cross = sum(q(i,1)-q(i,-1) for i in range(3))/6
    assert sp.cancel(cross-L*al)==0
    for sign in (0,1,-1):
        def vary(f):
            return tangent(f.subs(al,sign*n/a))
        delta = vary(Z)-K.subs({a:a0,n:0,al:0})*vary(X)
        delta = delta*X.subs({a:a0,n:0,al:0}).inv()
        zero(delta-sign*kap*sp.eye(6))
        assert sp.cancel(vary(cross)/a0-sign*kap)==0
        if sign==0:
            zero(vary(X))
            zero(vary(Z))
    print("Six source columns, transferred optical work and all derivative matrices passed.")
    print("Signed slopes in held units for equal work and two alternative work laws: 0, 1, -1.")


def charge_test():
    a = R(27741015234702083,48971545556843520)
    c = R(353,68016035495616)
    a2 = R(2276091220013332213185532171,34696358134056717380664145920)
    K = R(829,210)
    p = sp.Symbol("p")
    for s in (0,1):
        zp = -c/(2*K+s*a2)
        ap2 = a2*zp*zp
        n1 = c*zp
        kap = n1/a
        # Taylor coefficients suffice for the displayed first and second derivatives.
        A = a+ap2*p*p/2
        w = n1*p/A
        for k in (0,1,2):
            transfer = block(a/A,(k-1)*w,0,1)
            zero(transfer.diff(p).subs(p,0)-block(0,(k-1)*kap,0,0))
            zero(transfer.diff(p,2).subs(p,0)-block(-ap2/a,0,0,0))
        assert ap2>0
        print("s =",s,"direct divergence coefficient =",(-kap).evalf(12),
              "normalized d_R coefficient at second derivative =",(-ap2/a).evalf(12))


if __name__ == "__main__":
    spatial_constraints()
    work_test()
    charge_test()

