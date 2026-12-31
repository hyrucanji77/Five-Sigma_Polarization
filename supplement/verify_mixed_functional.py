"""Appendix H. Exact identities, not fits to polarization measurements.
Run with Python 3 and SymPy. No external inputs. The signed controls use
specified synthetic tensors and the same orientation as the manuscript.
"""
from itertools import combinations, permutations, product
from pathlib import Path
import csv
import sympy as S

E = S.eye(4)
q = S.Matrix(S.symbols("t X Y Z"))
t, X, Y, Z = q
R = S.symbols("R", positive=True)
h = R**2 - q.dot(q)
d0, d1, d2, d3 = (E[:, i] for i in range(4))
pairs = list(combinations(range(4), 2))
triples = list(combinations(range(4), 3))
W = S.Matrix(6, 6, lambda a,b: S.LeviCivita(*pairs[a],*pairs[b]))
J = S.diag(1,1,1,-1,-1,-1)*W
F = S.Matrix([1,0,0,0,0,2])


def check(x):
    if isinstance(x, S.MatrixBase):
        for a in x:
            check(a)
    else:
        if S.factor(x) != 0:
            raise AssertionError(x)


def wedge(a,b):
    return S.Matrix([a[i]*b[j]-a[j]*b[i] for i,j in pairs])


def d_one(a):
    return S.Matrix([a[j].diff(q[i])-a[i].diff(q[j]) for i,j in pairs])


def d_two(f):
    def get(i,j,k):
        return f[pairs.index((j,k))].diff(q[i])
    return S.Matrix([get(i,j,k)-get(j,i,k)+get(k,i,j) for i,j,k in triples])


def ball_mean(p):
    # Isotropic polynomial moments on a uniform four-ball, including constants.
    out = 0
    for powers,value in S.Poly(p.expand(),*q).terms():
        if any(i%2 for i in powers):
            continue
        n = sum(powers)//2
        out += value*R**(2*n)*S.prod(S.rf(S.Rational(1,2),i//2)
                                      for i in powers)/S.rf(3,n)
    return S.factor(out)


def scalar_test():
    u = t-Z
    f2 = wedge(d0+d3,d2)
    for j in (1,2):
        f1 = u**j*wedge(d0-d3,d1)
        for f in [f1,f2]:
            check(d_two(f))
            check(d_two(J*f))
            check(f.dot(W*f))
            check(f.dot(W*J*f))
        sig = 2*f1.dot(W*f2)
        check(sig+4*u**j)
        if j==1:
            check(d_two(sig*F+(8*t-2*Z)*W*F))
            # Unconstrained affine weight gives the same curvature.
            v = h*(4*d1+2*d2)/3
            check(d_two(W*d_one(v))-d_two(sig*F))
            check(ball_mean(d_one(v).dot(d_one(h*d1)))-8*R**2/3)
        else:
            v = h*(5*u*(4*d1+2*d2)+(4*X+2*Y)*(d0-d3))/12
            D = d_one(v)
            check(d_two(W*D)-d_two(sig*F))
            test = h*(4*Z*d1+2*t*d2)
            check(d_one(test).dot(F))
            check(ball_mean(d_one(test).dot(D))+2*R**4)
            check(d_one(S.diag(2,2,S.Rational(1,2),S.Rational(1,2))*
                        S.Matrix([sig.diff(x) for x in q]))+12*wedge(d0,d3))
    print("Affine weight degeneracy: exact")
    print("Quadratic-wave curl -12 and normalized signed moment -2: exact")


def stationary():
    # A nontrivial lift and all three channels. Eliminate the internal
    # coordinate directly, then compare the fully symmetric derivative.
    x, y, z = S.symbols("x y z")
    S0 = ((2+x-y)*z*z/2+z*(x-y+x*x+3*x*y-y*y)+x*y*z*z+
          z**2*x**2+2*y*y*x*x)
    zz = S.solve(S0.diff(z),z)[0]
    exact = S0.subs(z,zz).diff(x,x,y,y).subs({x:0,y:0})
    base = {x:0,y:0,z:0}
    D = S0.diff(z,z).subs(base)
    def lift(fun,v):
        return fun.diff(v)-S0.diff(z,v).subs(base)*fun.diff(z)/D
    def val(fun,*vs):
        for a in vs:
            fun = lift(fun,a)
        return fun.subs(base)
    res = val(S0,x,x,y,y)-(val(S0.diff(z),x,x)*val(S0.diff(z),y,y)+
                             2*val(S0.diff(z),x,y)**2)/D
    check(exact-res)
    # General fourth-order stationary exchange, double projection.
    M = S.Matrix(6,6,lambda i,j: ((i+1)*(j+3)+i-2*j)%7-2)
    A = S.diag(1,2,3,4,5,6)
    B = -W*J
    check((W*A).trace())
    check((W*B).trace())
    assert (W*M*W*M.T).trace()!=0
    c = sum(W[a,b]*W[i,j]*(-A[a,b]*B[i,j]-M[a,i]*M[b,j]-M[a,j]*M[b,i])
            for a,b,i,j in ((a,b,i,j) for a in range(6) for b in range(6)
                            for i in range(6) for j in range(6)))
    check(c+2*(W*M*W*M.T).trace())
    check(sum(W[a,b]*W[i,j]*(-2*W[a,b]*W[i,j])
              for a in range(6) for b in range(6)
              for i in range(6) for j in range(6))+72)
    print("Fourth derivative with nonzero lifts and three exchanges: exact")
    print("Mixed projection normalization -72 and trace cancellation: exact")


def fields():
    eps = [-1,1,1,1]
    count = 0
    for order in permutations(range(4)):
        if S.LeviCivita(*order)!=1:
            continue
        a,*b = order
        l = q[a]+2*R
        phi = -l*l+eps[a]*sum(eps[k]*q[k]**2 for k in b)/2
        gradient = S.Matrix([phi.diff(x) for x in q])
        cols = []
        projector = S.zeros(6)
        for i in range(3):
            f = wedge(gradient,E[:,b[i]])
            g = wedge(E[:,b[(i+1)%3]],E[:,b[(i+2)%3]])
            for v in [f+g,f-g]:
                cols.append(v)
                check(d_two(v))
                check(d_two(J*v))
            projector += (f+g)*(f+g).T-(f-g)*(f-g).T
        check(projector+4*l*W)
        check(S.Matrix.hstack(*cols).det()**2-4096*l**6)
        count += 1
    assert count==12
    print("Maxwell equations, field rank and signed trace projector: 12 frames")


def mixed_projection(T, Y=1, F_star=1):
    """Return the double wedge projection for dimensional field derivatives.

    T[a,b,i,j] is an exact 6x6x6x6 tensor as in H.1. Both index pairs use
    the lexicographic basis 01,02,03,12,13,23. Use fixed Y>0 and F_star>0.
    Passing this scalar check alone does not establish optical closure.
    """
    if tuple(T.shape)!=(6,)*4 or Y<=0 or F_star<=0:
        raise ValueError("Check array dimensions and positive normalization")
    value = S.S.Zero
    for a,b,i,j in product(range(6),repeat=4):
        if T[a,b,i,j]!=T[b,a,i,j] or T[a,b,i,j]!=T[a,b,j,i]:
            raise ValueError("Both derivative pairs must be symmetric")
        value += W[a,b]*T[a,b,i,j]*W[i,j]
    return S.factor(-F_star**2*value/(72*Y))


def wedge_operator(j):
    return S.Matrix.hstack(*[d_two(q[j]*S.eye(6)[:,i]) for i in range(6)])


def recover_gradient(currents):
    """Reconstruct the constant P of H.9 from three or four exact currents.

    Input is a dict keyed by distinct coordinate numbers (0,1,2,3).
    Each value contains the 012,013,023,123 coefficients of the projected
    current for that coordinate. The returned vector uses lexicographic order.
    """
    items = sorted(currents.items())
    if len(items)<3 or not set(currents)<=set(range(4)):
        raise ValueError("At least three independent coordinate gradients required")
    matrix = S.Matrix.vstack(*[wedge_operator(j) for j,_ in items])
    C = S.Matrix.vstack(*[S.Matrix(v).reshape(4,1) for _,v in items])
    P = -(matrix.T*matrix).inv()*matrix.T*C/2
    if any(S.simplify(x)!=0 for x in matrix*P*2+C):
        raise ValueError("The measured currents are inconsistent with one constant gradient")
    return P


def mesh_gradient(M):
    """Assemble local weak loads and invert the parity-reduced mesh response."""
    U = M.inv().T
    Gram = U.T*U
    Pm = Gram.trace()*Gram-Gram**2
    volume = M.det()/24
    star = S.Matrix(4,4,lambda i,j:S.LeviCivita(j,*triples[i]))
    K = S.zeros(8)
    rhs = [S.zeros(8,6) for j in range(4)]
    for signs in product((-1,1),repeat=4):
        dl = [signs[i]*U[:,i] for i in range(4)]
        dl0 = -sum(dl,S.zeros(4,1))
        B = S.zeros(6,8)
        for i in range(4):
            B[:,2*i+int(signs[i]>0)] = 2*wedge(dl0,dl[i])
        centroid = M*S.Matrix(signs)/5
        K += volume*B.T*B
        for j in range(4):
            rhs[j] += -2*volume*(centroid[j]+2)*B.T*W
    assert K.rank()==7
    one = S.ones(8,1)
    cols = []
    for j,g in enumerate(rhs):
        c = (K+one*one.T).inv()*g
        check(K*c-g)
        check(c[1::2,:]+c[0::2,:])
        currents = star*10*U.T.inv()*Pm*c[1::2,:]
        check(currents+2*wedge_operator(j))
        cols.append(currents)
        if j==0:
            work = (g*2*F).dot(c*2*F)
    for i in range(6):
        for subset in combinations(range(4),3):
            inferred = recover_gradient({j:cols[j][:,i] for j in subset})
            check(inferred-S.eye(6)[:,i])
    return work


def applications():
    T = S.MutableDenseNDimArray.zeros(6,6,6,6)
    for a,b,i,j in product(range(6),repeat=4):
        T[a,b,i,j] = -2*W[a,b]*W[i,j]
    check(mixed_projection(T)-1)
    try:
        recover_gradient({j:S.ones(4,1) for j in range(3)})
    except ValueError:
        pass
    else:
        raise AssertionError("Inconsistent currents must be rejected")
    work = mesh_gradient(S.eye(4))
    check(work-S.Rational(128,225))
    affine = S.Matrix([[100,15,-8,5],[0,92,12,-7],[0,0,108,11],[0,0,0,95]])/100
    waw = mesh_gradient(affine)
    print("Mesh inversions: 48 exact recoveries, all triples and all source directions")
    print("Projected time-coordinate work:",work,"and",waw.evalf(13))



def recover():
    # Source and optical bases are both lexicographic in this calculation.
    # K maps a two-form P to three-forms dq^j wedge P.
    K = [S.Matrix.hstack(*[d_two(q[j]*S.eye(6)[:,i]) for i in range(6)])
         for j in range(4)]
    ops = [S.Matrix.vstack(*K[:m]) for m in (1,2,3,4)]
    assert [m.rank() for m in ops]==[3,5,6,6]
    L = ops[2]
    left = (L.T*L).inv()*L.T
    # star on one-forms relative to the Euclidean four-volume.
    star = S.Matrix(4,4,lambda i,j:S.LeviCivita(j,*triples[i]))
    for j in range(4):
        v = h*E[:,j]/6
        D = d_one(v)
        check(d_two(W*D)-star[:,j])
        for k in range(4):
            check(3*ball_mean(d_one(h*E[:,k]).dot(D))/R**2-E[k,j])
    rows = []
    U = S.eye(6)
    # Source columns are manufactured responses. Y=F_star=chi=1.
    for name,M in [('metric_only',S.zeros(6)),('unit_wedge',2*U),
                   ('negative_wedge',-2*U),('anisotropic',2*U+W*S.diag(3,2,1,1,2,3)),
                   ('nonintegrable',S.diag(1,0,0,0,0,0))]:
        currents = -2*L*M
        # Generate the full ball moments through the analytic Green solution.
        obs = []
        for j in range(3):
            forces = star.T*currents[4*j:4*j+4,:]
            block = S.zeros(4,6)
            for i in range(6):
                D = d_one(h*forces[:,i]/6)
                for k in range(4):
                    block[k,i] = 3*ball_mean(d_one(h*E[:,k]).dot(D))/R**2
            obs.append(star*block)
        inferred = -left*S.Matrix.vstack(*obs)/2
        check(inferred-M)
        recovered = inferred.trace()/12
        integrable = W*inferred==(W*inferred).T
        isotropic = inferred==2*recovered*U
        rows.append([name,str(recovered),int(integrable),int(isotropic)])
    assert rows[3][1:]==['1',1,0] and rows[4][2:]==[0,0]
    print("Ranks 3, 5, 6, 6 and independent weak ball reconstruction: exact")
    return rows


def normal_completion():
    x,y,z,k,c = S.symbols("x y z k c",positive=True)
    D = (1+k*x)*(1+k*y)-k*k*z*z
    H = c*(S.sqrt(D)-1)/k
    a = -k*z/(1+k*y)
    g = (1+k*x)/(1+k*y)
    check(H.diff(z)-2*a*H.diff(x))
    check(H.diff(y)-g*H.diff(x))
    for i,j,fac in [(x,z,2*a),(z,z,4*g),(y,z,2*a*g),
                    (y,y,g**2),(x,y,2*a**2-g)]:
        check(H.diff(i,j)-fac*H.diff(x,2))
    check(a.diff(z)+g.diff(x))
    check(a.diff(y)-a*a.diff(z))
    check(g.diff(y)-g*a.diff(z))
    check(g-a*a-D/(1+k*y)**2)
    L = S.symbols("L")
    weak = H.subs({x:L*x,y:L*y,z:L*z}).diff(L,2).subs(L,0)/2
    check(weak+c*k*((x-y)**2+4*z*z)/8)
    check(weak+c*k*(x+y)**2/8-c*k*(x*y-z*z)/2)
    chi = S.symbols("chi",positive=True)
    V = (chi-c)**2/(2*k*chi)+chi*(x+y+k*(x*y-z*z))/2
    check(V.diff(chi).subs(chi,c/S.sqrt(D)))
    check(V.subs(chi,c/S.sqrt(D))-H)
    # Independently differentiate six components at a generic rational point.
    u = S.Matrix(S.symbols("u:6"))
    e,b = u[:3,:],u[3:,:]
    energy = H.subs({x:e.dot(e),y:b.dot(b),z:e.dot(b),k:1,c:1})
    values = dict(zip(u,[S.Rational(i,10) for i in [1,2,1,3,0,2]]))
    M = S.hessian(energy,list(u)).subs(values)
    A,N,C = M[:3,:3],M[:3,3:],M[3:,3:]
    inv = A.inv()
    K = (N.T*inv).row_join(C-N.T*inv*N).col_join((-inv).row_join(inv*N))
    al = -e.dot(b)/(1+b.dot(b))
    ga = (1+e.dot(e))/(1+b.dot(b))
    check(K.trace()/6-al.subs(values))
    check((K-al.subs(values)*S.eye(6))**2+(ga-al**2).subs(values)*S.eye(6))
    print("Rotational closure PDE, stress correction, scalar minimum and full square: exact")


def shear():
    # Here use the oriented electric/magnetic block order (01,02,03,23,31,12).
    u = S.Matrix(S.symbols("u:6"))
    e,b = u[:3,:],u[3:,:]
    Xs,Ys,z = e.dot(e),b.dot(b),e.dot(b)
    # Normalized quartic energy per lambda = -k. Partial Legendre inversion
    # about the identity changes its quadratic contribution by an overall minus.
    A = -S.hessian(((Xs-Ys)**2+4*z*z)/8,list(u))
    I = S.eye(3)
    j = S.zeros(3).row_join(I).col_join((-I).row_join(S.zeros(3)))
    f = S.Matrix([1,0,0,0,-1,0])
    g = S.Matrix([0,1,0,-1,0,0])
    at = dict(zip(u,[1,0,0,2,0,0]))
    forms = []
    for a,c in [(f,g),(j*f,j*g)]:
        z0 = (a.T*A*c)[0]
        l = -S.Matrix([z0.diff(x) for x in u]).subs(at)
        # Convert wedge-gradient convention to the mixed source current.
        Q = S.zeros(3).row_join(I).col_join(I.row_join(S.zeros(3)))
        r = Q*l
        p = S.Matrix([r[0],r[1],r[2],r[5],-r[4],r[3]])
        forms.append(d_two((t-Z)*p))
    check(forms[0]-d_two(W*d_one(8*h*d1/6)))
    check(forms[1]-d_two(W*d_one(-4*h*d2/6)))
    print("Single crossed-wave test versus dual average: factor two verified")


def main():
    if not __debug__:
        raise RuntimeError("Use ordinary Python without -O")
    scalar_test()
    stationary()
    fields()
    rows = recover()
    applications()
    normal_completion()
    shear()
    dest = Path(__file__).resolve().parent/"results"
    dest.mkdir(exist_ok=True)
    with (dest/"mixed_controls.csv").open("w",newline="",encoding="utf-8") as f:
        writer = csv.writer(f,lineterminator="\n")
        writer.writerow(["synthetic_control","trace_projection","integrable","scalar_identity"])
        writer.writerows(rows)
    print("No sky angle, fitted coupling or counterspace field data used.")


if __name__=="__main__":
    main()
