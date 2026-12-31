"""Appendix X. Mixed third derivatives and finite strength tests.
Run after verify_affine_joint.py or use the supplied matrix table.
Uses exact rational arithmetic for the printed inputs of the projection check.
"""
import sympy as sp
import csv
from pathlib import Path
from math import prod
if not __debug__:
    raise RuntimeError("Enable assertions.")

def lift_test():
    # Nonlinear constrained algebra check. The constraint r=p+g.f is eliminated
    # analytically for the independent check. These numbers are not a model.
    p=sp.Symbol("p")
    z,r,eta=sp.symbols("z r eta")
    f=sp.Matrix(sp.symbols("f0:6"))
    g=sp.Matrix([1,0,1,-1,0,1])
    b=sp.Matrix([0,1,-1,2,-1,1])
    c=sp.Matrix([1,1,1,1,0,0])
    K=sp.diag(1,1,1,-1,-1,-1)
    W=sp.eye(6)[[3,4,5,0,1,2],:]
    L=(2+p)*z**2/2 + (1+r)*z*b.dot(f)+r*z-2*r+eta*(r-p-g.dot(f)-p*c.dot(f)**2/2)
    L+=f.dot((K+z*W)*f)/2
    w=sp.Matrix([z,r,eta])
    t=f.col_join(w)
    at=dict.fromkeys(t,0)
    at.update({p:0,eta:2})
    H=sp.hessian(L,t)
    T=H.subs(at)
    B=T[6:,6:]
    lift=sp.eye(6).col_join(-B.inv()*T[6:,:6])
    wp=-B.inv()*sp.Matrix([L.diff(v,p) for v in w]).subs(at)
    d=H.diff(p)
    for a,v in zip(wp,w):
        d+=a*H.diff(v)
    lifted=lift.T*d.subs(at)*lift
    rsol=p+g.dot(f)+p*c.dot(f)**2/2
    zsol=-((1+rsol)*b.dot(f)+rsol+f.dot(W*f)/2)/(2+p)
    val=L.subs(r,rsol).subs(z,zsol)
    direct=sp.hessian(val,f).diff(p).subs(at)
    assert direct==lifted and (W*lifted).trace()!=0
    print("Bordered third derivative: all 36 entries match explicit elimination.")
    print("Signed trace of the normalized test derivative",-sp.trace(W*lifted)/6)

def weights(V,A,nodes):
    return [(2*V+s*A).det()/(A.det()*prod(s-u for u in nodes if u!=s)) for s in nodes]

def main():
    lift_test()
    # Repeated nonzero eigenvalues can cancel, the null eigenspace survives.
    s=sp.Symbol("s")
    C=sp.diag(1,1,0)
    c=sp.ones(3,1)
    d=sp.Matrix([1,-1,1])
    assert sp.simplify(d.dot((sp.eye(3)+s*C).inv()*c))==1
    print("Repeated eigenvalue and null-space control passed.")
    dest=Path(__file__).parent/"results"
    with (dest/"affine_matrices.csv").open() as fp:
        rows=list(csv.reader(fp))[1:]
    out=[["level","grid","s","weight","noise_l1","relative_null_check"]]
    for i in range(3):
        T=sp.Matrix([[sp.Rational(x) for x in r[2:]] for r in rows[4*i:4*i+4]])
        c,d,V,A=T[:,0],T[:,1],T[:,2:6],T[:,6:10]
        for label,nodes in [("near",[1,2,3,4,5]),("spread",[1,10,100,1000,10000])]:
            a=weights(V,A,nodes)
            k=[d.dot((2*V+s*A).inv()*c) for s in nodes]
            assert sum(a)==1 and sum(x*y for x,y in zip(a,k))==0
            assert sum(x*(1+y) for x,y in zip(a,k))==1
            amp=sum(abs(x) for x in a)
            print("Level",i,label,"sum of absolute weights",sp.N(amp,13))
            for u,v in zip(nodes,a):
                out.append([i,label,u,sp.N(v,25),sp.N(amp,25),0])
    with (dest/"strength_projection.csv").open("w",newline="",encoding="utf-8") as fp:
        csv.writer(fp,lineterminator="\n").writerows(out)
    print("All six rational projections annihilate the computed material contribution and preserve a unit constant.")

if __name__=="__main__":
    main()
