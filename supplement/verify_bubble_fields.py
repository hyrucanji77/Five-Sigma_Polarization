"""Exact interior one-form test for Appendix W. Uses only SymPy and Python.
Both the original and the consistently enlarged source spaces are tested. No angle is supplied.
Run with assertions enabled.
"""
from itertools import product
from math import factorial, prod
import csv
from pathlib import Path
import sympy as sp

if not __debug__:
    raise RuntimeError("Enable assertions.")
R = sp.Rational
pairs = [(0,1),(0,2),(0,3),(2,3),(3,1),(1,2)]
I = sp.eye(6)
W = I[[3,4,5,0,1,2],:]
cells = list(product((-1,1), repeat=4))


def radial(sig):
    D = sp.zeros(6,8)
    for r,(i,j) in enumerate(pairs):
        D[r,2*i+int(sig[i]>0)] = 2*sig[i]*sig[j]
        D[r,2*j+int(sig[j]>0)] = -2*sig[i]*sig[j]
    assert D*sp.ones(8,1)==sp.zeros(6,1)
    return D


def wedge(v):
    J = sp.zeros(6,4)
    for r,(i,j) in enumerate(pairs):
        J[r,j] = v[i]
        J[r,i] = -v[j]
    return J


def weighted(p,t):
    # Mean of lambda^p times chi and its z derivative at z=0.
    a = [n+1 for n in p]
    h = sum(a)
    m = R(24*prod(factorial(n) for n in p),factorial(h-1))
    L = sum(x*y for x,y in zip(a,t))
    P = sum(x*y*y for x,y in zip(a,t))
    return m*(1+(L*L+P)/(h*(h+1)))/2, m*a[0]*L/(h*(h+1)), m*a[0]*(a[0]+1)/(h*(h+1))


def moments(sig):
    a,b,c,d = sig
    t = [0,R(1+a,2),R(b-1,2),R(c,2),d]
    G = sp.diag(*sig)
    G = (-G*sp.ones(4,1)).row_join(G)
    # Group the 5 product-rule terms of each B lambda_0^m.
    T = [(1+m*int(i==0))*wedge(G[:,i]) for m in (0,1) for i in range(5)]
    chi = weighted([0]*5,t)
    p = [[int(i!=j)+m*int(j==0) for j in range(5)] for m in (0,1) for i in range(5)]
    L = [weighted(q,t) for q in p]
    U = [sp.Matrix.hstack(*[sum((L[i][k]*T[i] for i in range(h,h+5)),sp.zeros(6,4))
                           for h in (0,5)]) for k in range(3)]
    M = [[weighted([x+y for x,y in zip(l,r)],t) for r in p] for l in p]
    grad = G*sp.Matrix(t)
    # Independent integration by parts for the first bubble.
    assert U[0][:,:4]==-wedge(sum(t)*grad)/75600
    assert U[1][:,:4]==-wedge(grad+sum(t)*G[:,0])/75600
    assert G*sp.ones(5,1)==sp.zeros(4,1)
    return chi,T,U,M


D8 = [radial(sig) for sig in cells]
local = [moments(sig) for sig in cells]


def blocks(metric,cell):
    chi,T,U,M = cell
    L = [metric*u for u in U]
    # Use 10-by-10 scalar moments before projection on the metric.
    H = []
    for k in range(3):
        Hk=sp.zeros(8)
        for r in range(6):
            J=sp.Matrix.vstack(*[sp.Matrix.hstack(T[i][r,:],sp.zeros(1,4))
                                 if i<5 else sp.Matrix.hstack(sp.zeros(1,4),T[i][r,:])
                                 for i in range(10)])
            Hk+=metric[r,r]*J.T*sp.Matrix(10,10,lambda i,j:M[i][j][k])*J
        H.append(Hk)
    return chi,L,H


conditioning = {("opt" if s else "src", i, k):R(0) for s in range(2) for i in (0,1,2) for k in ("local","radial")}


def condition(H,inv,S,level,system):
    def norm(A):
        return max(sum(abs(x) for x in A.row(r)) for r in range(A.rows))
    key=("src" if S==I else "opt",level,system)
    conditioning[key]=max(conditioning[key],norm(H)*norm(inv))


def condense(metric,cell,level):
    chi,U,B = cell
    if level==0:
        return chi[0]*metric,chi[1]*metric,chi[2]*metric
    m=4*level
    L=[u[:,:m] for u in U]
    H=[h[:m,:m] for h in B]
    inv=H[0].inv()
    condition(H[0],inv,metric,level,'local')
    J = -inv*L[0].T
    assert H[0]*J+L[0].T==sp.zeros(m,6)
    Q = chi[0]*metric+L[0]*J
    Qz = chi[1]*metric+L[1]*J+J.T*L[1].T+J.T*H[1]*J
    G = H[1]*J+L[1].T
    Jz = -inv*G
    assert H[0]*Jz+H[1]*J+L[1].T==sp.zeros(m,6)
    assert Qz==chi[1]*metric+L[1]*J+L[0]*Jz
    Qzz=chi[2]*metric+L[2]*J+J.T*L[2].T+J.T*H[2]*J+2*G.T*Jz
    return Q,Qz,Qzz


def solve(metric,data,level):
    M,Mz,Mzz = zip(*(condense(metric,cell,level) for cell in data))
    H = sum((d.T*m*d for d,m in zip(D8,M)),sp.zeros(8))
    N = sum((d.T*m for d,m in zip(D8,M)),sp.zeros(8,6))
    inv=H[:7,:7].inv()
    condition(H[:7,:7],inv,metric,level,'radial')
    Y = (-inv*N[:7,:]).col_join(sp.zeros(1,6))
    assert H*Y+N==sp.zeros(8,6)
    F=[I+d*Y for d in D8]
    if level==0:
        residual = [cell[1][0][:,:4].T*f for cell,f in zip(data,F)]
        assert all(r.rank()==3 for r in residual)
        assert sp.Matrix.vstack(*residual).rank()==6
    G = sum((d.T*m*f for d,m,f in zip(D8,Mz,F)),sp.zeros(8,6))
    Yz = (-inv*G[:7,:]).col_join(sp.zeros(1,6))
    assert H*Yz+G==sp.zeros(8,6)
    Fz=[d*Yz for d in D8]
    def average(mats):
        return sum((f.T*m*f for f,m in zip(F,mats)),sp.zeros(6))/16
    Q,Qz=average(M),average(Mz)
    assert Q==sum((m*f for f,m in zip(F,M)),sp.zeros(6))/16
    assert Qz==sum((g*f+m*r for f,m,g,r in zip(F,M,Mz,Fz)),sp.zeros(6))/16
    if metric==I:
        Qzz=average(Mzz)+G.T*Yz/8
        assert (W*Q).trace()==Qz.trace()==0
        return Q.trace()/6,(W*Qz).trace()/6,Qzz.trace()/6
    def projection(X):
        return sp.Matrix([sp.trace((I+metric)*X)/6,sp.trace((metric-I)*X)/6,sp.trace(W*X)/6])
    return projection(Q),projection(Qz)


def rows():
    src=[blocks(I,c) for c in local]
    opt=[[sp.zeros(3,1) for j in range(2)] for i in range(3)]
    for k in range(4):
        S=sp.diag(*[1 if k in pair else -1 for pair in pairs])
        data=[blocks(S,c) for c in local]
        for i in range(3):
            Q,Qz=solve(S,data,i)
            opt[i][0]+=Q/4
            opt[i][1]+=Qz/4
        print("Optical normal", k, "all three spaces and derivatives verified.", flush=True)
    result=[]
    for i in range(3):
        (a,c,m),(az,cz,mz)=opt[i]
        assert a>0 and c>0 and m==az==cz==0
        A0,cp,Add=solve(I,src,i)
        assert A0>0 and Add>0
        if i==0:
            assert A0==R(27741015234702083,48971545556843520)
            assert cp==R(353,68016035495616)
            assert Add==R(2276091220013332213185532171,34696358134056717380664145920)
            assert mz==R(1624230230153565869502319,50952292143407622661249076508187200)
        result.append((A0,cp,Add,a,c,mz))
    return result


def main():
    data=rows()
    def zp(row):
        return -row[1]/(R(829,105)+row[2])
    out=Path(__file__).resolve().parent/"results"
    out.mkdir(exist_ok=True)
    table=[["optical_level","source_level","s","A0","Theta_z","A_zz","A_o","C_o","M_z","z_p","kappa"]]
    for i,row in enumerate(data):
        _,_,_,a,c,mz=row
        y=sp.sqrt(a*c)
        print("Level",i)
        vals=row+(zp(row),-mz*zp(data[0])/y,-mz*zp(row)/y)
        for name,v in zip(("A0","Theta_z","A_zz","A_o","C_o","M_z","z_p","fixed_kappa","matched_kappa"),vals):
            print(name, sp.N(v,22))
        for j in sorted({0,i}):
            vals=data[j][:3]+row[3:]+(zp(data[j]),-mz*zp(data[j])/y)
            table.append([i,j,1]+[str(sp.N(v,70)) for v in vals])
        for system in ("local","radial"):
            if i or system=="radial":
                print("Optical max condition infinity norm",system,
                      sp.N(conditioning["opt",i,system],12))
    with (out/"bubble_coefficients.csv").open("w",encoding="utf-8",newline="") as fp:
        csv.writer(fp,lineterminator="\n").writerows(table)


if __name__=="__main__":
    main()
