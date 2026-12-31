"""Appendix X. Exact material phase and carrier strain with six optical fields.
Run with Python and SymPy. No rotation angle, measured slope or adjustable gain is used.
"""
from itertools import product
from pathlib import Path
import csv
import sympy as sp
if not __debug__:
    raise RuntimeError("Run with assertions enabled.")
R=sp.Rational
pairs=[(0,1),(0,2),(0,3),(2,3),(3,1),(1,2)]
I=sp.eye(6)
W=I[[3,4,5,0,1,2],:]
E=sp.eye(4)
Z=sp.zeros(4)
def mix(i,j):
    return E[:,i]*E[:,j].T+E[:,j]*E[:,i].T
basis=[Z,sp.diag(1,-1,0,0),mix(0,2)-mix(1,2),mix(0,3)-mix(1,3)]
flip=-E[[1,0,2,3],:]
assert all(flip*B*flip.T==-B for B in basis)
def induced(B):
    A=sp.zeros(6)
    for j,(a,b) in enumerate(pairs):
        F=E[:,a]*E[:,b].T-E[:,b]*E[:,a].T
        H=B*F+F*B
        for i,(u,v) in enumerate(pairs):
            A[i,j]=-H[u,v]
    assert A.T==A and A*W+W*A==sp.zeros(6)
    return A
T=[induced(B) for B in basis]
G=range(4)
def geometry():
    data=[]
    V=sp.zeros(4)
    V[0,0]=R(829,210)
    for sig in product((-1,1),repeat=4):
        a,b,c,d=sig
        r=sp.Matrix([R(1+a,2),R(b-1,2),R(c,2),d])
        w=R(1,2)+(sum(r)**2+r.dot(r))/60
        wz=sum(r)/30
        D=sp.zeros(6,8)
        for row,(l,k) in enumerate(pairs):
            D[row,2*l+int(sig[l]>0)]=2*sig[l]*sig[k]
            D[row,2*k+int(sig[k]>0)]=-2*sig[l]*sig[k]
        assert D*sp.ones(8,1)==sp.zeros(6,1)
        data.append((I.row_join(D[:,:7]),w,wz))
        h=sp.diag(*sig)*r
        for i in (1,2,3):
            V[0,i]+=sp.Matrix(sig).dot(basis[i]*h)/8
            V[i,0]=V[0,i]
            for j in (1,2,3):
                V[i,j]+=(basis[i]*h).dot(basis[j]*h)/8
    return data,V

def assembly(data,weights,H):
    return sum((v*L.T*H*L for (L,w,wz),v in zip(data,weights)),sp.zeros(13))/16

def response(data,S):
    w=[v for _,v,_ in data]
    wz=[v for _,_,v in data]
    H=assembly(data,w,S)
    inv=H[6:,6:].inv()
    F=I.col_join(-inv*H[6:,:6])
    assert (H*F)[6:,:]==sp.zeros(7,6)
    Q=F.T*H*F
    def deriv(i):
        if i==0:
            return assembly(data,wz,S)
        return assembly(data,w,T[i]*S+S*T[i])
    H1=[deriv(i) for i in G]
    Q1=[F.T*h*F for h in H1]
    if S!=I:
        return Q,Q1
    def second(i,j):
        if i==j==0:
            return assembly(data,[R(1,15)]*16,I)
        if i*j==0:
            return assembly(data,wz,2*T[i+j])
        return assembly(data,w,2*(T[i]*T[j]+T[j]*T[i]))
    Rhs=[(H1[i]*F)[6:,:] for i in G]
    def entry(i,j):
        return ((F.T*second(i,j)*F).trace()-2*(Rhs[i].T*inv*Rhs[j]).trace())/6
    A2=sp.Matrix([[entry(i,j) for j in G] for i in G])
    assert A2==A2.T and (W*Q).trace()==0 and all(h.trace()==0 for h in Q1)
    return A2,sp.Matrix([(W*h).trace()/6 for h in Q1])

def pieces():
    data,V=geometry()
    A2,c=response(data,I)
    B=[sp.zeros(3,1) for _ in range(5)]
    for n in G:
        S=sp.diag(*[1 if n in pair else -1 for pair in pairs])
        Q,Q1=response(data,S)
        for i,Qj in enumerate([Q]+Q1):
            B[i]+=sp.Matrix([((I+S)*Qj).trace(),((S-I)*Qj).trace(),(W*Qj).trace()])/24
    a,b,m=B[0]
    assert a>0 and b>0 and m==0 and all(v[0]==v[1]==0 for v in B[1:])
    d=sp.Matrix([v[2] for v in B[1:]])
    assert V[0,0]==R(829,210) and c[0]==R(353,68016035495616)
    assert d[0]==R(1624230230153565869502319,50952292143407622661249076508187200)
    return V,A2,c,d,a*b

from math import factorial, prod

def basis_matrices():
    # Scalar basis J = (1, components of db, components of d(lambda0 b)).
    # L_i @ f gives the coefficients in J of the i-th component of curvature.
    out=[]
    for i,(j,k) in enumerate(pairs):
        L=sp.zeros(9,14)
        L[0,i]=1
        for r in (0,4):
            L[1+r+j,6+r+k]=1
            L[1+r+k,6+r+j]=-1
        out.append(L)
    return out

def cell(sig):
    a,b,c,d=sig
    t=[0,R(1+a,2),R(b-1,2),R(c,2),d]
    # One constant and ten monomials before taking gradient combinations.
    p=[[0]*5]+[[int(i!=j)+l*int(j==0) for j in range(5)] for l in (0,1) for i in range(5)]
    M=sp.zeros(9,11)
    M[0,0]=1
    g=sp.diag(*sig)
    g=(-g*sp.ones(4,1)).row_join(g)
    M[1:5,1:6]=g
    M[5:,6:]=g*sp.diag(2,1,1,1,1)
    H=[sp.zeros(11) for _ in range(3)]
    for j in range(11):
        for k in range(j+1):
            u=[1+m+n for m,n in zip(p[j],p[k])]
            h=sum(u)
            w=R(24*prod(factorial(i-1) for i in u),factorial(h-1))
            v=sum(a*b for a,b in zip(u,t))
            v2=sum(a*b*b for a,b in zip(u,t))
            Z=w/(h*(h+1))
            for L,x in zip(H,((w+Z*(v*v+v2))/2,Z*u[0]*v,Z*u[0]*(u[0]+1))):
                L[j,k]=L[k,j]=x
    return [M*L*M.T for L in H]

def volume_forms(sig,radial):
    L=basis_matrices()
    grams=cell(sig)
    # Exact work maps for each independent entry in the symmetric metric.
    def components(G):
        D={}
        for a in range(6):
            left=L[a].T*G
            for b in range(a,6):
                f=left*L[b]
                D[a,b]=f if a==b else f+f.T
        return D
    blocks=[components(gram) for gram in grams]
    def calc(K,order=0):
        return sum((K[i,j]*x for (i,j),x in blocks[order].items() if K[i,j]),sp.zeros(14))
    # Change gauge independently: drop the first radial edge.
    D=radial[:,6:]
    D=D[:,1:].row_join(-D*sp.ones(7,1))
    return D,calc

def system(fns,S):
    result=[]
    for D,C in fns:
        H=C(S)
        first=[C(S,1)]+[C(X*S+S*X) for X in T[1:]]
        second={}
        if S==I:
            for i in G:
                for j in range(i,4):
                    if i==j==0:
                        second[i,j]=C(I,2)
                    elif i==0:
                        second[i,j]=C(2*T[j],1)
                    else:
                        second[i,j]=C(2*(T[i]*T[j]+T[j]*T[i]))
        result.append((D,H,first,second))
    return result

def evaluate(sys,S,level):
    size=6+4*level
    lifts=[]
    B=sp.zeros(7,6)
    H=sp.zeros(7)
    for D,K,first,second in sys:
        K=K[:size,:size]
        inv=K[6:,6:].inv()
        lift=I.col_join(-inv*K[6:,:6])
        L=K[:6,:]*lift
        assert (K*lift)[6:,:]==sp.zeros(size-6,6)
        B+=D.T*L
        H+=D.T*L*D
        lifts.append((lift,inv,L))
    Hi=H.inv()
    y=-Hi*B
    Q=sp.zeros(6)
    Q1=[sp.zeros(6) for _ in G]
    A2=sp.zeros(4)
    Rg=[sp.zeros(7,6) for _ in G]
    def frob(a,b):
        return sum(v*w for v,w in zip(a,b))
    for (D,K,first,second),(lift,inv,L) in zip(sys,lifts):
        F=I+D*y
        P=lift*F
        Q+=F.T*L*F/16
        rs=[Z[:size,:size]*P for Z in first]
        for i in G:
            Q1[i]+=P.T*rs[i]/16
        if S==I:
            loc=[inv*r[6:,:] for r in rs]
            for i in G:
                Rg[i]+=D.T*lift.T*rs[i]
                for j in range(i,4):
                    v=frob(P,second[i,j][:size,:size]*P)
                    A2[i,j]+=(v-2*frob(rs[i][6:,:],loc[j]))/96
    if S==I:
        for j in G:
            x=Hi*Rg[j]
            for i in range(j+1):
                A2[i,j]-=frob(Rg[i],x)/48
                A2[j,i]=A2[i,j]
        assert sp.trace(W*Q)==0 and all(h.trace()==0 for h in Q1)
        return A2,sp.Matrix([sp.trace(W*h)/6 for h in Q1])
    return [sp.Matrix([((I+S)*h).trace(),((S-I)*h).trace(),(W*h).trace()])/24 for h in [Q]+Q1]

def enlarged():
    data,V=geometry()
    fns=[volume_forms(sig,x[0]) for x,sig in zip(data,product((-1,1),repeat=4))]
    source=system(fns,I)
    results=[evaluate(source,I,i) for i in (1,2)]
    optical=[[sp.zeros(3,1) for i in range(5)] for n in range(2)]
    for n in G:
        S=sp.diag(*[1 if n in pair else -1 for pair in pairs])
        opt=system(fns,S)
        for i in (1,2):
            for j,row in enumerate(evaluate(opt,S,i)):
                optical[i-1][j]+=row
    for (A2,c),out in zip(results,optical):
        a,b,m=out[0]
        assert a>0 and b>0 and m==0 and all(x[0]==x[1]==0 for x in out[1:])
        d=sp.Matrix([v[2] for v in out[1:]])
        yield V,A2,c,d,a*b

def show(a,n=19):
    return str(sp.N(a,n))

def main():
    V0,A0,c0,d0,Y0=pieces()
    data=[(V0,A0,c0,d0,Y0),*enlarged()]
    area=sp.diag(0,1,R(3,2),R(3,2))
    table=[["level","s","area_case","Y","M_p","kappa","z_p","b1_p","b2_p","b3_p","kappa_bound","s_kappa_limit"]]
    matrices=[["level","coordinate","Theta_i","M_i"]+["V_"+x for x in "z123"]+["A_"+x for x in "z123"]]
    for i,(V,A,c,d,Y2) in enumerate(data):
        Y=sp.sqrt(sp.N(Y2,70)) # Exact signs. Only the displayed square roots are rounded.
        print("Level",i,flush=True)
        assert V==V0 and V.det()==R(109,30)
        assert all(H[:n,:n].det()>0 for n in range(1,5) for H in [V,A])
        print("All leading minors of V and A are positive.")
        for a in G:
            matrices.append([i,"z123"[a]]+[show(x,45) for x in [c[a],d[a],*V.row(a),*A.row(a)]])
        numer=d.dot(A.inv()*c)
        assert numer!=0
        limit=numer/Y
        print("s times kappa in the large strength limit",show(limit))
        J=(2*V).inv()
        bound2=c.dot(J*c)*d.dot(J*d)
        bound=sp.sqrt(sp.N(bound2/Y2,70))
        print("Global absolute upper bound",show(bound))
        for s in [0,1,10,100]:
            H=2*V+s*A
            f=-H.inv()*c
            b=-d.dot(f)/Y
            assert d.dot(f)**2<bound2
            clamp=d[0]*c[0]/(Y*H[0,0])
            print("s",s,"free surface without area cost",show(b),"clamped",show(clamp))
            if s==1:
                assert abs(clamp/R(["3.66868199222546e-23","5.27343028836945e-17","-5.98014656217093e-16"][i])-1)<R(1,10**13)
                if i==0: print("Free/clamped factor",show(b/clamp))
            for lbl,g in [("no_surface_cost",f),("clamped",sp.Matrix([-c[0]/H[0,0],0,0,0]))]:
                upper,tail=(bound,limit) if lbl=="no_surface_cost" else (
                    abs(d[0]*c[0])/(Y*2*V[0,0]),d[0]*c[0]/(Y*A[0,0]))
                table.append([i,s,lbl]+[show(v,40) for v in [Y,d.dot(g),-d.dot(g)/Y,*g,upper,tail]])
        # Interpolate the determinant of a bordered 4 by 4 pencil.
        # At fixed s the face block has rank three, so at most a cubic in w.
        w=sp.Symbol("w")
        N=sp.interpolate([(j,-(2*V+2*j*area+A).row_join(c).col_join(d.T.row_join(sp.zeros(1))).det(method='berkowitz')) for j in range(4)],w)
        assert N.subs(w,4)==-(2*V+8*area+A).row_join(c).col_join(d.T.row_join(sp.zeros(1))).det(method="berkowitz")
        print("Numerator signs with rising surface cost at s=1",*[int(sp.sign(N.coeff(w,k))) for k in range(4)])
        assert [sp.sign(N.coeff(w,k)) for k in range(4)]==[[1,1,1,1],[-1,-1,-1,1],[-1,-1,-1,-1]][i]
        if i==1:
            left=0
            right=1
            while N.subs(w,right)<0:
                right*=2
            for k in range(70):
                mid=(left+right)*R(1,2)
                if N.subs(w,mid)>0: right=mid
                else: left=mid
            assert R(311658249,100000)<left<right<R(311658250,100000)
            print("Level 1 zero at s=1 lies in (3116.58249,3116.58250).")
        if i==0:
            s=sp.Symbol("s")
            H=2*V+2*w*area+s*A
            D=H.det(method="domain-ge")
            num=-H.row_join(c).col_join(d.T.row_join(sp.zeros(1))).det(method="domain-ge")
            for h in [num,D,num*D.diff(s)-D*num.diff(s),num*D.diff(w)-D*num.diff(w)]:
                poly=sp.Poly(h,s,w)
                assert min(poly.coeffs())>0 and poly.coeff_monomial(1)>0
                print("Positive coefficient count",len(poly.terms()))
    out=Path(__file__).resolve().parent/"results"
    out.mkdir(exist_ok=True)
    for name,rows in [("affine_response",table),("affine_matrices",matrices)]:
        with (out/(name+".csv")).open("w",encoding="utf-8",newline="") as fp:
            csv.writer(fp,lineterminator="\n").writerows(rows)

if __name__=="__main__":
    main()
