"""Appendix Q. Material contrast and electromagnetic registration.
Python 3 and SymPy. Run with assertions enabled. No network or data files.
Cell weights, phase boundary data and transfer rules are controlled tests.
Angles are computed only after deriving the material and transfer results.
"""
from itertools import permutations,combinations,product
from fractions import Fraction as F
from math import degrees,asin,comb, factorial

import csv
from pathlib import Path
import sympy as s

OUT=Path(__file__).resolve().parent/'results'
pairs=list(combinations(range(4),2))
signs=list(product((-1,1),repeat=4))
W=s.Matrix(6,6,lambda i,j:s.LeviCivita(*pairs[i],*pairs[j]))
def wedge(u,v):
    return s.Matrix([u[i]*v[j]-u[j]*v[i] for i,j in pairs])
def cells(G):
    blocks=[]
    for sig in signs:
        D=s.zeros(6,8)
        for i,t in enumerate(sig):
            D[:,2*i+int(t>0)]=2*wedge(-G*s.Matrix(sig),t*G[:,i])
        assert D*s.ones(8,1)==s.zeros(6,1)
        blocks.append(D[:,:7])
    return blocks

def orbits():
    # Bitmask permutations of signs and coordinate labels. Complement swaps weights.
    perms=[[signs.index(tuple(sig[i] for i in perm)) for sig in signs]
           for perm in permutations(range(4))]
    maps=[[1<<(i^j) for j in perm] for i in range(16) for perm in perms]
    left=set(range(1<<16))
    for k in range(9):
        for S in combinations(range(16),k):
            mask=sum(1<<q for q in S)
            if mask not in left:
                continue
            images={sum(m[i] for i in S) for m in maps}
            ids=images|{65535^i for i in images}
            assert ids<=left
            left-=ids
            yield S,len(ids)
    assert not left

def scaled_solve(A,B):
    # Integer Gauss-Jordan elimination. A positive definite, no row exchanges.
    n=len(A)
    aug=[row+[B[k][i] for k in range(6)] for i,row in enumerate(A)]
    prev=1
    for k in range(n):
        row=aug[k]
        pivot=row[k]
        assert pivot>0
        for i in range(n):
            if i==k:continue
            v=aug[i]
            for j in range(k+1,n+6):
                val=v[j]*pivot-v[k]*row[j]
                assert val%prev==0
                v[j]=val//prev
        prev=pivot
    return prev,[row[n:] for row in aug]

def polyval(p,t):
    r=0
    for v in p[::-1]:r=t*r+v
    return r

def engine(D):
    gram=[d.T*d for d in D]
    T=sum(gram,s.zeros(7))
    assert sum(D,s.zeros(6,7))==s.zeros(6,7)
    # The three polynomials det(A), 96 det(A) times scalar and signed levels.
    # Use integer evaluations for t=1,...,9. t=10 gives an independent check.
    V=s.Matrix(9,9,lambda i,j:(i+1)**j).inv()
    def ints(m):
        return [[int(v) for v in row] for row in m.tolist()]
    def calc(S):
        selected=sum((gram[i] for i in S),s.zeros(7))
        base=ints(T-selected)
        increment=ints(selected)
        B=sum((D[i] for i in S),s.zeros(6,7))
        Bw=ints(W*B)
        B=ints(B)
        values=[]
        for t in range(1,11):
            mat=[[base[i][j]+t*increment[i][j] for j in range(7)] for i in range(7)]
            det,X=scaled_solve(mat,B)
            def contract(C):
                return sum(C[i][j]*X[j][i] for i in range(6) for j in range(7))
            values.append([det,6*(16+len(S)*(t-1))*det-(t-1)**2*contract(B),
                          -(t-1)**2*contract(Bw)])
        coef=(V*s.Matrix(values[:9])).T
        assert all(c.is_Integer for c in coef)
        poly=ints(coef)
        assert [polyval(p,10) for p in poly]==values[-1]
        assert poly[0][-1]==0 and min(poly[0]+poly[1])>=0
        return poly
    return calc

def ratio_bounds(P,N):
    assert all(a or not b for a,b in zip(P,N))
    return max(F(abs(n),a) for a,n in zip(P,N) if a)
def scan():
    data=[]
    solve=engine(cells(s.eye(4)))
    for S,size in orbits():
        d,P,N=solve(S)
        r=ratio_bounds(P,N)
        data.append((r,S,size,d,P,N))
    return sorted(data,reverse=True)

def save(name,rows):
    OUT.mkdir(exist_ok=True)
    with (OUT/name).open('w',newline='',encoding='utf-8') as f:
        csv.writer(f,lineterminator='\n').writerows(rows)

def zero(val):
    for z in val if isinstance(val,s.MatrixBase) else [val]:
        assert s.cancel(z)==0, z

def dynamic_tests():
    a,n,a0,K,C,L,x,p,h,b,D=s.symbols('a n a0 K C L x p h b D')
    # Odd coordinate h about a stable symmetric equilibrium.
    q=(K*h*h+(a+L*h*h/2)*x+C*h*p)/2
    eq=s.solve(s.diff(q,h),h)[0]
    inv=s.factor(1/(C*s.diff(eq,p)/a))
    zero(s.diff(inv,x)+a*L/C**2)
    zero(s.diff(q.subs(h,eq),p,2)*2-C*s.diff(eq,p))
    # Independent bordered response with two coupled directions and one constraint.
    H=s.Matrix([[4,1,0],[1,3,1],[0,1,3]])
    T=s.Matrix([[1,0],[0,1],[1,1]])
    row=s.Matrix([[-1,-1,1]])
    d=s.Matrix([2,-1,3])
    S=T*(T.T*H*T).inv()*T.T
    border=H.row_join(row.T).col_join(row.row_join(s.zeros(1)))
    direct=border.inv()*(-C*d/2).col_join(s.zeros(1,1))
    zero(direct[:3,:]+S*d*C/2)
    # Static transfer under a general scalar excitation shear.
    ell=s.symbols('ell')
    prim=(a*(h*h+b*b)+2*n*h*b)/2
    opt=prim.subs(h,D-ell*b)
    blocks=s.hessian(opt,(D,b))
    zero(blocks.det()-(a*a-n*n))
    zero(blocks[0,1]/blocks[0,0]-(n/a-ell))
    conserved=prim.subs(h,(a0*D-n*b)/a)
    zero(conserved-(a0*a0*D*D+(a*a-n*n)*b*b)/(2*a))
    # Fully relaxed propagation for the positive self-dual preparation.
    R,v=s.symbols('R v')
    G=s.Matrix([[a,n],[n,a]])
    M=G-x*R*s.ones(2)/2
    zero((G.adjugate()*M-v*s.eye(2)).det()-
         ((a-n)*(a+n)-v)*((a-n)*(a+n-x*R)-v))
    print('Constrained susceptibility, work, conserved transfer, shear and relaxed cones: exact')

def plateau_tests():
    # Exact checks of the one-plane nodal null on both geometries.
    Gs=[s.eye(4),s.Matrix([[100,15,-8,5],[0,92,12,-7],[0,0,108,11],[0,0,0,95]])/100]
    v=s.Matrix(s.symbols('v:4'))
    for M in Gs:
        G=M.inv().T
        blocks=cells(G)
        B=sum(((1+v.dot(s.Matrix(sig)))*m for sig,m in zip(signs,blocks)),s.zeros(6,7))
        for i in range(7):
            zero(B[:,i]+16*(2*(i%2)-1)*wedge(G*v,G[:,i//2]))
        zero(B.T*W*B)
    # Every binary mask consistent with weak monotonicity and the
    # common central phase has no nonzero signed coefficient (checked below).
    print('Affine nodal weight and interior redistribution on both meshes: exact')

def weak_monotone_mask(S):
    # Necessary condition only. All equal adjacent active pairs must
    # have one and the same value, namely the central weight.
    shared=set()
    for j in [1,2,4,8]:
        pairs={(int(i in S),int(i+j in S)) for i in range(16) if not i&j}
        if (1,0) in pairs and (0,1) in pairs:
            return False
        if (1,0) in pairs or (0,1) in pairs:
            shared.update(a for a,b in pairs if a==b)
    return len(shared)<2

def phase_test():
    # Regular volume-normalized scalar element, nonuniform nodal phase.
    z=s.Symbol('z')
    weights=[]
    v0=s.S.Zero
    for sig in signs:
        a,b,c,d=sig
        vals=[z,s.Rational(1+a,2),s.Rational(b-1,2),s.Rational(c,2),s.Integer(d)]
        # E phi^k = h_k(vals)/binom(4+k,k) on one 4-simplex.
        h=[s.S.One]+[s.S.Zero]*4
        for q in vals:
            for l in range(1,5):
                h[l]+=q*h[l-1]
        sec=s.expand(h[2]/15)
        weights.append((1+sec)/2)
        v0+=sum((z-q)**2 for q in vals[1:])/32+(h[4]/70-2*sec+1)/64
    zero(v0-v0.subs(z,-z))
    K=s.diff(v0,z,2).subs(z,0)
    assert K==s.Rational(829,210)
    for i,(a,b,c,d) in enumerate(signs):
        j=signs.index((-b,-a,-c,-d))
        zero(weights[j]-weights[i].subs(z,-z))
    ds=cells(s.eye(4))
    # A second radial gauge: delete the first column.
    for mats in [ds,[D[:,1:].row_join(-D*s.ones(7,1)) for D in ds]]:
        C=[w.subs(z,0) for w in weights]
        D=sum((c*m.T*m for c,m in zip(C,mats)),s.zeros(7))
        B=sum((c*m for c,m in zip(C,mats)),s.zeros(6,7))
        Y=-D.inv()*B.T
        lift=[s.eye(6)+m*Y for m in mats]
        Q=sum((c*t.T*t for c,t in zip(C,lift)),s.zeros(6))/16
        Qp=sum((w.diff(z).subs(z,0)*t.T*t for w,t in zip(weights,lift)),s.zeros(6))/16
        assert (W*Q).trace()==Qp.trace()==0
        A=Q.trace()/6
        C1=(W*Qp).trace()/6
        assert A==s.Rational(27741015234702083,48971545556843520)
        assert C1==s.Rational(353,68016035495616)
        zero(Q-sum(C)*s.eye(6)/16-B*Y/16)
    dp=-C1/(2*K)
    xi=dp*C1/A
    assert xi==-s.Rational(196259175,32587193415418470638038279562044)
    print('Stationary nonlinear phase control in two radial gauges. A, signed derivative, stiffness:',A,C1,K)
    print('Phase derivative and held optical slope in this control:',dp,xi)

def contrast_response(data):
    x=s.Symbol('x')
    _,_,_,den,pos,num=next(z for z in data if z[1]==(0,1,2,5))
    A=s.factor(polyval(pos,x+1)/(96*polyval(den,x+1)))
    T=s.factor(polyval(num,x+1)/(96*polyval(den,x+1)))
    zero(T-x**5*(48+9*x-x*x)/(16*(x+4)*(11*x*x+144*x+288)*(15*x**3+172*x*x+576*x+576)))
    def value(p):
        return p.subs(x,1)
    a,ap,app,c=map(value,[A,A.diff(x),A.diff(x,2),T.diff(x)])
    assert a==s.Rational(43930919,35590620)
    assert c==s.Rational(636055763,140743581331600)
    assert app==-s.Rational(480411135602597429,26089329794854529125)
    assert c/ap==s.Rational(1908167289,93909450868523)
    for g in [A+445*T,A-445*T,A.diff(x)+445*T.diff(x),A.diff(x)-445*T.diff(x)]:
        for poly in s.cancel(g).as_numer_denom():
            assert min(s.Poly(poly.subs(x,x-1),x).all_coeffs())>0
    print('Original mask at x=1. A, A1, A2, Theta1:',a,ap,app,c)
    print('Stiffness times contrast slope, stiffness times optical slope, reciprocal slope derivative:',
          -c/2,-c*c/(2*a),-a*app/(c*c))
    print('Squared signed/scalar response ratio for identical independent copies:',(c/ap)**2)


def certify(data):
    # Clear one common denominator. For R=u/v, map t=(1/R+R y)/(1+y).
    def range_bound(R):
        u,v=R.numerator,R.denominator
        tr=[[sum(comb(i,j)*comb(8-i,k-j)*u**(8-i+2*j)*v**(8+i-2*j)
                 for j in range(max(0,k+i-8),min(i,k)+1)) for i in range(9)] for k in range(9)]
        def transform(p):
            return [sum(a*b for a,b in zip(row,p)) for row in tr]
        vals={S:ratio_bounds(transform(P),transform(N)) for r,S,_,_,P,N in data if r}
        return max(vals.values()),vals[(0,1,2,5)]
    assert len(data)==222 and sum(item[2] for item in data)==65536
    assert sum(r!=0 for r,*_ in data)==47
    assert sum(m for r,S,m,*_ in data if r)==26688
    assert not any(r for r,S,*_ in data if weak_monotone_mask(S))
    assert data[0][0]==F(1456,278211)
    # Bracket sin(0.28 deg) using standard rational bounds on pi and alternating sums.
    rad_lo=F(3141592653589793,10**15)*F(7,4500)
    rad_hi=F(3141592653589794,10**15)*F(7,4500)
    def sinsum(q,n):
        return sum((-1)**k*q**(2*k+1)/factorial(2*k+1) for k in range(n))
    lower,upper=sinsum(rad_lo,4),sinsum(rad_hi,5)
    assert data[3][0]<lower<upper<data[2][0]
    assert range_bound(F(349513,1000))[0]<lower
    # The 3 equipotential contrast classes quoted attain the bound asymptotically.
    for r,S,m,d,P,N in data[:3]:
        assert P[-1]>0 and abs(F(N[-1],P[-1]))==r
        t=8192
        assert F(abs(polyval(N,t)),polyval(P,t)+96*polyval(d,t))>upper
    _,S,_,d,P,N=data[0]
    w=F(abs(polyval(N,512)),polyval(P,512)+96*polyval(d,512))
    assert w>upper
    print('All 65536 masks, 222 classes, 47 signed classes, 26688 signed patterns.')
    print('Sharp unrestricted binary ratio bound:',data[0][0], 'Top representative:',S)
    print('Strict threshold above 349.513 certified. Test pair (512,1):',w,degrees(asin(float(w))))
    header=['marked_cells','class_size','ratio_certificate','passes_monotone_edge_test']
    for key in ['det','scalar','signed']:
        header.extend('%s_%d'%(key,i) for i in range(9))
    rows=[header]
    for r,S,m,d,P,N in data:
        rows.append([' '.join(map(str,S)) or 'empty',m,r,int(weak_monotone_mask(S)),*d,*P,*N])
    save('binary_certificates.csv',rows)
    rows=[['weight_ratio_cap','all_masks_bound','original_mask_bound','all_degrees','original_degrees']]
    grid=sorted(set([F(n,10)*10**i for i in range(4) for n in
                      (10,11,12,14,16,18,20,22,25,28,30,32,35,40,45,50,55,60,65,70,80,90)]+
                    [F(10000),F(349513,1000)]))
    for cap in grid:
        hi,base=range_bound(cap)
        rows.append([format(float(cap),'.8g'),hi,base,
                     format(degrees(asin(float(hi))),'.10g'),
                     format(degrees(asin(float(base))),'.10g')])
    save('contrast_bounds.csv',rows)

if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Run with assertions enabled')
    dynamic_tests()
    plateau_tests()
    phase_test()
    data=scan()
    contrast_response(data)
    certify(data)
    print('All checks passed. Prescribed controls only. No ECL parameter was fitted.')
