"""Appendix X. Scalar interior test on the regular 16-simplex specimen.
No observed angle enters. Requires NumPy and mpmath, as used by SymPy.
Execute with assertions enabled. One phase field has 17 coefficients.
"""
import csv
from pathlib import Path
from fractions import Fraction as Fr
from itertools import product
from math import factorial as fac, prod
import numpy as np
from mpmath import mp

if not __debug__:
    raise RuntimeError("Enable assertions.")
mp.dps = 72
cells = list(product((-1,1), repeat=4))
pairs = [(0,1),(0,2),(0,3),(2,3),(3,1),(1,2)]
eps = mp.mpf("1e-57")
B = 5**5  # Scale each interior basis function to unit maximum.
n = 17
I = np.eye(6, dtype=object)
W = np.roll(I, 3, axis=0)
S = [np.diag([1 if k in p else -1 for p in pairs]).astype(object) for k in range(4)]


def zero(shape):
    return np.full(shape, mp.zero, dtype=object)


def scalar(x):
    return mp.mpf(x.numerator) / x.denominator


def exact_terms(sig):
    # Mean of (z lambda_0 + u B product(lambda) + r.lambda)^m.
    a,b,c,d = sig
    r = [Fr(1+a,2),Fr(b-1,2),Fr(c,2),Fr(d)]
    def moment(m,l,k):
        h = m-l-k
        if h<0:
            return Fr(0)
        value = Fr(0)
        for powers in product(range(h+1), repeat=4):
            if sum(powers)==h:
                value += prod(t**p * Fr(fac(p+k),fac(p)) for p,t in zip(powers,r))
        return value * Fr(24*fac(m)*fac(l+k)*B**k,fac(l)*fac(k)*fac(4+m+4*k))
    rb = sum(r)
    gb = Fr(4*2*2**3 * B**2 * 24,fac(12)) # mean |grad b|^2
    grad = {(0,0):sum(v*v for v in r)/2,(1,0):-rb,(2,0):Fr(2),(0,2):gb/2}
    for l in range(5):
        for k in range(5-l):
            m2 = moment(2,l,k)
            V = grad.get((l,k),0) + (moment(4,l,k)-2*m2+int(l+k==0))/4
            chi = (int(l+k==0)+m2)/2
            yield l,k,scalar(V),scalar(chi)


terms = [list(exact_terms(sig)) for sig in cells]


def coercivity():
    # Exact check of the two-by-two bound on the local phase mass.
    m00,m01,m11=Fr(1,15),Fr(B,5*15120),Fr(B**2*24*32,fac(14))
    gb=Fr(4*2*2**3*B**2*24,fac(12))
    assert 4>16*m00 and (4-16*m00)*(gb/16-16*m11)>(16*m01)**2
    # For the worst local correction the identity is
    # 9(1+t)^2 - 16(3t-1) = (3t-5)^2.
    assert (9+16,18-48,9)==(25,-30,9)
    assert 1-(1+5*Fr(9,8))/16==Fr(75,128)
    assert 4*Fr(27,32)-Fr(23,8)>0


def jets(y):
    # The two local variables in cell j have global indices 0 and j+1.
    V, V1, V2 = mp.zero,zero(n),zero((n,n))
    w, w1, w2 = zero(16),zero((16,n)),zero((16,n,n))
    for r,local in enumerate(terms):
        j = r+1
        z = [y[0]**k for k in range(5)]
        u = [y[j]**k for k in range(5)]
        for l,k,v,c in local:
            V += v*z[l]*u[k]
            w[r] += c*z[l]*u[k]
            for i,a in ((0,1),(j,0)):
                q = (l if a else k)*z[l-a]*u[k-1+a]
                V1[i] += v*q
                w1[r,i] += c*q
                for h,b in ((0,1),(j,0)):
                    d = (l if a else k)*(l-a if b else k-1+a)*z[l-a-b]*u[k-2+a+b]
                    V2[i,h] += v*d
                    w2[r,i,h] += c*d
    return V/16,V1/16,V2/16,w,w1,w2


def radial(sig):
    D = np.zeros((6,8),dtype=object)
    for q,(i,j) in enumerate(pairs):
        D[q,2*i+int(sig[i]>0)] = 2*sig[i]*sig[j]
        D[q,2*j+int(sig[j]>0)] = -2*sig[i]*sig[j]
    assert not any(D.sum(axis=1))
    return D


D8 = np.array([radial(t) for t in cells])
D = D8[:,:,:7]
Dtr = D.transpose(0,2,1)


def inv(A):
    return np.array((mp.matrix(A.tolist())**-1).tolist(),dtype=object)


def radial_solution(w,sign):
    G = Dtr@sign
    L = inv(np.sum(w[:,None,None]*(G@D),axis=0))
    Y = -L@np.sum(w[:,None,None]*G,axis=0)
    F = I + D@Y
    Fg = F.transpose(0,2,1)@sign
    local = Fg@F
    Q = np.sum(w[:,None,None]*local, axis=0)/16
    res = np.sum(w[:,None,None]*(D8.transpose(0,2,1)@sign@F),axis=0)
    assert np.max(abs(res))<eps
    return Q,local,G@F,L


def mixed(source):
    Q,local,cells_G,L = source
    a = np.trace(Q)/6
    t = np.trace(W@Q)/6
    aj = np.trace(local,axis1=1,axis2=2)/96
    tj = np.trace(W@local,axis1=1,axis2=2)/96
    return a,t,aj,tj


def equilibrium(y,s,p):
    V,V1,V2,w,w1,w2 = jets(y)
    src = radial_solution(w,I)
    a,t,aj,tj = mixed(src)
    v = (s*aj + p*tj)/2
    grad = V1 + v@w1
    # Hessian contribution from differentiating the seven loaded radial rows.
    G = src[2]
    j = G.reshape(16,42)
    k = (src[3]@G@(s*I+p*W)).reshape(16,42)
    H = V2 + np.sum(v[:,None,None]*w2,axis=0) - (w1.T@j)@(k.T@w1)/96
    assert np.max(abs(H-H.T))<eps
    return grad,H,w,w1,a,t,w1.T@aj,w1.T@tj


def solve(s,p,start):
    y = start.copy()
    for it in range(12):
        state = equilibrium(y,s,p)
        grad,H=state[:2]
        if np.max(abs(grad))<eps:
            mp.cholesky(mp.matrix(H.tolist()))
            return y,state
        y -= np.array(mp.lu_solve(mp.matrix(H.tolist()),mp.matrix(grad.tolist())).tolist(),dtype=object)[:,0]
    raise RuntimeError("Stationary solve failed")


def optics(w):
    out = zero(3)
    rows = zero((16,3))
    for g in S:
        Q,local,_,_ = radial_solution(w,g)
        for k,P in enumerate((I+g,g-I,W)):
            out[k] += np.trace(P@Q)/24
            rows[:,k] += np.trace(P@local,axis1=1,axis2=2)/384
    return out,rows


permutation = [0]+[1+cells.index((-b,-a,-c,-d)) for a,b,c,d in cells]


def reflect(y):
    return -y[permutation]


def symmetry():
    # Away from a symmetric mark use reversed p and a reflected body.
    x = np.array([mp.mpf((i*i+1)%19)/80 for i in range(n)],dtype=object)
    U,V=jets(x),jets(reflect(x))
    assert abs(U[0]-V[0])<eps
    assert max(abs(U[1]-reflect(V[1])))<eps
    assert max(abs(np.array([0]+list(U[3]))[permutation][1:]-V[3]))<eps
    a,t=equilibrium(x,3,1),equilibrium(reflect(x),3,-1)
    assert max(abs(a[0]-reflect(t[0])))<eps
    assert np.max(abs(a[1]-t[1][permutation,:][:,permutation]))<eps
    assert abs(a[4]-t[4])+abs(a[5]+t[5])<eps
    A,B,M=optics(a[2])[0]
    E,C,N=optics(t[2])[0]
    assert abs(A-E)+abs(B-C)+abs(M+N)<eps


def report(s,check=True):
    y,state = solve(s,mp.zero,zero(n))
    grad,H,w,w1,a,theta,ga,gt=state
    Hinv = inv(H)
    yp,ys = -Hinv@gt/2,-Hinv@ga/2
    assert np.max(abs(H@yp+gt/2))<eps
    (e,b,m),rows = optics(w)
    de,db,dm = yp@w1.T@rows
    Y = mp.sqrt(e*b)
    kappa = -dm/Y
    assert max(abs(v) for v in [y[0],theta,m,de,db,ys[0]])<eps
    assert max(abs(reflect(yp)+yp))<eps
    assert max(abs(reflect(ys)-ys))<eps
    assert max(abs(reflect(y)-y))<eps
    if check:
        h = mp.mpf("1e-13")
        res=[]
        for p in (-h,h):
            x,t = solve(s,p,y)
            val,_ = optics(t[2])
            res.append((x,val[2],t[5]))
        x0,m0,t0 = res[0]
        x1,m1,t1 = res[1]
        assert abs((m1-m0)/(2*h*dm)-1)<mp.mpf("1e-22")
        assert abs((t1-t0)/(2*h*(gt@yp))-1)<mp.mpf("1e-22")
        assert max(abs((x1-x0)/(2*h)-yp))/max(abs(yp))<mp.mpf("1e-22")
    return [s,a,e,b,Y,max(abs(y)),max(abs(ys)),yp[0],max(abs(yp[1:])),gt@yp,dm,kappa],y,ys,yp


def main():
    coercivity()
    symmetry()
    V,g,H,w,w1,_=jets(zero(n))
    assert abs(2*sum(w)/16-1-scalar(Fr(2,15)))<eps
    a,t,aj,tj=mixed(radial_solution(w,I))
    v,rows=optics(w)
    assert abs(a-scalar(Fr(27741015234702083,48971545556843520)))<eps
    assert abs(tj@w1[:,0]-scalar(Fr(353,68016035495616)))<eps
    assert abs((w1.T@rows)[0,2]-scalar(Fr(1624230230153565869502319,50952292143407622661249076508187200)))<eps
    assert abs(H[0,0]-scalar(Fr(829,210)))<eps
    print("Unreleased reference, source and optical values and central stiffness passed.")
    head="s A A_o C_o Y max_y max_y_s z_p max_bubble_p Theta_p M_p kappa_local".split()
    fmt=lambda x:mp.nstr(x,18) if abs(x)>eps else '0'
    data=[]
    for s in [1,10]:
        vals,y,ys,yp=report(s)
        print(*[name+"="+fmt(v) for name,v in zip(head,vals)],flush=True)
        data.append((vals,y,ys,yp))
    (a,y,ys,yp),(b,_,_,_)=data
    # Compare the s=10 Hessian at the s=1 position. This is a diagnostic,
    # not an equilibrium. The phase gradient generally does not vanish.
    grad,H,w,w1,_,_,_,gt=equilibrium(y,10,0)
    assert max(abs(grad))>mp.mpf("1e-5")
    mp.cholesky(mp.matrix(H.tolist()))
    frozen=gt@inv(H)@w1.T@optics(w)[1][:,2]/(2*a[4])
    print("s=10 with phase position frozen at s=1, slope and ratio",fmt(frozen),fmt(frozen/a[-1]))
    h=mp.mpf("1e-13")
    d=(solve(1+h,0,y)[0]-solve(1-h,0,y)[0])/(2*h)
    assert max(abs(ys-d))/max(abs(ys))<mp.mpf("1e-22")
    ratio=b[-1]/a[-1]
    fixed=ratio*b[4]/a[4]
    print('Local ratio',fmt(ratio),'fixed-admittance denominator ratio',fmt(fixed))
    print('Symmetry, all radial rows and phase Hessians verified. Centered stationary tests passed.')
    out=Path(__file__).resolve().parent/'results'
    out.mkdir(exist_ok=True)
    with (out/'multiphase_cell.csv').open('w',encoding='utf-8',newline='') as f:
        writer=csv.writer(f,lineterminator='\n')
        writer.writerow(head+['kappa_fixed']+[f"{name}_{j}" for name in ["y","dy_ds","dy_dp"] for j in range(17)])
        for vals,y,ys,yp in data:
            row=vals+[-vals[-2]/a[4]]+list(y)+list(ys)+list(yp)
            writer.writerow([mp.nstr(v,42) if abs(v)>eps else '0' for v in row])

if __name__=="__main__":
    main()
