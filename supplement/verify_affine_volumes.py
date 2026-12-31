"""Independent check of Appendix X. Full volume solves, perturbations of the
actual embedding and no analytic matrix derivatives. Run verify_affine_joint.py
first or use the archived results tables. The quadrature is that of Appendix W.
"""
from scipy.linalg import expm
import csv
from itertools import product
from pathlib import Path
import numpy as np
from scipy.special import roots_jacobi

if not __debug__:
    raise RuntimeError("Enable assertions.")
pairs = [(0,1),(0,2),(0,3),(2,3),(3,1),(1,2)]
I = np.eye(6)
W = np.roll(I,3,0)

def rule():
    # Four independent stick coordinates, with the Jacobian in the weights.
    ab = [roots_jacobi(7,3-i,0) for i in range(4)]
    v = np.array(np.meshgrid(*[(x+1)/2 for x,w in ab],indexing="ij")).reshape(4,-1)
    weight = 24*np.prod(np.array(np.meshgrid(
        *[w/2**(4-i) for i,(x,w) in enumerate(ab)],indexing="ij")),axis=0).ravel()
    free = np.vstack((np.ones_like(weight),np.cumprod(1-v,axis=0)))
    lam = np.vstack((v*free[:-1],free[-1])).T
    np.testing.assert_allclose(weight@lam, .2, atol=1e-15,rtol=1e-13)
    return lam, weight

def assemble():
    lam,w=rule()
    # Use the first radial gauge.
    cells=[]
    for j,sig in enumerate(product((-1,1),repeat=4)):
        sig=np.array(sig)
        a,b,c,d=sig
        phi=lam@np.array([0,(1+a)/2,(b-1)/2,c/2,d])
        G=np.column_stack((-sig,np.diag(sig)))
        B=lam.prod(axis=1)
        dB=(B[:,None]/lam)@G.T
        dL=lam[:,0,None]*dB+B[:,None]*G[:,0]
        basis=np.column_stack((np.ones_like(B),dB,dL))
        # Rescale the interior coordinates for this floating-point solve.
        basis[:,1:]*=1000
        weights=[(1+phi**2)/2,phi*lam[:,0],lam[:,0]**2]
        grams=[basis.T@((w*v)[:,None]*basis) for v in weights]
        ids=np.r_[0:13,13+8*j:21+8*j]
        # Whitney radial potentials on this orthant are
        # lambda0 d(lambda_i) - lambda_i d(lambda0).
        edges=np.zeros((4,8))
        edges[np.arange(4),2*np.arange(4)+(sig>0)]=np.ones(4)
        radial=G[:,1:]@edges[:,1:]
        P=np.zeros((6,9,21))
        for r,(l,k) in enumerate(pairs):
            P[r,0,r]=1
            P[r,0,6:13]=2*(G[l,0]*radial[k]-G[k,0]*radial[l])
            for off in (0,4):
                P[r,1+off+l,13+off+k]=1
                P[r,1+off+k,13+off+l]=-1
        cells.append((np.ix_(ids,ids),P.reshape(54,21),grams))
    return cells

def embedding(y):
    _,a,b,c=y
    L=expm(-np.array([[a,0,b,c],[0,-a,-b,-c],[b,-b,0,0],[c,-c,0,0]]))
    return np.array([[L[i,u]*L[j,v]-L[i,v]*L[j,u] for u,v in pairs] for i,j in pairs])

def solve(cells,level,y,normal=-1):
    z=y[0]
    X=embedding(y)
    s=np.array([1 if normal<0 or normal in pair else -1 for pair in pairs])
    S=X.T@(s[:,None]*X)
    H=np.zeros((141,141),dtype=S.dtype)
    for ids,P,(g,gz,gzz) in cells:
        H[ids]+=P.T@np.kron(S,g+z*gz+z*z*gzz/2)@P/16
    inds=list(range(13))+[13+8*j+k for j in range(16) for k in range(4*level)]
    H=H[np.ix_(inds,inds)]
    Y=-np.linalg.solve(H[6:,6:],H[6:,:6])
    Q=H[:6,:6]+H[:6,6:]@Y
    if normal<0:
        return np.trace(Q)/6,np.trace(W@Q)/6
    return np.array([((I+np.diag(s))@Q).trace(),((np.diag(s)-I)@Q).trace(),(W@Q).trace()])/24

def results(cells,level):
    def energy(y):
        return solve(cells,level,y)[0]
    def optical(y):
        return sum(solve(cells,level,y,n) for n in range(4))
    eye=np.eye(4)
    c,d=np.zeros(4),np.zeros(4)
    for i,e in enumerate(eye):
        h=1e-21
        c[i]=solve(cells,level,1j*h*e)[1].imag/h
        d[i]=optical(1j*h*e)[2].imag/h
    a,b,_=optical(np.zeros(4))
    def directional(e):
        # Imaginary step and symmetric real step, extrapolated at fourth order.
        def hess(h):
            return (energy((h+1j*h)*e)-energy((-h+1j*h)*e)).imag/(2*h*h)
        return (4*hess(.0005)-hess(.001))/3
    A=np.diag([directional(e) for e in eye])
    for i,e in enumerate(eye):
        for j in range(i):
            A[i,j]=A[j,i]=(directional(e+eye[j])-A[i,i]-A[j,j])/2
    return A,c,d,np.sqrt(a*b)

def main():
    home=Path(__file__).resolve().parent/"results"
    H=np.loadtxt(home/"affine_matrices.csv",delimiter=",",skiprows=1,usecols=range(2,12))
    with (home/"affine_response.csv").open() as f:
        ref=list(csv.DictReader(f))
    cells=assemble()
    for level in range(3):
        A,c,d,Y=results(cells,level)
        T=H[4*level:4*level+4]
        V=T[:,2:6]
        assert np.max(np.abs(A-T[:,6:]))<5e-9
        assert np.max(np.abs(c-T[:,0]))<5e-15
        np.testing.assert_allclose(d,T[:,1],rtol=1e-6,atol=2e-14)
        for r in ref:
            if int(r['level'])!=level:
                continue
            s=float(r['s'])
            n=4 if r["area_case"]=="no_surface_cost" else 1
            y=-np.linalg.solve((2*V+s*A)[:n,:n],c[:n])
            k=-d[:n]@y/Y
            assert abs(Y-float(r['Y']))<5e-12
            assert abs(k/float(r['kappa'])-1)<1e-4
        print("Level",level,"volume integration and full interior solve passed.")
    print("All 24 signed slopes including the weak limits reproduced to relative tolerance 1e-4.")
if __name__=="__main__":
    main()
