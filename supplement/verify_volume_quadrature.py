"""Appendix W. Independent volume quadrature and full stationary solve.
Run verify_bubble_fields.py first, or use the archived coefficient table.
No local Schur elimination or exact simplex moment formulas are used here.
"""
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
    # Each direction is accumulated independently. Fix the FIRST radial edge.
    parts=np.zeros((6,3,141,141))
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
        for r,(l,k) in enumerate(pairs):
            V=np.zeros((9,21))
            V[0,r]=1
            V[0,6:13]=2*(G[l,0]*radial[k]-G[k,0]*radial[l])
            for p in (0,4):
                V[p+1+l,13+p+k]=1
                V[p+1+k,13+p+l]=-1
            for n,H in enumerate(grams):
                parts[r,n][np.ix_(ids,ids)] += V.T@H@V/16
    return parts

def full(parts,signs,level):
    idx=np.r_[0:13,[13+8*j+k for j in range(16) for k in range(4*level)]].astype(int)
    T,Tz,Tzz=np.einsum("i,ijkl->jkl",signs,parts)[:,idx][:,:,idx]
    A=T[6:,6:]
    P=np.vstack((I,-np.linalg.solve(A,T[6:,:6])))
    assert abs((T@P)[6:]).max()<1e-12
    G=(Tz@P)[6:]
    return P.T@T@P,P.T@Tz@P,P.T@Tzz@P-2*G.T@np.linalg.solve(A,G)

def project(parts,level):
    Q,Qz,Qzz=full(parts,np.ones(6),level)
    y=np.array([Q.trace(),(W@Qz).trace(),Qzz.trace()])/6
    t=np.zeros(3)
    for normal in range(4):
        s=np.array([1 if normal in pair else -1 for pair in pairs])
        S=np.diag(s)
        q,g,_=full(parts,s,level)
        t += np.array([((I+S)@q).trace(),((S-I)@q).trace(),(W@g).trace()])/24
    return np.r_[y,t]

def main():
    parts=assemble()
    data=[project(parts,l) for l in range(3)]
    with (Path(__file__).parent/"results/bubble_coefficients.csv").open() as fp:
        rows=list(csv.DictReader(fp))
    assert len(rows)==5
    for row in rows:
        i,j=int(row["optical_level"]),int(row["source_level"])
        a,t,h=data[j][:3]
        e,b,m=data[i][3:]
        zp=-t/(829/105+h)
        k=-m*zp/np.sqrt(e*b)
        ref=np.array([float(row[key]) for key in ("A0","Theta_z","A_zz","A_o","C_o","M_z","z_p","kappa")])
        actual=np.array([a,t,h,e,b,m,zp,k])
        np.testing.assert_allclose(actual[:6],ref[:6],rtol=1e-10,atol=2e-14)
        np.testing.assert_allclose(actual[-2:],ref[-2:],rtol=1e-5,atol=0)
        assert np.sign(k)==np.sign(ref[-1])
        print("Quadrature and simultaneous stationary solve passed for optical/source levels",i,j)
    print("All five signs and magnitudes independently reproduced within relative tolerance 1e-5.")
if __name__=="__main__":
    main()
