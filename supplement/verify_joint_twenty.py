"""Appendix X. Twenty free coordinates on the original radial field space.
Requires verify_multiphase_cell.py in this directory. No external dataset.
"""
import sys
sys.dont_write_bytecode=True
from verify_multiphase_cell import (mp,cells,zero,pairs,jets,solve,inv,radial_solution,
    mixed,optics,I,W,S,B,eps,fac,scalar,Fr)
from pathlib import Path
import numpy as np
import csv

if not __debug__:
    raise RuntimeError("Enable assertions.")
gb=scalar(Fr(64*24*B**2,fac(12)))
J=np.eye(4,dtype=object)
C=np.array(cells,dtype=object)
g=np.array([[mp.mpf(1+a)/2,mp.mpf(1-b)/2,mp.mpf(".5"),mp.one] for a,b,c,d in cells],dtype=object)
basis=np.eye(3,dtype=object)

def chart(b):
    a,v,w=b
    L=np.array(mp.expm(mp.matrix([[-a,0,-v,-w],[0,a,v,w],[-v,v,0,0],[-w,w,0,0]])).tolist(),dtype=object)
    T=np.array([[L[i,u]*L[j,v]-L[i,v]*L[j,u] for u,v in pairs] for i,j in pairs],dtype=object)
    assert np.max(abs(T.T@W@T-W))<eps
    return L@L,T

def values(y,b,s,p=mp.zero,probe=False):
    # Recompute the pulled field matrices at each actual deformation.
    G,T=chart(b)
    V,dV,_,w,w1,_=jets(y)
    E=G-J
    h=g-y[0]*C
    da=np.sum(C*(C@E),axis=1)
    db=gb*(np.trace(E)+da)/8
    V+=(np.sum(h*(h@E))+np.sum(y[1:]**2*db))/32
    dV[0]-=np.sum(C*(h@E))/16
    dV[1:]+=y[1:]*db/16
    A,t,aj,tj=mixed(radial_solution(w,T.T@T))
    energy=V+(s*A+p*t)/2
    grad=dV+w1.T@(s*aj+p*tj)/2
    m=sum(np.trace(W@radial_solution(w,T.T@normal@T)[0]) for normal in S)/24 if probe else mp.zero
    return energy,grad,t,m

def joint(s,h):
    y,st=solve(s,mp.zero,zero(17))
    _,H0,w,w1,_,_,_,c0=st
    (a,b,m),rows=optics(w)
    Y=mp.sqrt(a*b)
    H=zero((20,20))
    H[:17,:17]=H0
    c,d=zero(20),zero(20)
    c[:17]=c0
    d[:17]=w1.T@rows[:,2]
    E0,dy,t,m=values(y,zero(3),s,probe=True)
    assert max(abs(dy))<eps and abs(t)+abs(m)<eps
    def second(B):
        return (values(y,B,s)[0]+values(y,-B,s)[0]-2*E0)/h**2
    for i,e in enumerate(basis):
        Ep,gp,tp,mp1=values(y,h*e,s,probe=True)
        Em,gm,tm,mm1=values(y,-h*e,s,probe=True)
        assert abs(Ep-Em)<eps
        H[:17,17+i]=H[17+i,:17]=(gp-gm)/(2*h)
        c[17+i]=(tp-tm)/(2*h)
        d[17+i]=(mp1-mm1)/(2*h)
        H[17+i,17+i]=(Ep+Em-2*E0)/h**2
        for j in range(i):
            H[17+i,17+j]=H[17+j,17+i]=(second(h*(e+basis[j]))-H[17+i,17+i]-H[17+j,17+j])/2
    mp.cholesky(mp.matrix(H.tolist()))
    z=-inv(H)@c/2
    K=H[17:,17:]-H[17:,:17]@inv(H0)@H[:17,17:]
    dc=d[17:]-H[17:,:17]@inv(H0)@d[:17]
    cc=c[17:]-H[17:,:17]@inv(H0)@c[:17]
    clamp=d[:17]@inv(H0)@c[:17]/(2*Y)
    extra=dc@inv(K)@cc/(2*Y)
    total=-d@z/Y
    assert abs((clamp+extra)/total-1)<mp.mpf('1e-45')
    # Test the complete tangent by perturbing the physical energy and
    # re-solving all fields at displaced configurations, without the Hessian.
    step=mp.mpf("1e-11")
    def force(t):
        u=y+t*z[:17]
        f=t*z[17:]
        _,gr,_,M=values(u,f,s,t,True)
        Bgrad=[(values(u,f+h*e,s,t)[0]-values(u,f-h*e,s,t)[0])/(2*h) for e in basis]
        return np.concatenate((gr,Bgrad)),M
    pp,m1=force(step)
    pm,m2=force(-step)
    assert max(abs((pp-pm)/(2*step)))/max(abs(c))<mp.mpf("1e-21")
    assert abs((m1-m2)/(2*step*Y*total)+1)<mp.mpf("1e-21")
    return [s,Y,clamp,extra,total]+list(z)

def main():
    (Path(__file__).parent/"results").mkdir(exist_ok=True)
    rows=[]
    for s in (1,10):
        r=joint(s,mp.mpf("1e-15"))
        check=joint(s,mp.mpf("1e-14"))
        assert max(abs(u-v) for u,v in zip(r,check))<mp.mpf("1e-30")
        rows.append(r)
        print("s",s,"clamped, carrier correction, total",*[mp.nstr(v,18) for v in r[2:5]],flush=True)
    with (Path(__file__).parent/"results"/"joint_twenty.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.writer(f,lineterminator="\n")
        w.writerow(["s","Y","clamped","carrier_correction","total","fixed_total","z_p"]+
                   ["u"+str(j)+"_p" for j in range(1,17)]+["b1_p","b2_p","b3_p"])
        for r in rows:
            w.writerow([mp.nstr(v,22) for v in r[:5]+[r[4]*r[1]/rows[0][1]]+r[5:]])
    print("Local ratio",mp.nstr(rows[1][4]/rows[0][4],18))
    print("Common calibration ratio",mp.nstr(rows[1][4]*rows[1][1]/(rows[0][4]*rows[0][1]),18))
    print("Both twenty-variable Hessians positive. Block elimination and all force residuals passed.")
if __name__=="__main__":
    main()
