"""Appendix W. Check endpoint matrices, magnetic release and identifiability.
Use the supplied results/bubble_coefficients.csv or run verify_bubble_fields.py.
The CSV uses one representative axis. The three axial copies coincide.
"""
import csv
from pathlib import Path
import mpmath as mp
import sympy as sp

if not __debug__:
    raise RuntimeError("Enable assertions.")
mp.mp.dps=90
I=mp.eye(2)
J=mp.matrix([[0,1],[-1,0]])
N=mp.matrix([[0,1],[0,0]])
base=Path(__file__).resolve().parent/"results"

def R(x,s):
    return I*mp.cos(x)-s*J*mp.sin(x)

def test(A,B):
    assert mp.norm(A-B)<mp.mpf("1e-65"),(A,B)

def readout(M):
    return M[0,1]-M[1,0]

def normalized_derivative(x,s,profile):
    # Differentiate the finite transfer in the total signed change.
    if profile=="ramp":
        def T(a):
            return mp.expm(-s*x*J+a*N)
        C=mp.sin(x)/x
        S=mp.mpf(0)
    else:
        pos={"mid":mp.mpf(".5"),"early":mp.mpf(".2"),"late":mp.mpf(".8")}[profile]
        def T(a):
            return R(x*(1-pos),s)*(I+a*N)*R(x*pos,s)
        C=mp.cos(x*(1-2*pos))
        S=mp.sin(x*(1-2*pos))
    d=mp.diff(T,0)
    a,b=mp.sin(x),mp.cos(x)
    test(d,mp.matrix([[s*(a-S),C+b],[C-b,s*(a+S)]])/2)
    dz=mp.diff(lambda t:(J+t*I)*T(t),0)
    test(dz,J*d+R(x,s))
    test(readout(R(x,s).T*d),1)
    # Record only terminal magnetic amplitudes and the same amplitudes later.
    def recovered(t,drift):
        initial=mp.matrix([[0,0],[1,1]])
        initial[:,0]=R(mp.pi/2+drift*t,s)*initial[:,0]
        end=T(t)*initial
        later=R(mp.pi/2-3*drift*t,s)*end
        guess=end.copy()
        guess[0,:]=s*later[1,:]
        return guess*mp.diag([-s,1])
    test(mp.diff(lambda t:recovered(t,0),0),d)
    skew=readout(R(x,s).T*mp.diff(lambda t:recovered(t,1),0))
    return d,dz,skew

def null_sequence():
    # Test the dual residual as a 2-form and integrate the box example.
    t=sp.Matrix(sp.symbols("t0:4"))
    I=sp.eye(4)
    k=I[:,0]+I[:,1]
    v=I[:,2]
    def wedge(u,v):
        return u*v.T-v*u.T
    def S(f):
        return 2*wedge(I[:,0],f[0,:].T)-f
    L=S(wedge(k,v))
    def into_D(g):
        return ((k.dot(g))*L-wedge(k,(g.T*L).T))/2
    assert L*k==sp.zeros(4,1) and into_D(k)==L
    rem=S(wedge(t,v))-into_D(t)
    def dot(A,B):
        return sp.expand((A.T*B).trace()/2)
    assert sp.expand(dot(rem,rem)-2*(t[0]-t[1])**2-t[2]**2-t[3]**2)==0
    # On (0,pi)^4, divide all integrals by ||psi||^2. The product of
    # two different partials has zero integral. All diagonal terms give 1.
    r,n=sp.symbols("psi n",positive=True)
    a,b=sp.symbols("a b") # cos and sin of the fast phase
    F=a*r*wedge(k,v)+b*wedge(t,v)/n
    def box(expr):
        poly=sp.Poly(sp.expand(expr),a,b,r,*t)
        val=0
        for ex,coeff in poly.terms():
            assert sum(ex[:2])==sum(ex[2:])==2
            if max(ex[:2])==2 and max(ex[2:])==2:
                val+=coeff/2
        return sp.factor(val)
    norm=box(dot(F,F))
    residual=box(dot(rem,rem)*b**2/n**2)
    assert sp.simplify(norm-1-3/(2*n**2))==0
    assert sp.simplify(residual/norm-6/(2*n**2+3))==0
    # Direct discrete quadrature by the exact periodic trapezoid rule for
    # sin^2, cos^2, sin*cos factors of one coordinate on [0,pi].
    import numpy as np
    for m in (2,4,12):
        N=2*m+5
        x=np.pi*np.arange(N)/N
        p=x[:,None]
        q=x[None,:]
        amp=np.sin(p)*np.sin(q)
        u=np.cos(p)*np.sin(q)
        w=np.sin(p)*np.cos(q)
        sn=np.sin(m*(p+q))
        cn=np.cos(m*(p+q))
        norm2=np.mean((amp*cn+sn*u/m)**2+(amp*cn+sn*w/m)**2+(amp*sn/m)**2)
        err2=np.mean((sn/m)**2*(2*(u-w)**2+2*amp**2))
        assert abs(err2/norm2-6/(2*m*m+3))<1e-14
    print("Null polarization, exact box norm and dual residual passed, including quadrature for n = 2, 4, 12.")


def magnetic():
    u=sp.Symbol("u",real=True)
    f=sp.cos(sp.pi*u)
    g=1+(1-2*f+3*sp.cos(2*sp.pi*u))/4
    assert sp.trigsimp(g-sp.Rational(11,24)-sp.Rational(3,2)*(f-sp.Rational(1,6))**2)==0
    for K in (sp.sin(sp.pi*u)/2,(1+f)/2):
        assert sp.integrate((g-1)*K,(u,0,1))==0
    assert sp.integrate(g,(u,0,1))==sp.Rational(5,4)
    print("Both magnetic kernels agree for positive densities of masses 1 and 5/4.")
    for x in [mp.pi/2,mp.pi,mp.mpf(".87")]:
        D={}
        for p in ["ramp","mid","early","late"]:
            values=[normalized_derivative(x,s,p) for s in (1,-1)]
            test((values[0][2]+values[1][2])/2,1)
            D[p]=(values[0][0][1,1]-values[1][0][1,1])/2
        for a,b in [("ramp","ramp"),("mid","mid"),("early","late")]:
            test(D[a]+D[b],mp.sin(x))
    print("Both launches, both signs, excitation, resonance, auxiliary phase errors and reflected preparations passed.")

def field_table():
    with (base/"bubble_coefficients.csv").open(encoding="utf-8") as f:
        data=list(csv.DictReader(f))
    assert [(v["optical_level"],v["source_level"]) for v in data]==[("0","0"),("1","0"),("1","1"),("2","0"),("2","2")]
    x=mp.pi/2
    solutions={(p,s):normalized_derivative(x,s,p) for p in ("ramp","mid") for s in (1,-1)}
    rows=[["optical_level","source_level","s","profile","x_over_pi","curl_sign","launch",
           "E_over_g0","b","H_over_g0","minus_D","dE_over_g0","db","dH_over_g0","d_minus_D","kappa_V27"]]
    def fmt(v):
        return "0" if abs(v)<mp.mpf("1e-75") else mp.nstr(v,32)
    for row in data:
        i,j=row["optical_level"],row["source_level"]
        theta,add,a,c,m,zp,k=[mp.mpf(row[n]) for n in ("Theta_z","A_zz","A_o","C_o","M_z","z_p","kappa")]
        z=-theta/(mp.mpf(829)/105+add)
        kap=-m*z/mp.sqrt(a*c)
        test(z/zp,1)
        test(kap/k,1)
        for p in ("ramp","mid"):
            skew=mp.mpf(0)
            odd=mp.mpf(0)
            for s in (1,-1):
                X=R(x,s)
                Z=J*X
                d,dz,_=solutions[p,s]
                skew+=readout(X.T*d)*kap/2
                odd+=s*d[1,1]*kap
                for l in (0,1):
                    vals=[v[r,l] for v in (X,Z,kap*d,kap*dz) for r in (0,1)]
                    rows.append([i,j,1,p,"0.5",s,"EB"[l]]+[fmt(v) for v in vals+[kap]])
            test(skew/k,1)
            test(odd/k,1)
        kap10=m*theta/((mp.mpf(829)/105+10*add)*mp.sqrt(a*c))
        ratio=kap10/kap
        assert 0<ratio<1
        test(ratio,(mp.mpf(829)/105+add)/(mp.mpf(829)/105+10*add))
        assert abs(ratio-mp.mpf(["0.93095708","0.93131275","0.93136321"][int(j)]))<mp.mpf("5e-9")
        print("Levels",i,j,"signed slope from both field projections",mp.nstr(kap,20),"ratio 10/1",mp.nstr(ratio,16))
    assert len(rows)==41
    with (base/"optical_endpoint_fields.csv").open("w",encoding="utf-8",newline="") as f:
        csv.writer(f,lineterminator="\n").writerows(rows)
    print("Verified 40 terminal field and excitation columns at x = pi/2.")

if __name__=="__main__":
    null_sequence()
    magnetic()
    field_table()
