"""Spatial stationarity and matched field tests in Sections 9.7, 12.3, L.4.
All checks are symbolic. No sky angle, fitted constants, or external inputs.
Run under Python 3 with SymPy. The output CSV uses the two Appendix M controls.
"""
from pathlib import Path
import csv
import sympy as sp

if not __debug__:
    raise RuntimeError("Run without -O to enable the verification assertions.")

def zero(expr):
    if isinstance(expr, sp.MatrixBase):
        for v in expr:
            zero(v)
    else:
        assert sp.simplify(expr) == 0, expr

def cross_matrix(v):
    u, w, r = v
    return sp.Matrix([[0, r, -w], [-r, 0, u], [w, -u, 0]])

def source():
    e = sp.Matrix(sp.symbols("e1:4", real=True))
    b = sp.Matrix(sp.symbols("b1:4", real=True))
    chi, scale, Fstar = sp.symbols("chi a Fstar", positive=True)
    x, y, z = e.dot(e), b.dot(b), e.dot(b)
    B = cross_matrix(b)
    F = sp.zeros(4)
    F[0,1:] = e.T
    F[1:,0] = -e
    F[1:,1:] = B
    T = chi*(F*F.T-(x+y)*sp.eye(4)/2)
    zero(T.trace())
    zero(T*T-chi**2*((x+y)**2/4-z**2)*sp.eye(4))
    sp_block = T[1:,1:]
    Pi = sp_block-sp.eye(3)*sp_block.trace()/3
    A = e*e.T-b*b.T
    zero(Pi-chi*(A-sp.eye(3)*A.trace()/3))
    zero(A.det())
    zero((Pi.T*Pi).trace()/chi**2-sp.Rational(2,3)*(x-y)**2-2*e.cross(b).dot(e.cross(b)))
    for sign in (1,-1):
        pair = dict(zip(e, sign*b))
        zero(T.subs(pair))
        zero((2*z-sign*(x+y)).subs(pair))
        Bc = scale**2*b
        C = chi*scale**2*e
        zero((C-sign*chi*Bc).subs(pair))
        zero((2*C.dot(Bc)/(chi*Fstar**2*scale**4)-2*sign*Bc.dot(Bc)/(Fstar**2*scale**4)).subs(pair))
    # A constant, parallel, unequal pair has vanishing divergence and nonzero shear.
    zero(Pi.subs(dict(zip([*e,*b],[2,0,0,1,0,0])))-chi*sp.diag(2,-1,-1))
    r = sp.symbols("r", positive=True)
    zero(sp.tanh(sp.log(r)).rewrite(sp.exp)-(r**2-1)/(r**2+1))
    zero(sp.sqrt(sp.Rational(2,3))*((2-1)/(sp.Integer(2)+1))-sp.sqrt(sp.Rational(2,27)))
    # Coercive two-coordinate check of the cell susceptibility by equilibrium elimination.
    d1,d2,g1,g2,s = sp.symbols("d1 d2 g1 g2 s",positive=True)
    g=sp.Matrix([g1,g2])
    D=sp.diag(d1,d2)
    Z=-s*D.inv()*g/2
    zero(-2*sp.diff(chi+g.dot(Z),s)-g.dot(D.inv()*g))
    zero((g.dot(D.inv()*g)).subs({g1:0,g2:0}))
    print("Stress trace, square, shear, duality signs, flux pairing and divergence control passed.")
    print("A twofold weight variation needs normalized shear at least sqrt(2/27).")
    print("Stable local cell check passed. The constant-weight interval has zero susceptibility.")

def plateau():
    x,y,z,t = sp.symbols("x y z t",real=True)
    chi,k = sp.symbols("chi k",positive=True)
    rho=k*chi
    q,w=sp.symbols("q w",real=True)
    h=lambda u: chi*(sp.sqrt(1+k*u)-1)/k
    Q=x*y-z**2
    basic=h(x+y)
    full=h(x+y+k*Q)
    quartic=basic+rho*Q/2
    def stiffness(U):
        def d2(c):
            return sp.diff(U.subs({x:t**2,z:c*t}),t,2).subs(t,0)
        return [d2(sp.sqrt(y)),d2(0)]
    a=2*sp.diff(h(y),y)
    R=sp.factor(1+2*y*sp.diff(a,y)/a)
    zero(-sp.diff(R,y).subs(y,0)-k)
    zero(-2*sp.diff(a,y).subs(y,0)/chi-k)
    zero(R-1/(1+k*y))
    for U,ratio in [(basic,1),(full,1+k*y),(quartic,1+rho*y/a)]:
        for axis in [{x:0,z:0},{y:0,z:0}]:
            zero((U-basic).subs(axis))
        para,perp=stiffness(U)
        zero(para-a)
        zero(perp/para-ratio)
        zero(sp.diff(perp/para,y).subs(y,0)-(0 if U==basic else k))
    para,perp=stiffness(full)
    zero(para*perp-chi**2)
    zero(R*perp/para-1)
    # Check the entire isotropic quartic and recover the work contrast independently.
    H=chi*(x+y)/2-rho*(x*x+y*y)/8+w*x*y+q*z*z
    para,perp=stiffness(H)
    ax=2*sp.diff(H,y).subs({x:0,z:0})
    slope=lambda f: sp.diff(f,y).subs(y,0)
    def work(angle):
        return sp.diff(H.subs({x:t*t,y:t*t,z:angle*t*t}),t)
    D4=sp.cancel((2*work(0)-work(1)-work(-1))/(4*t**3))
    zero(D4+2*q)
    zero(slope(perp/para)-D4/chi)
    ans=sp.solve([slope(para/ax),slope(perp/ax)-k],[w,q],dict=True)
    assert len(ans)==1
    zero(H.subs(ans[0])-chi*(x+y)/2+rho*(x+y)**2/8-rho*Q/2)
    wrong={w:-rho/4,q:-rho/2}
    zero(slope(perp/para).subs(wrong)-k)
    zero(slope(para/ax).subs(wrong)+k)
    # Re-vary the angular law rather than borrowing the quadratic stress.
    zero((1+k*y)*x-(1+k*x)*y-(x-y))
    for eps in (1,-1):
        ray={x:y,z:eps*y}
        def flux(H):
            return sp.simplify((2*eps*sp.diff(H,x)+sp.diff(H,z)).subs(ray))
        zero(flux(full)-eps*chi/sp.sqrt(1+2*k*y))
        zero(sp.diff(flux(full),y)+eps*chi*k/(1+2*k*y)**sp.Rational(3,2))
        a0,n0 = sp.symbols("a0 n0",real=True)
        zero(flux((a0*(x+y)+2*n0*z)/2)-eps*(a0+eps*n0))
        # Orthogonal reflection blocks at an unloaded state.
        ga,gn,ca,cn=sp.symbols("ga gn ca cn",real=True)
        d=sp.Matrix([ga,eps*gn])
        zero(d.dot(sp.diag(ca,cn)*d)-ca*ga**2-cn*gn**2)
    print("Angular and paired normal flux identities verified for both signs.")
    print("Matched scalar, full angular and quartic-only stiffness tests passed.")
    print("The ratio checks q. Both stiffnesses give w=rho0/4, q=-rho0/2.")
    out=Path(__file__).resolve().parent/'results'
    out.mkdir(exist_ok=True)
    with (out/'plateau_stiffness.csv').open('w',encoding='utf-8',newline='') as fp:
        wr=csv.writer(fp,lineterminator='\n')
        wr.writerow(['j','y','rho0_over_chi0','R','scalar_ratio','angular_ratio',
                     'quartic_only_ratio','R_times_scalar_ratio','R_times_angular_ratio'])
        for j in (1,2):
            # Recover k from M.5's paired Hessians at zero via the slow and fast derivatives.
            logder=[-sp.Rational(j**2,4)*(1+sgn*5/sp.sqrt(33)) for sgn in (1,-1)]
            kj=sp.simplify(-2*sum(logder))
            zero(kj-j*j)
            for yi in (0,sp.Rational(1,4),1,3):
                at={k:kj,y:yi}
                Rj=R.subs(at)
                ratios=[sp.simplify((v/u).subs(at)) for u,v in map(stiffness,(basic,full,quartic))]
                zero(Rj*ratios[1]-1)
                wr.writerow([j,yi,kj,Rj,*ratios,Rj*ratios[0],Rj*ratios[1]])
                if yi==1:
                    print(f"j={j}, y=1, k={kj}, R={Rj}, scalar ratio={ratios[0]}, full angular ratio={ratios[1]}")
    print("Checked 8 exact control rows. The source tests do not measure xi.")

if __name__=="__main__":
    source()
    plateau()

