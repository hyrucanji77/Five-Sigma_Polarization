"""Appendix L. Recovery of a reciprocal weight from static source data.

Run with Python 3, SymPy, SciPy and NumPy, without -O.
No network, experimental polarization angle or inferred ECL coefficient.
"""
import csv
from itertools import combinations, product
from pathlib import Path
import sympy as s
import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq

OUT = Path(__file__).resolve().parent / 'results'
OUT.mkdir(exist_ok=True)


def zero(value):
    for x in value if isinstance(value, s.MatrixBase) else [value]:
        assert s.simplify(x) == 0, x


def save(name, rows):
    with (OUT / name).open('w', newline='', encoding='utf-8') as f:
        csv.writer(f, lineterminator='\n').writerows(rows)


def patch():
    # Cartesian components. Test the contraction norm and the phase residual.
    F = s.Matrix([[0,1,0,0],[-1,0,0,0],[0,0,0,2],[0,0,-2,0]])
    z = s.Matrix(s.symbols("z:4"))
    zero((F*z).dot(F*z)-z[0]**2-z[1]**2-4*z[2]**2-4*z[3]**2)
    assert F.det()==4 and (F.T*F).trace()/2==5
    c,B,D = s.symbols("c B D",positive=True)
    R = B**2*c-D**2/c
    zero(R.diff(c)-B**2-D**2/c**2)
    zero((2*B**2*c-R)**2-R**2-4*B**2*D**2)
    print("Full-rank field and positive planar inversion: exact")


def walls():
    # Normalized d=Lambda=chi0=1, p=tanh(r/sqrt(2)).
    p = s.symbols('p',real=True)
    f = (1+p**2)/2
    b = (1-p*p)/s.sqrt(2)
    def dr(x):
        return s.factor(b*x.diff(p))
    def J(u):
        return -dr(dr(u))+(3*p*p-1)*u
    def work(u):
        return s.factor(2*(b*dr(u)-dr(b)*u))
    zero(J(b))
    u = -(p+(1-p*p)*s.atanh(p))/4
    v = -(p+(1-p*p)*(s.atan(p)+2*s.atanh(p)))/4
    zero(J(u)+f.diff(p)/2)
    zero(J(v)+f.diff(p)/(2*f**2))
    zero(work(u+s.Symbol("a")*b)-work(u))
    T,N=work(u),work(v)
    zero(T-f+1)
    zero(N-1+1/f)
    zero(T*N/(T-N)-1)
    zero(T*T/(T-N)-f)
    zero(s.diff(s.cancel(T*T/(T-N)),p).subs(p,1)-1)
    G=dr((v-u)/b)
    zero(G+1/(2*(1+p*p)))
    zero(s.limit(G,p,1)+s.Rational(1,4))
    zero(s.limit(u,p,1,dir='-')+s.Rational(1,4))
    zero(s.limit(v,p,1,dir='-')+s.Rational(1,4))
    # The exact loaded tangential trajectory differentiates to u.
    r,y=s.symbols("r y",real=True)
    a=s.sqrt(1-y/2)
    w=a*s.tanh(a*r/s.sqrt(2))
    zero(s.trigsimp(-w.diff(r,2)+w*(w*w-1)+y*w/2))
    zero(w.diff(y).subs(y,0)-u.subs(s.atanh(p),r/s.sqrt(2)).subs(p,s.tanh(r/s.sqrt(2))))
    # Compare identical slopes, one with constant displacement gradient.
    z = (p*p-1)/4
    root=s.sqrt(1+z*z)+z
    zero(root*(root-2*z)-1)
    zero((root**2).diff(p).subs(p,1)-1)
    zero((2*z)**2-(p*p-1)**2/4)
    rows=[['phase','quadratic_weight','matched_weight','T','N','recovered_chi',
           'relative_displacement_gradient','matched_gradient']]
    for i in range(21):
        phase=s.Rational(i,20)
        row=[phase, f, root**2, T, N, s.cancel(T*T/(T-N)), G, -s.Rational(1,4)]
        rows.append([format(float(t.subs(p,phase)),'.12g') for t in row])
    save("wall_response.csv",rows)
    print("Both wall equations, translation invariance, and weight reconstruction: exact")
    print("Quadratic control: T(0)=-1/2, N(0)=-1, chi(0)=1/2, chi'(1)=1")
    print("Relative gradient at centre -1/2, plateau limit -1/4. Matched control -1/4 throughout.")



def rates():
    # Linearization at the same physical plateau and the same intensity y.
    # Compare stiffness determinants and products of generalized eigenvalues.
    y,c,g,h,a=s.symbols('y c g h a',positive=True)
    H=s.Matrix([[3+y,1],[1,2]])
    A=s.Matrix([[2,1],[1,3]])
    q=s.Matrix([g,0])
    J=H-y*q*q.T/c
    ratio=(A.inv()*J).det()/(A.inv()*H).det()
    zero(ratio-(1-y*q.dot(H.inv()*q)/c))
    zero(ratio.diff(y).subs(y,0)/2+q.dot(H.subs(y,0).inv()*q)/(2*c))
    Y=s.Matrix([[1,0],[0,0]])
    # If the second coordinate is algebraic and the load has no such component,
    # the same determinant quotient is the ratio of the finite squared rates.
    z=s.symbols('z')
    def rate(H):
        P=(H-z*Y).det()
        return -P.subs(z,0)/P.diff(z)
    zero(rate(J)/rate(H)-ratio)
    kt=h/a
    kn=kt-y*g*g/(a*c)
    py=-g/(2*h)
    zero(4*a*y*kt**2*py**2/(kt-kn)-c)
    # Matched branch and polynomial control.
    k=s.symbols('k',positive=True)
    f=(1+k*y)**(-s.Rational(1,2))
    zero(1+2*y*f.diff(y)/f-1/(1+k*y))
    p2=1-y/2
    Q=1-y/4
    kt=2*p2
    kn=kt-y*p2/Q
    zero(kn/kt-(1+2*y*Q.diff(y)/Q))
    zero((s.log(kn/kt)/2).diff(y).subs(y,0)+s.Rational(1,4))
    # Active mixed case c=1+phi with cost phi^2/(2c)+(U-phi)^2 at y=3.
    HT=s.Matrix([[10,-2],[-2,2]])
    HN=s.Matrix([[4,-2],[-2,2]])
    invA=s.diag(s.Rational(1,2),1)
    S=s.trace(invA*(HT-HN))
    R=HN.det()/HT.det()
    pprime=-(HT.inv())[0,0]/2
    zero(R-s.Rational(1,4))
    zero(S-3)
    zero(2*2*S*pprime/(R-1)-1)
    zero(4*2*3*S*pprime**2/(R-1)**2-s.Rational(1,2))
    # Signed slope from the load-dependence of the active plateaux in K.13.
    for j in (1,2):
        t=(1+8*j*j*y)**s.Rational(1,4)
        p=s.sqrt(1+(1/t-t)/(2*j))
        zero(p.diff(y).subs(y,0)+j)
        R=1+2*y*(t**-2).diff(y)/(t**-2)
        zero(R.diff(y).subs(y,0)/2+4*j*j)
        zero((1/R-1)/(2*y)-4*j*j)
    print("Rate ratio, coupled scalar determinant, algebraic elimination and slope recovery: exact")



def slab():
    # x=r/(sqrt(2)*epsilon) in [-2,2], scaled intensity eta=1/100.
    rows=[['law_j','eta','half_width','minimizer_phase','pressure_gap',
           'centre_slope','end_slope','mean_chi_over_chi0','plateau_shift_scaled',
           'conditional_xi2_scaled']]
    eta=0.01
    for j in [1,2]:
        def q(p):
            a=j*(p*p-1)
            return (np.sqrt(1+a*a)+a)**2
        def dq(p):
            return 4*j*p*q(p)/np.sqrt(1+j*j*(p*p-1)**2)
        def potential(p):
            return (p*p-1)**2/4+eta*q(p)/2
        F=1+8*j*j*eta
        pm=np.sqrt(1+(F**(-0.25)-F**0.25)/(2*j))
        m=potential(pm)
        assert abs(m-(np.sqrt(F)-1)/(8*j*j))<1e-14
        assert abs(q(pm)-1/np.sqrt(F))<1e-14
        def speed(p,delta):
            return 2*np.sqrt(potential(p)-m+delta)
        def integ(fn):
            return quad(fn,0,1,points=[pm],epsabs=2e-13,epsrel=2e-13)[0]
        gap=brentq(lambda d:integ(lambda p:1/speed(p,d))-2,1e-6,1,xtol=1e-15)
        avg=integ(lambda p:q(p)/speed(p,gap))/2
        # Independent initial-value integration of the second-order equation.
        def rhs(x,z):
            p,v,w=z
            return [v,2*p*(p*p-1)+eta*dq(p),q(p)]
        start=speed(0,gap)
        result=solve_ivp(rhs,(0,2),[0,start,0],method='DOP853',
                         rtol=1e-12,atol=1e-14,max_step=0.04)
        assert result.success
        end=speed(1,gap)
        assert np.max(np.abs(result.y[:,-1]-[1,end,2*avg]))<2e-10
        # Same zero-load wall and boundary values, distinct measured responses.
        rows.append([j,eta,2]+[f'{t:.10f}' for t in (pm,gap,start,end,avg)]+[-j,-4*j*j])
        print(f"Slab j={j}: gap {gap:.9f}, centre slope {start:.9f}, mean weight {avg:.9f}")
    save("wall_slabs.csv",rows)


def mesh():
    # Map a vector of 16 cell means to the 8 free radial and 24 prescribed
    # boundary edge work entries. Uniform affine volume is divided out.
    unit=s.eye(4)
    skew=s.Matrix([[100,15,-8,5],[0,92,12,-7],[0,0,108,11],[0,0,0,95]])/100
    signs=list(product([-1,1],repeat=4))
    edges=[(i,j) for i,j in combinations(range(8),2) if i//2!=j//2]
    pairs=list(combinations(range(4),2))
    def wedge(u,v):
        return s.Matrix([u[i]*v[j]-u[j]*v[i] for i,j in pairs])
    rows=[['geometry','probes','interior_rank','all_work_rank','dimension','unseen']]
    for name,M in [('regular',unit),('affine',skew)]:
        G=M.inv().T
        cells=[]
        for S in signs:
            ids=[2*i+int(S[i]>0) for i in range(4)]
            g=[S[i]*G[:,i] for i in range(4)]
            g0=-sum(g,s.zeros(4,1))
            b=s.zeros(6,32)
            for i in range(4):
                b[:,ids[i]]=2*wedge(g0,g[i])
                for j in range(i+1,4):
                    b[:,8+edges.index((ids[i],ids[j]))]=2*wedge(g[i],g[j])
            cells.append(b)
        modes=s.Matrix([[s.prod(z[i] for i in indices) for z in signs]
                        for order in range(3,5) for indices in combinations(range(4),order)]).T
        assert modes.rank()==5
        F=s.Matrix([1,0,0,0,0,2])
        for label,probes in [('fixture',[F]),('six',list(s.eye(6).columnspace()))]:
            A=s.Matrix.vstack(*[s.Matrix.hstack(*[b.T*f for b in cells]) for f in probes])
            J=s.Matrix.vstack(*(A[i*32:i*32+8,:] for i in range(len(probes))))
            zero(J*s.ones(16,1))
            zero(A*modes)
            ranks=(J.rank(),A.rank())
            expected = (10,11) if label=='six' else ((6,7) if name=='regular' else (7,11))
            assert ranks==expected
            rows.append([name,label,*ranks,16,16-ranks[1]])
            print(name,label,"interior and complete work ranks",*ranks)
    save("weight_mesh.csv",rows)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError("Run without -O")
    patch()
    walls()
    rates()
    slab()
    mesh()
    print("All tests passed. No physical phase-response data or fitted coupling used.")

