"""Appendix N. Constrained compliance, embedding work and directional tests.

No polarization input. Scaled geometric checks divide out the surface tension,
radius, reference field and unloaded weight. See the table for units.
Run in Python with NumPy, SciPy and SymPy and with assertions enabled.
"""
from pathlib import Path
from itertools import product, combinations
import csv
import numpy as np
import sympy as sy
from scipy.linalg import expm
from scipy.optimize import root
from scipy.integrate import solve_bvp

HERE=Path(__file__).resolve().parent
OUT=HERE/'results'
OUT.mkdir(exist_ok=True)
def close(a,b,eps=2e-10):
    np.testing.assert_allclose(a,b,atol=eps,rtol=eps)
def write(name,rows):
    with (OUT/name).open('w',encoding='utf8',newline='') as f:
        csv.writer(f,lineterminator='\n').writerows(rows)

def constrained():
    M=sy.Matrix
    H=M([[3,-2],[-2,2]])
    C=H.inv()
    assert C==M([[1,1],[1,sy.Rational(3,2)]])
    for j in [1,2]:
        g=M([j,0])
        z=-C*g/2
        assert z==M([-sy.Rational(j,2)]*2)
        assert -2*z.dot(H*z)==-sy.Rational(j**2,2)
    # Carry a non-diagonal Hessian through a constraint and redundant probes.
    H=M([[4,-1,1,0],[-1,3,0,1],[1,0,5,-1],[0,1,-1,4]])
    L=M([[1,-1,0,-1]])
    T=M.hstack(*L.nullspace())
    C=T*(T.T*H*T).inv()*T.T
    K=H.row_join(L.T).col_join(L.row_join(sy.zeros(1,1)))
    assert K.inv()[:4,:4]==C and C*H*C==C and L*C==sy.zeros(1,4)
    a=M([1,0,0,0])
    h=M([0,-1,2,1])
    z1,z2=(-C*(a+r*h)/2 for r in [1,-1])
    assert z1+z2==-C*a
    # The common load on the equal-strength quartet is a, stress part +/-h.
    work=lambda w:w.dot(C*w)/4
    D4=(2*work(a)-work(a+h)-work(a-h))/2
    g_axis=a/2+h
    assert g_axis.dot(C*g_axis)-D4==g_axis.dot(C*g_axis)+h.dot(C*h)/4
    g=a+h
    z=z1
    for R in [sy.eye(4),M([[1,0,0,0],[2,0,0,0]]),a.T,h.T,g.T+L]:
        Q=R*C*R.T
        r=R*z
        beta=Q.pinv()*R*C*g
        residual=g-R.T*beta
        gap=g.dot(C*g)-4*r.dot(Q.pinv()*r)
        assert gap==residual.dot(C*residual) and gap>=0
        assert (gap==0)==(C*residual==sy.zeros(4,1))
    # Independent tilted constraint with pre-stress, exact first derivative.
    # F(z,y)=z_2-y(1+z_1), A_0=(z_1^2+z_2^2)/2-z_2, C=1.
    y=sy.symbols('y')
    u=y*(1-y)/(1+y*y)
    v=y*(1+u)
    assert sy.simplify(u+y*(v-1))==0
    assert M([u,v]).diff(y).subs(y,0)==M([1,1])
    print("Constrained inverse, dual separation, moving constraint and probe bounds: exact")

def slab():
    table=[['scaled_length','scaled_body','scaled_end','body_over_end']]
    for x in [.125,.5,1.,2.,4.]:
        def rhs(t,u):
            return np.vstack([u[1],u[0]-1,u[3],u[2],u[0],u[2]])
        def bc(l,r):
            return np.array([l[1],r[0],l[3]+1,r[2],l[4],l[5]])
        r=solve_bvp(rhs,bc,np.linspace(0,x,20),np.zeros((6,20)),tol=2e-10,max_nodes=5000)
        assert r.success
        body,end=r.y[-2,-1]/x,r.y[-1,-1]
        close([body,end],[1-np.tanh(x)/x,1-1/np.cosh(x)])
        assert 0<body<end
        table.append([x,*['%.10f'%t for t in [body,end,body/end]]])
    write('compliance_slab.csv',table)
    print("Five pinned slabs confirmed by direct boundary solves")

def rank_test():
    I=sy.eye(3)
    axes=[I[:,k] for k in range(3)]
    vectors=axes+[axes[i]+axes[j] for i,j in combinations(range(3),2)]
    S=[b*b.T/b.dot(b)-I/3 for b in vectors]
    M=sy.Matrix.hstack(*[s.reshape(9,1) for s in S])
    assert M.rank()==5
    B=M[:,:3]
    assert B.T*B==I-sy.ones(3)/3
    assert (B.T*B).eigenvals()=={1:2,0:1}
    print("Six directional strains span dimension five. Orthogonal triad Gram eigenvalues 1, 1, 0")

def stress(U):
    return U@U.T-np.eye(4)*np.sum(U**2)/4
def two(i,j):
    m=np.zeros((4,4))
    m[i,j]=1
    return m-m.T
# Basis for symmetric trace-free log strain, with the Frobenius metric.
I=np.eye(4)
B=np.array([np.diag([1]*k+[-k]+[0]*(3-k))/np.sqrt(k*(k+1)) for k in [1,2,3]]+
    [(I[:,i,None]*I[j]+I[:,j,None]*I[i])/np.sqrt(2) for i,j in combinations(range(4),2)])
faces=np.array(list(product([-1.,1.],repeat=4)))/2

def sphere():
    # Unit S^3. X=n_1^2+n_2^2 is uniform on [0,1].
    x=sy.symbols('x')
    harmonic=x-sy.Rational(1,2)
    average=lambda expr:sy.integrate(expr,(x,0,1))
    assert average(harmonic)==0 and average(harmonic**2)==sy.Rational(1,12)
    grad2=4*x*(1-x)
    assert average(grad2-3*harmonic**2)==sy.Rational(5,12)
    # Independent, volume-normalized radial graphs. Unit radius.
    X,w=np.polynomial.legendre.leggauss(24)
    X=(X+1)/2
    w=w/2
    def area(t):
        r=1+t*(X-.5)
        return w@(r**3*np.sqrt(1+4*t*t*X*(1-X)/r**2))/(w@(r**4))**.75
    dt=.001
    second=(-area(2*dt)+16*area(dt)-30*area(0)+16*area(-dt)-area(-2*dt))/(12*dt**2)
    close(second,5/12,2e-8)
    print("Round boundary: quadrupole variance 1/12 and constrained area curvature 5/12")

def shape():
    # Nonlinear stationarity tested using current face normals. Scaled load x=Lambda*y.
    def residual(b,x,U):
        A=expm(-np.einsum('k,kij->ij',b,B))
        normals=faces@A
        area_flux=(normals.T/np.linalg.norm(normals,axis=1))@normals/len(faces)
        F=A@U@A
        return np.einsum('kij,ij->k',B,-8*area_flux-x*stress(F))
    def exact_jac():
        # Differentiate the normalized boundary area exactly on traceless matrices.
        M=sy.Matrix
        D=[sy.diag(*([1]*k+[-k]+[0]*(3-k))) for k in [1,2,3]]
        D+=[M(two(i,j).astype(int)).applyfunc(abs) for i,j in combinations(range(4),2)]
        normals=[M(h)/2 for h in product([-1,1],repeat=4)]
        for i,T in enumerate(D):
            for W in D:
                q=sum(2*(T*n).dot(W*n)-n.dot(T*n)*n.dot(W*n) for n in normals)/16
                assert q==sy.Rational(4 if i<3 else 3,8)*(T*W).trace()
    exact_jac()
    h=1e-5
    J=np.array([(residual(e,0,two(0,1))-residual(-e,0,two(0,1)))/(2*h) for e in h*np.eye(9)])
    close(J,np.diag([4]*3+[3]*6),4e-9)
    controls={'axis':two(1,2),'dual_axis':two(0,3),
         'tilted':(two(0,1)+two(3,1))/np.sqrt(2),
         'eq121_unit':(two(0,1)+2*two(2,3))/np.sqrt(5),
         'U1':two(0,1)+two(3,1),'U2':two(0,2)+two(2,3),
         'Uplus':two(0,1)+two(2,3),'Uminus':two(0,1)-two(2,3)}
    table=[['form','norm_squared','stress_squared','round_minus_slope','mesh_minus_slope',
            'mesh_delta_11','mesh_delta_22','mesh_delta_33','mesh_delta_44','mesh_delta_14']]
    contrast=[]
    for name,U in controls.items():
        S=stress(U)
        sd=np.diag(np.diag(S))
        so=S-sd
        delta=sd/4+so/3
        a=2*np.sum(S*S)/15
        b=2*np.sum(S*delta)
        if name.startswith('U'):contrast.append([a,b])
        if name=='axis':close([a,b],[2/15,1/2])
        if name=='tilted':close([a,b],[2/15,7/12])
        if name=='eq121_unit':close([a,b],[6/125,9/50])
        # Solve all nine equilibrium equations independently of the Hessian formula.
        ts=np.arange(5)*.0005
        states=[]
        for x in ts:
            s=root(residual,np.zeros(9),args=(x,U),tol=1.e-11)
            close(residual(s.x,x,U),np.zeros(9),2e-13)
            states.append(s.x)
        derivative=np.array([-25,48,-36,16,-3])@np.array(states)/(.0005*12)
        close(np.einsum('k,kij->ij',derivative,B),delta,1.e-9)
        table.append([name,*['%.10f'%(t if abs(t)>1.e-12 else 0.)
                          for t in [np.sum(U*U)/2,np.sum(S*S),a,b,*np.diag(delta),delta[0,3]]]])
    d4=np.array([-1,-1,1,1])@np.array(contrast)/4
    close(d4,[-4/15,-7/6])
    close(d4/np.array([4/15,1]),[-1,-7/6])
    write('embedding_response.csv',table)
    print("16 faces, 9 independent strain directions, 40 nonlinear stationary solves")
    print("Scaled work contrasts: round -4/15, regular affine shape -7/6")
    print("Constant weight and fixed geometry give zero. No physical active coefficient is fitted.")

if __name__=='__main__':
    if not __debug__: raise RuntimeError("Run without -O")
    constrained()
    slab()
    rank_test()
    sphere()
    shape()

