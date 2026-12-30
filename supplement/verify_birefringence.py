"""Numerical supplement to What Does a Five-Sigma Polarization Rotation Identify?
Run with Python 3, NumPy and SciPy. All angles are degrees unless marked otherwise.
No external files or survey observations are accessed. Rewrites outputs in ./results.
"""
from pathlib import Path
from math import sqrt, hypot, exp, pi, degrees, radians
from itertools import combinations
import csv
import numpy as np
from scipy.special import iv
from scipy.optimize import brentq
from scipy.stats import norm

OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(exist_ok=True)

def output(name, columns, rows):
    with (OUT / (name + ".csv")).open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(columns.split())
        for row in rows:
            writer.writerow([f"{v:.12g}" if isinstance(v, (float, np.floating)) else v for v in row])

# Gaussian summaries from Brueggen et al. v1 Tables 1-3, Eskilt Sec. III,
# and Lonappan et al. 2612.13768 p. 3, Joint estimate.
r, sr = 0.480, 0.350
cases = [
    ("ACT_DR6", .215, .074),
    ("ACT_WMAP_Planck", .264, .058),
    ("ACT_Cosmoglobe", .231, .059),
    ("joint", .277, .057),
    ("dust_cut", .236, .067),
    ("transfer", .200, hypot(.036, .064)),
]
def combine(c, sc, cal=0., radio=r, sig=sr):
    u = hypot(sig, cal)
    v = sc**2 + u**2
    weight = sc**2 / v
    mu = c + weight*(radio-c)
    sd = sc*u/sqrt(v)
    z = mu/sd
    contrast = (radio-c)/sqrt(v)
    twice = (radio/u)**2 - contrast**2
    assert abs(z*z + contrast**2 - (c/sc)**2 - (radio/u)**2) < 1e-12
    return [u, weight, mu, sd, z, contrast, twice, exp(twice/2)]

def fieller(c, sc, u, radio=r):
    q = norm.ppf(.975)**2
    a, b, d = c*c-q*sc**2, -2*radio*c, radio**2-q*u*u
    if a <= 0:
        raise ValueError("This routine only reports bounded intervals for these inputs.")
    h = sqrt(b*b-4*a*d)
    return ((-b-h)/(2*a), (-b+h)/(2*a))

rows = []
for label, c, sc in cases:
    for cal in [0., .30]:
        vals = combine(c, sc, cal)
        rows.append([label, c, sc, cal, *vals, *fieller(c, sc, vals[0])])
        print(label, cal, " ".join(f"{v:.7f}" for v in rows[-1][4:]))
output("summary","cmb_case c sc radio_cal radio_sd radio_weight mean sd Z contrast two_log_ratio ratio f_low f_high",rows)
c, sc = .277, .057
cross = brentq(lambda cal: combine(c,sc,cal)[4]-5., 0., 1.)
print("radio calibration width at crossing",cross)
assert abs(cross-.1220873)<1e-6
output("calibration","cal radio_sd weight mean sd Z contrast two_log_ratio ratio",
       [[s,*combine(c,sc,s)] for s in np.linspace(0,1,101)])
def qf(x,u):
    return (r-c*x)**2 / (u*u+sc*sc*x*x)
output("response","f Q_stat Q_cal",[[x,qf(x,sr),qf(x,hypot(sr,.3))] for x in np.linspace(-3,7,401)])
print("SPICE-RACS conditional comparison",combine(c,sc,0.,-.15,.20))
print("independent-radio difference scale",(.48+.15)/hypot(.35,.20))
print("conditional gaussian design 3,5", [c/x for x in (3,5)])
print("equal-bin SD for difference 0.1 at 3sigma",.1/(sqrt(2)*3))
print("naive exposure multipliers",[(sr*k/c)**2 for k in (3,5)])

def A(n,k):
    return iv(n,k)/iv(0,k)
s = radians(7.)
ke = brentq(lambda k:A(1,k)-A(1,3.91)*exp(-2*s*s), .001, 20)
exact = A(2,3.91)*exp(-8*s*s)
approx = A(2,ke)
print("k_eff, exact, approx, relative",ke,exact,approx,approx/exact-1)
N = 33298
def m(j):
    return (5600*A(j//2,3.91)+5000*A(j//2,3.92))/N*exp(-j*j*s*s/2)
print("m4, m8, sd in degrees",m(4),m(8),degrees(sqrt((1-m(8))/(32*N*m(4)**2))))
assert abs(m(4)-.158359)<1e-6
output("harmonics","n exact matched",[[n,A(n,3.91)*exp(-2*n*n*s*s),A(n,ke)] for n in range(1,9)])

# Idealized cell means. Phases are already in the CMB sign convention.
def ph(x):
    return np.exp(4j*np.deg2rad(x))
def phase(z):
    return np.rad2deg(np.angle(z))/4
def estimates(cells):
    h,l = cells[...,1],cells[...,0]
    return phase(h.sum(axis=-1)*l.sum(axis=-1).conj()),phase((h*l.conj()).sum(axis=-1))
amps = np.array([[.24,.08],[.08,.24]])
offsets = np.array([-.6,.6])
signal = np.array([.05,.25])
means = amps*ph(offsets[:,None]+signal)
print("two field ideal naive and paired",estimates(means))
assert abs(estimates(means)[1]-.2)<1e-12
assert abs(estimates(means*ph(np.array([10.,-7.])[:,None]))[1]-.2)<1e-12

# Synthetic axial mixtures. Generate each observation at most once per replicate.
# Orthogonal orientations have identical fourth harmonic. Error width 7 degrees.
# Each entry of f describes the TOTAL aligned fraction. The rest is uniform.
def monte_carlo():
    rng = np.random.default_rng(20261229)
    f = np.array([[.48,.16],[.16,.48]])
    nr, nc = 2000, 4000
    out = []
    for start in range(0,nr,20):
        shape = (20,2,2,nc)
        aligned = rng.random(shape)<f[None,:,:,None]
        delta = np.where(aligned,rng.vonmises(0.,3.91,shape)/2.,rng.uniform(-pi/2,pi/2,shape))
        delta += rng.normal(0,s,shape)
        z = np.exp(-4j*delta).mean(axis=-1)*ph(signal)
        u = z*ph(offsets[:,None])
        naive, paired = estimates(u)
        base = estimates(z)[1]
        assert np.max(np.abs(paired-base))<1e-10
        drift = u.copy()
        drift[:,:,1] *= ph(.10)
        contaminated = estimates(drift)[1]
        assert np.max(np.abs(contaminated-paired-.10))<1e-10
        out.extend(zip(range(start+1,start+21),naive,paired,base,contaminated))
    output("simulation","replicate pooled paired paired_without_offset paired_with_drift",out)
    summary=[]
    for i,k in enumerate(["pooled","paired","no_offset","drift"],1):
        x = np.asarray(out)[:,i]
        summary.append([k,x.mean(),x.mean()-.2,x.std(ddof=1),x.std(ddof=1)/sqrt(nr),
                        np.sqrt(np.mean((x-.2)**2))])
        print(*summary[-1])
    output("simulation_summary","method mean bias SD MCSE RMSE",summary)
monte_carlo()

# Exact local restriction ranks on coordinate hyperplanes, simple closed form.
pairs = list(combinations(range(4),2))
def restriction(axis):
    return np.eye(6)[[i for i,pair in enumerate(pairs) if axis not in pair]]
ranks = [np.linalg.matrix_rank(np.vstack([restriction(i) for i in range(k)])) for k in range(1,5)]
assert ranks == [3,5,6,6]
print("restriction ranks",ranks)
def P(v):
    a,b,c,d,e,f = v
    return 2*(a*f-b*e+c*d)
def form(x,w,a=2.,k=3.):
    return np.array([a,k*x,0.,0.,0.,k*w])
u, v = form(.2,0),form(.2,1)
assert np.allclose(restriction(3)@(v-u),0)
assert (P(u),P(v)) == (0,12)
assert P([1,0,0,0,0,1])==2 and P([1,0,0,0,0,-1])==-2
def edge_matrix(edges, nf, nb):
    return np.array([np.r_[np.eye(nf)[j],np.eye(nb)[k]] for j,k in edges])
for edges, rank in [([(0,0),(0,1),(1,0),(1,1)],3), ([(0,0),(1,1)],2)]:
    assert np.linalg.matrix_rank(edge_matrix(edges,2,2))==rank
print("All consistency checks passed.")


# Stress and orientation. Positive Euclidean source metric, F_star=chi=1.
# Components are in (12,13,14,23,24,34) order.
def to_matrix(z):
    Q = np.zeros((4,4))
    for (i,j), value in zip(pairs,z):
        Q[i,j],Q[j,i]=value,-value
    return Q
def vec(Q):
    return np.array([Q[i,j] for i,j in pairs])
def stress(Q):
    I = float((Q*Q).sum()/2)
    return I,Q@Q.T-I*np.eye(4)/2
def check_stress(z):
    Q = to_matrix(z)
    I,T = stress(Q)
    assert np.isclose(P(z)**2,I*I-(T*T).sum(),atol=1.e-10)
    B,e = Q[:3,:3],Q[3,:3]
    assert np.allclose(B@e,T[:3,3])
    assert np.allclose(T[:3,:3]+I*np.eye(3)/2-B@B.T,np.outer(e,e))
    return I,T
rng = np.random.default_rng(12345)
for j in range(1000):
    z = rng.standard_normal(6)
    Q = to_matrix(z)
    I,T = check_stress(z)
    O,_ = np.linalg.qr(rng.standard_normal((4,4)))
    if j % 2:
        O[:,0] *= -1
    rotated = vec(O@Q@O.T)
    assert np.isclose(P(rotated),np.linalg.det(O)*P(z))
    I2,T2 = check_stress(rotated)
    assert np.isclose(I,I2) and np.allclose(O@T@O.T,T2)
z1 = np.array([2.,0,0,0,0,3.])
z2 = np.array([2.,0,0,0,0,-3.])
assert P(z1)==-P(z2) and np.array_equal(check_stress(z1)[1],check_stress(z2)[1])
assert np.array_equal(restriction(3)@z1,restriction(3)@z2)
# Common tangent plane for restrictions normal to 1 and 2 is span(3,4).
# A free component 12 changes the signed invariant by 2*t*F34.
for z in (z1, z2, np.array([0.,2.,1.,3.,4.,0.])):
    shifted=z.copy()
    shifted[0]+=1.25
    assert np.isclose(P(shifted)-P(z),2*1.25*z[5])
    assert np.allclose(np.vstack([restriction(0),restriction(1)])@(shifted-z),0.)
print("Stress, orientation, signs and two-plane ambiguity verified.")
