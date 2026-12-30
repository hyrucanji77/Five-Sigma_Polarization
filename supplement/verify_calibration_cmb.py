"""Radio sensitivity, calibration, source stress and two-epoch CMB checks.

Reproduces calculations from rounded literature summaries, not a fit to maps.
Uses Python 3 and NumPy. The output CSV is written under results/.
"""
from pathlib import Path
import math as m
import csv
from statistics import NormalDist
import numpy as np

def near(x, y, tolerance=2.e-12):
    np.testing.assert_allclose(x, y, atol=tolerance, rtol=tolerance)

def compare(r, sr, tau):
    c, sc = .277, .057  # Eskilt, joint baseline. Inputs in degrees.
    u = m.hypot(sr, tau)
    d = (r-c)/m.hypot(sc, u)
    wr = sc**2/(sc**2+u**2)
    mu = (1-wr)*c+wr*r
    z = mu*m.hypot(sc,u)/(sc*u)
    # Independent check from two minimized residual sums of squares.
    loss0 = (r/u)**2
    loss1 = ((mu-c)/sc)**2+((mu-r)/u)**2
    near(loss1, d*d)
    near(loss0-loss1, z**2-(c/sc)**2)
    return u, wr, z, d, m.exp((loss0-loss1)/2)

def observations():
    cases = [
        ("POSSUM",.480,.350,0.,2.1740),
        ("POSSUM",.480,.350,.30,1.5630),
        ("POSSUM",.480,.350,1.,1.0880),
        ("SPICE_RACS_equal",-.15,.20,0.,.1610),
        ("SPICE_RACS_weighted",.09,.16,0.,.6390)]
    dest=Path(__file__).resolve().parent/"results"
    dest.mkdir(exist_ok=True)
    with (dest/"radio_sensitivity.csv").open("w",newline="") as file:
        w=csv.writer(file)
        w.writerow("source r s_R tau u radio_weight Z D LR".split())
        for name,r,s,t,expected in cases:
            vals=compare(r,s,t)
            near(vals[-1],expected,5.e-5)
            print(f"{name} tau={t:.2f}  Z={vals[2]:.6f}  D={vals[3]:.6f}  LR={vals[4]:.6f}")
            w.writerow([name]+[f"{x:.12g}" for x in (r,s,t,*vals)])
    # Invert the contrast test independently for the added column of Table 4.
    c,sc,r,u2=.277,.057,.48,.35**2+1.
    q=NormalDist().inv_cdf(.975)**2
    a,b,d=c*c-q*sc*sc,-2*r*c,r*r-q*u2
    interval=[(-b+k*m.sqrt(b*b-4*a*d))/(2*a) for k in [-1,1]]
    for f,reference in zip(interval,[-6.165,10.304]):
        near((r-f*c)**2/(u2+f*f*sc**2),q)
        if abs(f-reference)>.0005: raise ArithmeticError("Fieller endpoint")
    print(f"POSSUM tau=1.00  95% Fieller set [{interval[0]:.6f}, {interval[1]:.6f}]")
    # The error on the ACT transfer contrast is supplied by [1], Eq. (11).
    # We do not infer it from two correlated marginals.
    delta=-.328-.130
    near(delta,-.458)
    print(f"Planck 90+220 minus 150+220 = {delta:.3f} deg, local |Z| = {abs(delta)/.176:.6f}")
    print(f"Without 220 GHz, central difference = {-.325-.137:.3f} deg")

def screens():
    q=lambda z: (1+z)**4-1
    ratio=q(7.7)/q(1100)
    near(ratio*1e9,3.89809053,2.e-9)
    print(f"Illustrative two-plane reionization/recombination angle ratio {ratio:.12g}")
    print(f"Unwrapped contrast divided by true recombination angle {1-ratio:.12g}")
    # Summary forecast [45]. S/N uses a true illustrative angle, not a measured difference.
    delta=.28*(1-ratio)
    forecasts=[delta/sd for sd in [.05,.06,.03,.02]]
    near(forecasts[0],5.60,1.e-8)
    print("Signal and instrumental noise only [45, Sec. 3]:")
    print("Forecast S/N for errors 0.05, 0.06, 0.03, 0.02 deg:",
          ", ".join(f"{x:.5f}" for x in forecasts))
    # These are separate total uncertainties, never additive noise components.
    # The low-multipole estimate is representative and depends on delensing.
    for scenario,sd,expected in [
        ("Foreground residuals [45, Sec. 4]", .09, 28/9),
        ("ell_min=6, no foreground residuals [45, Fig. 2]", .10, 2.8)]:
        sn=delta/sd
        near(sn,expected*(1-ratio))
        print(f"{scenario}: error {sd:.2f} deg, expected S/N {sn:.5f}")
    near(np.round([delta/.05,delta/.09,delta/.10],1),[5.6,3.1,2.8])
    # A global periodic potential implies zero total flux through each 2-torus.
    # Verify cancellation in three discrete planes and invert the homogeneous
    # flux map to show that the three zero periods force all components to zero.
    rng=np.random.default_rng(1203)
    A=rng.normal(size=(3,7,8,9))
    areas=[]
    periods=[]
    for i,j,k in [(0,1,2),(1,2,0),(2,0,1)]:
        Fjk=np.roll(A[k],-1,axis=j)-A[k]-np.roll(A[j],-1,axis=k)+A[j]
        periods.append(Fjk.sum(axis=(j,k))[0])
        near(Fjk.sum(axis=(j,k)),0.)
        areas.append(Fjk.shape[j]*Fjk.shape[k])
    near(np.linalg.solve(np.diag(areas),periods),0.)
    print("Periodic exact potentials: zero face periods, homogeneous magnetic part vanishes")
    # Independent matrix rotation of correlated input E modes against the
    # analytic two-screen EB formula. Include a common calibration angle.
    cov=np.array([[2.0,.28],[.28,.4]])
    for beta in ([.004,0.],[.004,.004],[.004,.004*ratio],[.002,-.008]):
        for offset in [0.,.003,-.01]:
            b=np.array(beta)+offset
            j=np.vstack((np.cos(2*b),np.sin(2*b)))
            eb=(j@cov@j.T)[0,1]
            pred=.5*np.diag(cov)@np.sin(4*b)+cov[0,1]*np.sin(2*sum(b))
            near(eb,pred)
            near(b[0]-b[1], beta[0]-beta[1])
    print("Two-screen EB covariance and common offset cancellation passed")

def stress():
    rng=np.random.default_rng(12345)
    for _ in range(96):
        chi,a=rng.uniform(.5,2,size=2)
        C,B=rng.normal(size=(2,3))
        for v in (C,chi*B,-chi*B):
            e=v/chi
            F=np.array([[0,e[0],e[1],e[2]],[-e[0],0,B[2],-B[1]],
                        [-e[1],-B[2],0,B[0]],[-e[2],B[1],-B[0],0]])/a**2
            I=.5*(F**2).sum()
            P=2*(e@B)/a**4  # F_star=1
            T=chi*(F@F.T-.5*I*np.eye(4))
            u=.5*chi*I
            near(np.trace(T),0.)
            near(u,(v@v/chi+chi*(B@B))/(2*a**4))
            near(T[0,0],(v@v/chi-chi*(B@B))/(2*a**4))
            if u+2e-12<.5*chi*abs(P): raise ValueError("chiral bound")
            if v is not C:
                near(T,0.)
                near(u,.5*chi*abs(P))
    print("Stress, normal traction and chiral energy bound passed for 288 cases")

if __name__=="__main__":
    observations()
    screens()
    stress()
    print("All radio, two-epoch and stress checks passed.")

