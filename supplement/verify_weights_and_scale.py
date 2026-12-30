"""Version 3.3. Check design weights, heterogeneous fields and redshift sensitivity.

Run in Python 3.12 with the supplied NumPy and SciPy requirements. Synthetic
radio samples use no catalogue rows. The assumed transfer and the bound on
the endpoint weights are sensitivity calculations, not fits to the sky.
"""
from pathlib import Path
import csv
import math
import numpy as np
from scipy.special import iv

OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(exist_ok=True)
SEED = 20261230
TRIALS = 2000
NF = 156   # fields in each stratum
K = 3.91
SIGMA = np.deg2rad(7.)
A = iv(2,K)/iv(0,K)*np.exp(-8*SIGMA**2)
B = iv(4,K)/iv(0,K)*np.exp(-32*SIGMA**2)
# Cell order (low, high). A complete field contains 96 simulated observations.
N = np.array([[48,48],[8,88]])
F = np.array([[.48,.48],[.16,.48]])
THETA = np.deg2rad([.05,.25])
DELTA = THETA[1]-THETA[0]

def check(a,b,atol=2.e-12):
    np.testing.assert_allclose(a,b,rtol=1.e-11,atol=atol)

def csvout(name,header,rows):
    with (OUT/name).open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f)
        w.writerow(header.split())
        for row in rows:
            w.writerow([f"{x:.12g}" if isinstance(x,(float,np.floating)) else x for x in row])

def field_stats(n,f):
    lengths=f*A
    m8=f*B
    x=((1+m8)/2-lengths**2)/n
    y=(1-m8)/(2*n)
    b=lengths.prod(axis=1)
    d=y[:,1]*(lengths[:,0]**2+x[:,0])+y[:,0]*(lengths[:,1]**2+x[:,1])
    # Independent check via E|P|^2 and Re E(P^2) in the rotated frame.
    second_abs=(lengths**2+(1-lengths**2)/n).prod(axis=1)
    second_complex=(lengths**2+(m8-lengths**2)/n).prod(axis=1)
    check(d,(second_abs-second_complex)/2)
    return b,d

def linear_sd(v,b,d,rep):
    return np.rad2deg(np.sqrt((v*v)@d/rep)/(4*(v@b)))

def designs():
    b0,d0=field_stats(np.full((2,2),4000),np.array([[.48,.16],[.16,.48]]))
    check((b0/d0)[1]/(b0/d0)[0],1.)
    print(f"Table 5: optimal weight ratio 1, first-order SD {linear_sd(np.ones(2),b0,d0,1):.7f} deg")
    b,d=field_stats(N,F)
    v=np.array([np.ones(2),1/np.sum(1/N,axis=1),1/d,b/d])
    v/=v[:,0:1]
    sd=linear_sd(v,b,d,NF)
    check(sd[-1],np.rad2deg(1/np.sqrt(16*NF*np.sum(b**2/d))))
    # In the independent case the optimum dominates every nonnegative mixture.
    g=np.linspace(0.,1.,10001)
    trial=linear_sd(np.column_stack([1-g,g]),b,d,NF)
    assert sd[-1] <= trial.min()+1e-12
    print("Cell product amplitudes", b, "transverse variances", d)
    # A vanishing fourth moment provides no information but has finite noise.
    q,u=field_stats(np.array([[8,88]]),np.array([[0.,.48]]))
    check(q/u,0.)
    assert u[0]>0
    return b,d,v,sd

def cell(rng,shape,f):
    aligned=rng.random(shape)<f
    e=np.where(aligned,rng.vonmises(0.,K,shape)/2,
               rng.uniform(-np.pi/2,np.pi/2,shape))
    e+=rng.normal(0,SIGMA,shape)
    return np.exp(-4j*e).mean(axis=-1)

def simulate():
    b,d,v,sd=designs()
    rng=np.random.default_rng(SEED)
    names=['equal','count_only','inverse_D','amplitude_over_D']
    # All field weights fixed before generating any phase. Each stratum has
    # 156 fields. Stochastic field offsets are common to the two bins.
    errors=[]; raw=[]
    for _ in range(TRIALS//20):
        tot=[]
        for j in range(2):
            rot=np.exp(4j*rng.uniform(-np.pi/2,np.pi/2,(20,NF)))
            lo,hi=[cell(rng,(20,NF,N[j,k]),F[j,k])*np.exp(4j*THETA[k]) for k in (0,1)]
            P=hi*rot*np.conj(lo*rot)
            check(P,hi*np.conj(lo))
            tot.append(P.sum(axis=1))
        raw.append(np.stack(tot,axis=1))
        z=raw[-1]@v.T
        errors.append(np.rad2deg(np.angle(z*np.exp(-4j*DELTA))/4))
    err=np.concatenate(errors)
    assert err.shape==(TRIALS,4)
    products=np.concatenate(raw)*np.exp(-4j*DELTA)
    print("Observed/predicted transverse variance by stratum", products.imag.var(axis=0,ddof=1)/(NF*d))
    rows=[]
    for k,name in enumerate(names):
        e=err[:,k]
        row=[name,v[k,1],sd[k],e.mean(),e.std(ddof=1),np.sqrt(np.mean(e**2))]
        print(name, 'weight ratio, linear SD, bias, SD, RMSE',*(f'{x:.7f}' for x in row[1:]))
        rows.append(row)
    csvout("field_weight_summary.csv","design relative_weight linear_SD_deg bias_deg empirical_SD_deg RMSE_deg",rows)
    csvout("field_weight_trials.csv","replicate "+" ".join(t+"_error_deg" for t in names),
           ([i,*e] for i,e in enumerate(err,1)))

def scale():
    # q_e / q_o = x^4 (lambda_e/lambda_o)^4 chi_o/chi_e, x=1+z.
    rng=np.random.default_rng(7701)
    L,a,nu,chi=rng.uniform(.25,2.,size=(4,2,500))
    x=L[0]*nu[0]/(L[1]*nu[1])
    lam=L*nu/a
    Q=x**4*(lam[1]/lam[0])**4*chi[0]/chi[1]
    check(Q,(a[0]/a[1])**4*chi[0]/chi[1])
    # Comoving metric-null frequency independent of lapse for positive lapse.
    lapse=rng.uniform(.2,3.,size=L.shape)
    k=np.linalg.norm(rng.normal(size=(3,500)),axis=0)
    ks=-lapse*k/L
    check(-(ks/lapse)**2+(k/L)**2,0.)
    check(nu[0]/(nu[1]*(-ks[0]/lapse[0])/(-ks[1]/lapse[1])),x)
    M=2.
    rec=1101.**4
    rows=[]
    for z in (.5,7.7):
        low=(1+z)**4
        baseline=(low-1)/(rec-1)
        minimum=(low/M-1)/(rec*M-1)
        maximum=(low*M-1)/(rec/M-1)
        same=rec/low
        check(rec/same,low)
        h=np.geomspace(1/M,M,501)
        ratios=(low/h[:,None]-1)/(rec/h[None,:]-1)
        check(ratios.min()/minimum,1.)
        check(ratios.max()/maximum,1.)
        # χ proportional to x^4 gives Q=1 and no usable ratio anywhere.
        check(low/low-1.,0.)
        check(rec/rec-1.,0.)
        print(f"z={z}: constant {baseline:.10g}, M=2 interval [{minimum:.10g}, {maximum:.10g}], equal-angle weight ratio {same:.10g}")
        rows.append([z,baseline,minimum,maximum,same])
    # Independent offsets are allowed for the two observing channels.
    Q=np.array([1.5,2.,8.7,1101.])**4
    response=(Q[1]-Q[0])/(Q[3]-Q[2])
    for k in [-.28/(Q[3]-1),0.,.28/(Q[3]-1)]:
        for off_radio,off_cmb in [(.7,-.2),(.5,.1),(0.,0.)]:
            obs=k*(1.-Q)+np.array([off_radio,off_radio,off_cmb,off_cmb])
            contrast=obs[1]-obs[0]-response*(obs[3]-obs[2])
            check(contrast,0.,atol=1.e-15)
            obs[1]+=.10
            check(obs[1]-obs[0]-response*(obs[3]-obs[2]),.10,atol=1.e-15)
    print(f"Radio (1 vs 0.5) / CMB (1100 vs 7.7) contrast factor {response:.10g}")
    print(f"Absolute radio contrast for a 0.28 deg CMB difference: {response*.28:.10g} deg")
    csvout("scale_sensitivity.csv","z constant_ratio lower_M2 upper_M2 required_chi_rec_over_chi_z",rows)

if __name__=='__main__':
    print("Synthetic 312-field validation, seed",SEED,"trials",TRIALS)
    simulate()
    scale()
    print("All weighting and transfer checks passed.")
