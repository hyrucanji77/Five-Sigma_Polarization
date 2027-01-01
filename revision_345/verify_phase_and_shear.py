#!/usr/bin/env python3
"""What Does a Five-Sigma Polarization Rotation Identify? Version 3.45.
Reproducible checks for Section 8, Appendix AG and the stress limits in Appendix JS.
Use the versions in supplement/requirements.txt. All inputs here are synthetic.
"""
def verify_phase():
    """Continuous ramp with matched leads. All inputs are synthetic tests."""
    import numpy as np
    from scipy.integrate import solve_ivp
    from scipy.optimize import brentq

    def exact(u, xi, s):
        k = np.lib.scimath.sqrt(u*u + 2*s*u*xi)
        F = np.sinc(k/np.pi)
        t = 1/(np.cos(k) - 1j*(u+s*xi)*F)
        return t, 1j*s*xi*F*t

    def independent(u, xi, s):
        # Integrate from a unit outgoing wave, including its xi tangent.
        # The last state integrates the intensity before incident normalization.
        def rhs(x,y):
            U,V,A,B,_ = y
            w = u*u + 2*s*u*xi
            return [V,-w*U,B,-w*A-2*s*u*U,-abs(U)**2]
        sol=solve_ivp(rhs,(1.,0.),[1.+0j,1j*u,0j,0j,0j],method="DOP853",
                      rtol=2.e-12,atol=2.e-14)
        assert sol.success
        U,V,A,B,I=sol.y[:,-1]
        t=2/(U+V/(1j*u))
        r=t*(U-V/(1j*u))/2
        tangent=-(A+B/(1j*u))*t/2
        assert abs(tangent.imag-s*abs(t)**2*I.real)<5.e-10
        assert I.real>0
        return t,r

    def beta(u,xi):
        # Principal angle only where the chosen examples remain unaliased.
        return np.angle(exact(u,xi,1)[0]/exact(u,xi,-1)[0])/2

    count=0
    for u in (.25,1.,np.pi/2,2.,5.):
        for xi in (-1.,-.5,-.01,0.,.01,.5,1.):
            for s in (-1,1):
                t,r=exact(u,xi,s)
                a,b=independent(u,xi,s)
                assert abs(t-a)+abs(r-b)<5.e-10
                assert abs(abs(t)**2+abs(r)**2-1)<3.e-13
                count+=1
            assert abs(beta(u,xi)+beta(u,-xi))<5.e-14
        sample=np.array([beta(u,z) for z in np.linspace(-.5,.5,201)])
        assert np.all(np.diff(sample)>0)
        for xi in (-.4,-.01,.01,.4):
            angle=beta(u,xi)
            inv=brentq(lambda z: beta(u,z)-angle,-.5,.5)
            assert abs(inv-xi)<2.e-12
        c=np.cos(u)*(u*np.cos(u)-np.sin(u))/u**3
        for xi in (-.005,.005):
            assert abs(beta(u,xi)-xi-c*xi**3)<abs(xi)**5
    assert count==70
    for xi in (-1.,-.01,.01,1.):
        for u in (32.,64.,128.,512.):
            assert u*u*abs(beta(u,xi)-xi)<1.
    xi=.01
    diff=abs(exact(1,xi,-1)[1])**2-abs(exact(1,xi,1)[1])**2
    assert abs(diff-1.013559518e-6)<1.e-14
    assert abs(beta(1,xi)-.009999837276493)<1.e-14
    print("70 transmitted channels and 20 signed phase inversions passed.")
    print("u=1, xi=0.01: beta=%.12f rad, P_minus-P_plus=%.6e"%(beta(1,xi),diff))
def verify_shear():
    """Two illumination geometries and high-frequency stress norms, in units T_star=1."""
    import numpy as np

    # Composite Gauss quadrature with a panel narrower than one radian of kx.
    roots, weights = np.polynomial.legendre.leggauss(10)
    count = 0
    for xi in (1., -.4, 0.):
        for s in (-1., 1.):
            for u in (16., 128., 1024., 4096.):
                v = s*u
                k = np.sqrt(v*v+2*v*xi)
                N = int(np.ceil(k))
                x = ((np.arange(N)[:, None]+(roots+1)/2)/N).ravel()
                wt = np.tile(weights/(2*N), N)
                w = 1+2*x

                # Normalize the outgoing transmitted electric amplitude to one.
                # The optical curls fix U_x=v Z and the outgoing impedance at x=1.
                def limiting_projection(rho):
                    sn, cs = np.sin(k*rho), np.cos(k*rho)
                    U = cs-1j*u*sn/k
                    Z = (k*sn+1j*u*cs)/v
                    pi = (abs(U)**2+abs(Z)**2)/4
                    product = (U.conj()*Z).real/2
                    exact = .25+xi**2*(sn/k)**2/2-xi**2*(3-2*rho)*sn*cs/k
                    L = pi/2-xi*(3-2*rho)*product
                    assert np.max(abs(L-exact)) < 5.e-14
                    return L, pi
                rho = np.array([0.,np.pi/(4*k),3*np.pi/(4*k),1.])
                sample, endpi = limiting_projection(rho)
                grid, pi = limiting_projection(1-x)
                spread = np.ptp(np.r_[sample,grid])
                lo, hi = xi**2*(3/k-np.pi/k**2),xi**2*(3/k+.5/k**2)
                assert abs(sample[2]-sample[1]-lo) < 1.e-13
                assert lo-1.e-13 <= spread <= hi+1.e-13
                clamp = .25+(endpi[-1]-.5)/2+np.sum(wt*(pi-.5))
                assert abs(clamp-.25) <= 1.5*(xi/k)**2+1.e-13

                # At a left electric node use the real Q,Z solution instead.
                Q = 2*v*np.sin(k*x)/k
                Z = 2*np.cos(k*x)
                h = Q*Z/2
                pressure = (Q**2+Z**2)/4
                diff = (Q**2-Z**2)/4
                primitive = Q**2/(4*v)
                assert np.max(abs(pressure-1+2*xi*primitive)) < 2.e-14
                assert np.max(abs(diff+1-2*(v+xi)*primitive)) < 2.e-14
                assert np.max(abs(xi*primitive)) <= abs(xi*v)/k**2+1.e-14

                # Orthogonal residual after fitting span{1,x}. The second example
                # uses R=M+M_w+V_0, B=M_(x^2), D_0=M_x, with A=xi R.
                tilt = np.sqrt(12)*(x-.5)
                def squared_distance(f):
                    e = f-np.sum(wt*f)-np.sum(wt*tilt*f)*tilt
                    return np.sum(wt*e**2)
                m = 2*xi*w**2*h
                residual = xi*(w*h+primitive)+x**2*pressure+x*diff
                if u == 4096:
                    assert abs(u*spread-3*xi**2) < .003
                    assert abs(np.sum(wt*m)) < .006
                    assert abs(squared_distance(m)-48.4*xi**2) < .05
                    target = 1/180+(13*xi**2+1)/6
                    assert abs(squared_distance(residual)-target) < .004
                count += 1
    print("%d shear and standing-wave checks passed, including the projected trace limits."%count)

if __name__ == "__main__":
    verify_phase()
    verify_shear()
