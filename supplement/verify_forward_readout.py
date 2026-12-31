"""Appendix V. Recover a signed derivative from forward optical probes.

The test data are controls of identities only. No measured angle is used.
Use Python with assertions enabled. mpmath is installed with SymPy.
"""
from mpmath import mp
import sympy as sp

if not __debug__:
    raise RuntimeError("Enable assertions.")


def one_launch():
    # Smooth interval of length 1. Vary both even coefficients, and set
    # alpha'=eps*k. The second-order constant-coefficient ODE is exact.
    eps, k, h, d, m = sp.symbols("eps k h d m", real=True)
    q = sp.Symbol("q", positive=True)
    a = sp.pi/(2*q)
    L, C = a+eps*h, a+eps*d
    def amplitudes(s):
        w = sp.sqrt(q*q*L*C-s*q*L*k*eps)
        N = -w/(L*sp.sin(w))                    # stationary trace
        b = s*q*L*sp.sin(w)/w                   # unit inner momentum
        assert sp.simplify(N*b+s*q) == 0
        return N, b
    Np, bp = amplitudes(1)
    Nm, bm = amplitudes(-1)
    def delta(z):
        return sp.simplify(z.diff(eps).subs(eps,0))
    assert sp.simplify(delta(Np-Nm)-q*delta(bp+bm)) == 0
    gp, gm = (2+m*eps)*bp, (2+m*eps)*bm
    assert sp.simplify(sp.pi*delta((gp+gm)/(gp-gm))-k) == 0
    print("Quarter period, two independent even variations and shared gain: exact")


def two_launches(x):
    # Solve in canonical (D,b), then convert only at the two endpoints
    # to (E/g0,b). This never uses alpha' or Y' in the interior.
    q = 2*x/3
    def g(t): return 1+t
    def y(t): return mp.cos(2*t)/2
    def gamma(t): return mp.sin(t)+mp.mpf(1)/4
    def c(t): return mp.mpf(1)/3+mp.mpf(5)/7*(t**3+t*(1-t)/5)
    def Wdot(t):
        # D=Y E/g-alpha b. At reference Y=1, alpha=0.
        return mp.matrix([[y(t)-gamma(t)/g(t),-c(t)],[0,0]])
    def rotation(theta):
        co,si=mp.cos(theta),mp.sin(theta)
        return mp.matrix([[co,-si],[si,co]])
    def skew(U): return U[0,1]-U[1,0]
    readings=[]
    for s in (1,-1):
        def integrand(t):
            dL, dC = gamma(t)-g(t)*y(t), gamma(t)+g(t)*y(t)
            dA = s*q*mp.matrix([[-g(t)*c(t),-dC],[dL,g(t)*c(t)]])
            theta=s*q*(t+t*t/2)
            return rotation(s*x-theta)*dA*rotation(theta)
        dT=mp.matrix(2)
        for i in range(2):
            for j in range(2):
                dT[i,j]=mp.quad(lambda t: integrand(t)[i,j], [0,1])
        T0=rotation(s*x)
        assert abs(skew(T0.T*dT)+2*s*q*mp.quad(gamma,[0,1]))<mp.mpf("1e-42")
        dU=dT-Wdot(1)*T0+T0*Wdot(0)
        readings.append(skew(T0.T*dU)/2)
    assert abs(sum(readings)-(c(1)-c(0)))<mp.mpf("1e-42")
    print("Two launches, x/pi =",mp.nstr(x/mp.pi,5),
          "recovered slope", mp.nstr(sum(readings),16), "error < 1e-42")


if __name__ == "__main__":
    mp.dps=50
    one_launch()
    for phase in (mp.pi/7,mp.pi/2,mp.pi):
        two_launches(phase)
