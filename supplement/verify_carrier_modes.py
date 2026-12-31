"""Appendix X: two translating sheets with fixed, closed helical currents.

The analytic calculation differentiates Green work in centroid/separation
coordinates. Independent verification solves for the interface potentials,
traction balance and central preparation, then differences the outer force.
"""
import mpmath as m

if not __debug__:
    raise RuntimeError("Enable assertions.")
m.mp.dps = 85
C, S, T = m.cosh, m.sinh, m.tanh
L = m.pi / 4
D = S(2*L)
d = m.atanh(D / (2 + C(2*L))) / 2
kc = (4*C(2*d) - 2) / D
kd = (4*C(2*d) + 2*C(2*L-2*d)) / D
g = S(L-d)*S(L)/D
w = g/T(L)
rho = 1/m.sqrt(5*g**2 + 6*w**2)
v = m.matrix([-1, 1, 1])/m.sqrt(3)
Sigma = m.diag([1,-1,1])
j1, j2 = m.matrix([1,0,1]), m.matrix([0,1,-1])
beta0 = m.sqrt(3)*g

def assert_eq(a, b, tolerance="1e-23"):
    assert m.norm(a-b) < m.mpf(tolerance), (a,b)

def green_reduction():
    assert_eq(m.fdot(j1,v), 0)
    assert_eq(m.fdot(j2,v), 0)
    assert_eq(2*S(2*d), S(2*L-2*d))
    assert L > d > 0 and kd > kc > 0
    assert_eq(beta0,m.fdot(v,Sigma*(beta0*v-g*(j1+j2))))
    W = (C(2*L) + C(2*d))/(2*D**2)
    diag = -1/D + W*(1/kc + 1/kd)
    cross = (1/kc - 1/kd)/D**2
    N = m.matrix([[diag, C(L+d)**2*cross],[C(L-d)**2*cross, diag]])
    a = m.fdot(j1+j2, Sigma*v)
    cp = -a*C(d)/kc
    hp = 8*S(2*d)*cp/D + a*S(d)
    derivative = -2*S(2*d)*cp*(1/kc + 1/kd)/D**2 + 4*W*hp/(kc*kd)
    return N, cp, derivative

def fields(h1,h2,left,right):
    # Solve simultaneously for the two interior Dirichlet traces.
    r, s, t = L+h1, h2-h1, L-h2
    a, b, c = 1/T(r)+1/T(s), -1/S(s), 1/T(s)+1/T(t)
    f, k = left/S(r)-rho*j1, right/S(t)-rho*j2
    u = (c*f-b*k)/(a*c-b**2)
    y = (a*k-b*f)/(a*c-b**2)
    normal1l = (C(r)*u-left)/S(r)
    normal1r = (y-C(s)*u)/S(s)
    normal2l = (C(s)*y-u)/S(s)
    normal2r = (right-C(t)*y)/S(t)
    assert_eq(normal1r-normal1l, rho*j1, "1e-70")
    assert_eq(normal2r-normal2l, rho*j2, "1e-70")
    force1 = (m.fdot(normal1r,normal1r)-m.fdot(normal1l,normal1l))/2
    force2 = (m.fdot(normal2r,normal2r)-m.fdot(normal2l,normal2l))/2
    center_b = Sigma*(S(h2)*u-S(h1)*y)/S(s)
    center_e = (C(h1)*y-C(h2)*u)/S(s)
    strength = m.fdot(center_b,center_b)+m.fdot(center_e,center_e)
    pairing = 2*m.fdot(center_b,center_e)
    left_load = (C(r)*left-u)/S(r)
    return force1, force2, strength, pairing, left_load

def prepare(t,control):
    def traces(beta,eta):
        z = rho*beta*C(L)*v
        a = rho*S(L)*(eta*v + control*t*(Sigma*v))
        return z-a, z+a
    def equations(h1,h2,beta,eta):
        a,b,s,p,_ = fields(h1,h2,*traces(beta,eta))
        return a,b,s-1,p-t
    sol = m.findroot(equations,(-d,d,beta0,0),tol=m.mpf("1e-75"))
    assert m.norm(equations(*sol)) < m.mpf("1e-65")
    h1,h2,beta,eta = sol
    assert -L < h1 < 0 < h2 < L
    return (h1,h2), traces(beta,eta)

def direct(t,control):
    h,(left,right) = prepare(t,control)
    eps = m.mpf("1e-15")
    N = m.zeros(2)
    def response(i,a):
        R = right.copy()
        R[i] += a
        # Freeze the two preparation controls during the independent
        # end variation. Both sheets are free to translate.
        def stationarity(h1,h2):
            return fields(h1,h2,left,R)[:2]
        x,y = m.findroot(stationarity,h,tol=m.mpf("1e-75"))
        f = fields(x,y,left,R)
        assert m.norm(f[:2]) < m.mpf("1e-65")
        return f[-1]
    for i in (0,1):
        col = (response(i,eps)-response(i,-eps))/(2*eps)
        N[0,i], N[1,i] = col[0], col[1]
    return N, sum(h)/2

def main():
    N, cp, k = green_reduction()
    assert_eq(direct(0,0)[0],N)
    for name,x in (("d",d),("kc",kc),("kd",kd),("rho",rho),("dc/dt at positive control",cp)):
        print(name,m.nstr(x,17))
    print("Reference end Hessian, rows at the left, columns at the right")
    for i in range(2):
        print(*(m.nstr(N[i,j],17) for j in range(2)))
    eps = m.mpf("1e-15")
    for control in (1,0,-1):
        M,c1 = direct(eps,control)
        P,c0 = direct(-eps,control)
        delta = (M-P)/(2*eps)
        signed = delta[0,0]-delta[1,1]
        assert_eq(signed,control*k)
        assert_eq((c1-c0)/(2*eps),control*cp)
        print("Control",control,"signed derivative",m.nstr(control*k,17))
    print("Flux jumps, both tractions, central strength and pairing, both end columns and all three derivatives passed.")
if __name__ == "__main__":
    main()
