"""Exact certificates for diffraction plus acoustic dispersion in binary mass chains.
Run: python verify_chain.py   (Python 3.9+ and SymPy).
Optional: python verify_chain.py --max-period 40
"""
import argparse
from collections import defaultdict
from itertools import combinations
import sympy as sp

x, y, z, h = sp.symbols("x y z h")
R = sp.Rational

def triangle_sum(points, period, order_at=None):
    """Sum products of the three cyclic arc lengths; order_at selects a chamber."""
    sub = {} if order_at is None else order_at
    ordered = sorted(map(sp.sympify, points), key=lambda p: p.subs(sub))
    return sum((b-a)*(c-b)*(period+a-c) for a,b,c in combinations(ordered, 3))

def trace_polynomial(n, sites):
    """Independent computation by the exact site transfer matrices."""
    a,b,c,d = 1,0,0,1
    for j in range(n):
        v = 2-z*(1+h*int(j in sites))
        a,b,c,d = sp.expand(v*a-c),sp.expand(v*b-d),a,b
    return sp.expand(a+d)

def family_certificates():
    # Coordinates are divided by m. x=i/m, y=j/m. Negative coordinates in D
    # are kept on an unwrapped interval of span less than the period.
    families = {
        "A":(2,[[0,x,x+y,1+x-y,1],[0,1+x,x+y,1+x-y,1]],
             [(R(1,8),R(1,4)),(R(1,4),R(1,8))]),
        "B":(5,[[0,x,1,2,2+x],[0,x,1,1+x,3]],
             [(s,0) for s in (R(1,4),R(3,4),R(5,4),R(7,4),R(9,4),R(5,2))]),
        "C":(6,[[0,1+x,2,2+x,4],[0,2,2+x,3+x,4]],[(R(1,4),0)]),
        "D":(6,[[x,1-x,2,2+x,3],[0,x,1-x,2+x,5]],
             [(s,0) for s in (R(1,4),R(3,4),R(5,4))]),
        "E":(6,[[0,x,1+x,2+x,3],[0,x,1,2,3+x],[0,1-x,1,2,4-x]],
             [(R(1,4),0)]),
        "F":(8,[[0,x,1,2+x,4],[0,x,1+x,2,4+x]],
             [(s,0) for s in (R(1,2),R(3,2),R(5,2),R(7,2))]),
    }
    # Independent copies of the formulas printed in the manuscript.
    # Adjacent order chambers may have the same reduced polynomial.
    expected = {
        "A": [[2*x*(x-2*y*y+2*y-1)], [-2*y*(2*x-1)*(y-1)]],
        "B": [[4*(x-1)]]*2 + [[-4*(x-2)*(x-1)]]*2 + [[4*(x-3)*(x-2)]]*2,
        "C": [[-4*x*(x-1)]],
        "D": [[-2*x*(2*x*x-3*x+9)], [-2*(2*x**3-3*x*x-3*x+6)],
              [-4*(3*x*x-9*x+7)]],
        "E": [[2*x*(3*x-5), 2*(x-1)*(3*x+2), 4*(2*x-1)]],
        "F": [[-2*x*(x+3)], [2*(3*x*x-11*x+4)]] + [[-6*(x-4)*(x-3)]]*2,
    }
    for label,(period,configs,chambers) in families.items():
        for (i,j),target in zip(chambers,expected[label]):
            # The sample fixes only the coordinate order. The result retains x,y.
            values = [triangle_sum(p,period,{x:i,y:j}) for p in configs]
            diffs = [sp.factor(a-b) for a,b in combinations(values,2)]
            assert len(diffs)==len(target)
            assert all(sp.expand(a-b)==0 for a,b in zip(diffs,target))
            print(label, (i,j), diffs)
    for i in range(1,5):
        configs = [[0,5,8*i,15+4*i,5-4*i],[0,5,4*i,15+8*i,15-4*i]]
        a,b = [triangle_sum([v%20 for v in p],20) for p in configs]
        assert a-b==(-140,-168,36,92)[i-1]
        print("G",i,a-b)
    for period,p,q in [(4,[0,x,1+x,2],[0,x,1,2+x]),
                       (13,[0,1,4,6],[0,1,3,9])]:
        diff = sp.factor(triangle_sum(p,period,{x:R(1,2)}) -
                         triangle_sum(q,period,{x:R(1,2)}))
        assert sp.expand(diff-({4:2*x*(x-1),13:-18}[period]))==0
        print("four",period,diff)

def distance_key(p,n):
    return tuple(sorted(min(b-a,n-b+a) for a,b in combinations(p,2)))

def gap_key(p,n):
    gaps = tuple(b-a for a,b in zip(p,p[1:]+(n+p[0],)))
    return min(v[i:]+v[:i] for v in (gaps,gaps[::-1]) for i in range(len(v)))

def finite_check(limit):
    for count in (4,5):
        pairs = 0
        for n in range(count,limit+1):
            seen,groups = set(),defaultdict(list)
            for tail in combinations(range(1,n),count-1):
                p = (0,)+tail
                key = gap_key(p,n)
                if key in seen:
                    continue
                seen.add(key)
                t = sum((b-a)*(c-b)*(n+a-c) for a,b,c in combinations(p,3))
                groups[distance_key(p,n)].append(t)
            for values in groups.values():
                pairs += len(values)*(len(values)-1)//2
                assert len(set(values))==len(values),(count,n,values)
        print("finite check, sites/max period/pairs:",count,limit,pairs)

def examples():
    cases = [(8,(0,1,3,4),(0,1,2,5)), (12,(0,1,3,5,6),(0,3,5,6,7)),
             (12,(0,1,3,6,7,10),(0,1,3,6,8,9))]
    for n,p,q in cases:
        assert distance_key(p,n)==distance_key(q,n) and gap_key(p,n)!=gap_key(q,n)
        pa,pb = trace_polynomial(n,p),trace_polynomial(n,q)
        delta = sp.factor(pa-pb)
        t = [triangle_sum(a,n) for a in (p,q)]
        assert sp.expand(delta).coeff(z,3) == sp.expand(-h**3*(t[0]-t[1]))
        assert sp.expand(delta).coeff(z,1)==sp.expand(delta).coeff(z,2)==0
        print("example N =",n,"number of marked sites =",len(p),"J =",t)
        if len(p)==6:
            assert delta==0
            assert {j for j in range(n) if (j-4)%n not in p}==set(q)
            print("Full symbolic trace difference:",delta)
        if len(p)==5:
            values = [v.subs({z:R(9,4),h:1}) for v in (pa,pb)]
            assert values==[R(27949,524288),R(24184093,524288)]
            print("Pass/stop test at omega=3/2:",values)
        for v in (pa,pb):
            assert v.coeff(z,1)==-n*(n+h*len(p))
        print("coefficients at h=1",[[p.subs(h,1).coeff(z,j) for j in range(5)]
                                     for p in [pa,pb]])

def shortest_cell_catalogue():
    """Classify all weight-six bracelets at the first non-unique period."""
    groups = defaultdict(list)
    seen = set()
    for tail in combinations(range(1,12),5):
        sites = (0,)+tail
        orbit = gap_key(sites,12)
        if orbit in seen:
            continue
        seen.add(orbit)
        groups[distance_key(sites,12)].append(sites)
    pair_count = 0
    unresolved = []
    for candidates in groups.values():
        for first,second in combinations(candidates,2):
            pair_count += 1
            if triangle_sum(first,12)==triangle_sum(second,12):
                unresolved.append((first,second))
    assert (len(seen),len(groups),pair_count)==(50,35,15)
    assert unresolved==[((0,1,3,6,7,10),(0,1,3,6,8,9))]
    print("N=12, s=6: 50 bracelets, 35 diffraction classes, 15 pairs, 1 unresolved.")

def draw_figure(filename):
    """Optional. Compare the eighth Bloch eigenfrequency from the bottom."""
    import numpy as np
    import matplotlib.pyplot as plt
    phases = np.linspace(0,np.pi,101)
    pairs = [[(0,1,3,5,6),(0,3,5,6,7)],[(0,1,3,6,7,10),(0,1,3,6,8,9)]]
    fig,axes = plt.subplots(1,2,figsize=(7.2,2.5),sharey=True)
    for ax,pair in zip(axes,pairs):
        for j,sites in enumerate(pair):
            mass = 1+np.isin(np.arange(12),sites).astype(float)
            stiffness = (np.diag([2.]*12)-np.diag(np.ones(11),1)
                         -np.diag(np.ones(11),-1)).astype(complex)
            values = []
            for phase in phases:
                stiffness[0,-1] = -np.exp(-1j*phase)
                stiffness[-1,0] = stiffness[0,-1].conjugate()
                dyn = stiffness/np.sqrt(np.outer(mass,mass))
                values.append(np.sqrt(np.linalg.eigvalsh(dyn)[7]))
            ax.plot(phases/np.pi,values,["-","--"][j],label=["S","T"][j])
            print("eighth frequency at pi/2:",len(sites),sites,values[50])
        ax.set_title(f"{len(pair[0])} substitution sites")
        ax.set_xlabel("Bloch phase / pi")
        ax.legend()
    axes[0].set_ylabel("Dimensionless frequency")
    fig.tight_layout()
    fig.savefig(filename)
    plt.close(fig)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-period",type=int,default=32)
    parser.add_argument("--plot",metavar="OUTPUT",help="Optional: save the band comparison figure.")
    args = parser.parse_args()
    family_certificates()
    examples()
    shortest_cell_catalogue()
    finite_check(args.max_period)
    if args.plot:
        draw_figure(args.plot)
