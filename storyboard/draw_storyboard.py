import math, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon, FancyArrowPatch

L = dict(thigh=.45, shin=.45, torso=.55, neck=.08, head=.11, ua=.30, fa=.28)
M = dict(trunk=.578, thigh=.1, shin=.046, foot=.014, ua=.027, fa=.022)
BODY, SHIELD, SWORD = 80., 8., 1.

def down(a):  # angle from straight down, + = forward (+x)
    r = math.radians(a); return (math.sin(r), -math.cos(r))
def up(a):
    r = math.radians(a); return (math.sin(r), math.cos(r))
def add(p, d, l): return (p[0]+d[0]*l, p[1]+d[1]*l)

def solve(p):
    hip0 = (0., 0.)
    sh = add(hip0, up(p["torso"]), L["torso"])
    neck = add(sh, up(p["torso"]), L["neck"])
    head = add(neck, up(p["torso"]), L["head"])
    out = {"hip": hip0, "sh": sh, "head": head, "neck": neck}
    for s in ("L", "R"):
        a, b = p["leg"+s]
        knee = add(hip0, down(a), L["thigh"])
        ank = add(knee, down(a-b), L["shin"])
        out["knee"+s], out["ank"+s] = knee, ank
        ua, e = p["arm"+s]
        el = add(sh, down(ua), L["ua"])
        hd = add(el, down(ua+e), L["fa"])
        out["el"+s], out["hand"+s] = el, hd
    # place on ground
    if "hip" in p:
        off = (p["hip"][0], p["hip"][1])
    else:
        lo = min(out["ankL"][1], out["ankR"][1])
        off = (p.get("x", 0.), -lo + .04 + p.get("air", 0.))
    for k, v in out.items(): out[k] = (v[0]+off[0], v[1]+off[1])
    return out

def com(o):
    pts = []
    mid = lambda a, b, t=.5: (a[0]+(b[0]-a[0])*t, a[1]+(b[1]-a[1])*t)
    pts.append((M["trunk"]*BODY, mid(o["hip"], o["sh"], .55)))
    for s in "LR":
        pts += [(M["thigh"]*BODY, mid(o["hip"], o["knee"+s], .43)),
                (M["shin"]*BODY, mid(o["knee"+s], o["ank"+s], .43)),
                (M["foot"]*BODY, o["ank"+s]),
                (M["ua"]*BODY, mid(o["sh"], o["el"+s])),
                (M["fa"]*BODY, mid(o["el"+s], o["hand"+s]))]
    pts.append((SHIELD, mid(o["elL"], o["handL"])))
    pts.append((SWORD, o["handR"]))
    m = sum(w for w, _ in pts)
    return (sum(w*q[0] for w, q in pts)/m, sum(w*q[1] for w, q in pts)/m)

def seg(ax, a, b, c, w, z):
    ax.plot([a[0], b[0]], [a[1], b[1]], color=c, lw=w, solid_capstyle="round", zorder=z)

def draw(ax, p, fade=False):
    o = solve(p)
    far, near, body = "#9aa3ad", "#1f2a36", "#1f2a36"
    # far side: right limbs (sword arm)
    for (a, b) in (("hip", "kneeR"), ("kneeR", "ankR")):
        seg(ax, o[a], o[b], far, 4, 1)
    fdir = 1 if p.get("face", 1) > 0 else -1
    seg(ax, o["ankR"], (o["ankR"][0]+.12*fdir, o["ankR"][1]-.02), far, 4, 1)
    seg(ax, o["sh"], o["elR"], far, 4, 1); seg(ax, o["elR"], o["handR"], far, 4, 1)
    # gladius
    sd = p.get("sword", 0)
    tip = add(o["handR"], down(sd), .55) if p.get("sword_down", True) else add(o["handR"], up(sd), .55)
    seg(ax, o["handR"], tip, "#8a5a2b", 2.5, 2)
    # trunk + head
    seg(ax, o["hip"], o["sh"], body, 6, 3); seg(ax, o["sh"], o["neck"], body, 5, 3)
    ax.add_patch(Circle(o["head"], L["head"]*.95, fc="white", ec=body, lw=2.5, zorder=4))
    # near leg
    seg(ax, o["hip"], o["kneeL"], near, 5, 5); seg(ax, o["kneeL"], o["ankL"], near, 5, 5)
    seg(ax, o["ankL"], (o["ankL"][0]+.12*fdir, o["ankL"][1]-.02), near, 5, 5)
    # near arm + scutum
    seg(ax, o["sh"], o["elL"], near, 5, 6); seg(ax, o["elL"], o["handL"], near, 5, 6)
    c = ((o["elL"][0]+o["handL"][0])/2, (o["elL"][1]+o["handL"][1])/2)
    sa = p.get("shield", 0)  # shield tilt from vertical, + = top leans forward
    u = up(sa); n = (u[1], -u[0])
    hh, tt = .48, .05
    sc = (c[0]+n[0]*.07*fdir, c[1]+n[1]*.07*fdir)
    poly = [(sc[0]+u[0]*hh+n[0]*tt, sc[1]+u[1]*hh+n[1]*tt), (sc[0]+u[0]*hh-n[0]*tt, sc[1]+u[1]*hh-n[1]*tt),
            (sc[0]-u[0]*hh-n[0]*tt, sc[1]-u[1]*hh-n[1]*tt), (sc[0]-u[0]*hh+n[0]*tt, sc[1]-u[1]*hh+n[1]*tt)]
    ax.add_patch(Polygon(poly, closed=True, fc="#b8322a", ec="#6e1a14", lw=1.5, zorder=7))
    # contacts
    for s in p.get("contact", "LR"):
        q = o["ank"+s]; ax.add_patch(Circle((q[0]+.05*fdir, 0.), .045, fc="#2e9e5b", ec="none", zorder=8))
    for q in p.get("extra_contacts", []):
        q = (q[0]+p.get("_X", 0), q[1])
        ax.add_patch(Circle(q, .045, fc="#2e9e5b", ec="none", zorder=8))
    # centre of mass
    cm = com(o)
    ax.plot([cm[0]], [cm[1]], marker="X", ms=9, color="#e08a00", mec="white", zorder=9)
    if p.get("com_line", True):
        ax.plot([cm[0], cm[0]], [cm[1], 0], ls=":", color="#e08a00", lw=1.3, zorder=0)
    return o, cm

POSES = {
 # beat 1 shield step
 "1a": dict(torso=8, legL=(25, 20), legR=(-20, 15), armL=(55, 70), armR=(-10, 60), shield=5, sword=120, contact="LR"),
 "1b": dict(torso=10, legL=(40, 60), legR=(-5, 10), armL=(55, 70), armR=(-10, 60), shield=5, sword=120, contact="R", x=.15),
 "1c": dict(torso=8, legL=(25, 20), legR=(-20, 15), armL=(55, 70), armR=(-10, 60), shield=5, sword=120, contact="LR", x=.45),
 # beat 2 shield bash
 "2a": dict(torso=0, legL=(20, 30), legR=(-15, 25), armL=(35, 80), armR=(-10, 60), shield=0, sword=120, contact="LR"),
 "2b": dict(torso=28, legL=(42, 25), legR=(-30, 0), armL=(85, 20), armR=(-15, 60), shield=12, sword=120, contact="LR", x=.3),
 "2c": dict(torso=10, legL=(28, 22), legR=(-18, 15), armL=(55, 70), armR=(-10, 60), shield=5, sword=120, contact="LR", x=.4),
 # beat 3 thrust
 "3a": dict(torso=5, legL=(22, 20), legR=(-18, 15), armL=(55, 70), armR=(-20, 95), shield=5, sword=100, contact="LR"),
 "3b": dict(torso=25, legL=(45, 30), legR=(-30, 0), armL=(40, 80), armR=(95, 0), shield=0, sword=92, contact="LR", x=.3),
 "3c": dict(torso=8, legL=(25, 20), legR=(-20, 15), armL=(55, 70), armR=(-10, 60), shield=5, sword=120, contact="LR", x=.1),
 # beat 4 hit reaction
 "4a": dict(torso=-22, legL=(15, 10), legR=(-15, 10), armL=(30, 60), armR=(30, 40), shield=-15, sword=130, contact="LR"),
 "4b": dict(torso=-12, legL=(5, 5), legR=(-30, 35), armL=(50, 50), armR=(60, 30), shield=-5, sword=140, contact="L", x=-.35),
 "4c": dict(torso=8, legL=(25, 20), legR=(-20, 15), armL=(55, 70), armR=(-10, 60), shield=5, sword=120, contact="LR", x=-.6),
 # beat 5 jump attack
 "5a": dict(torso=20, legL=(55, 90), legR=(-30, 5), armL=(50, 60), armR=(-35, 40), shield=10, sword=150, contact="R"),
 "5b": dict(torso=5, legL=(60, 100), legR=(10, 90), armL=(50, 70), armR=(170, 20), shield=10, sword=170, sword_down=True, contact="", x=.3, air=.55),
 "5c": dict(torso=30, legL=(60, 75), legR=(-10, 70), armL=(50, 60), armR=(70, 10), shield=10, sword=60, contact="LR", x=.35),
 # beat 6 knockdown
 "6a": dict(torso=-28, legL=(20, 15), legR=(-10, 10), armL=(70, 40), armR=(80, 30), shield=-20, sword=140, contact="LR"),
 "6b": dict(torso=-55, legL=(40, 70), legR=(20, 80), armL=(90, 30), armR=(120, 20), shield=-40, sword=160, contact="LR", x=-.35),
 "6c": dict(torso=-90, legL=(86, 4), legR=(82, 0), armL=(-75, 0), armR=(-100, 10), shield=-90, sword=-80, contact="",
            hip=(.1, .1), com_line=False, extra_contacts=[(.1, 0.), (-.45, 0.), (.95, 0.)]),
}

BEATS = [
 ("1  Стойка и шаг под щитом", ["1a", "1b", "1c"], ["0.0 с", "0.6 с", "1.2 с"]),
 ("2  Удар щитом", ["2a", "2b", "2c"], ["0.0 с", "0.4 с", "1.2 с"]),
 ("3  Укол гладием", ["3a", "3b", "3c"], ["0.0 с", "0.35 с", "1.2 с"]),
 ("4  Реакция на удар", ["4a", "4b", "4c"], ["0.0 с", "0.5 с", "1.5 с"]),
 ("5  Атака в прыжке", ["5a", "5b", "5c"], ["толчок", "вершина", "приземление"]),
 ("6  Падение", ["6a", "6b", "6c"], ["0.0 с", "0.6 с", "1.5 с"]),
]

def sheet(path, beats):
    rows = len(beats)
    fig, axes = plt.subplots(rows, 1, figsize=(10, 2.9*rows), dpi=110)
    if rows == 1: axes = [axes]
    for ax, (title, keys, caps) in zip(axes, beats):
        xs = [-1.3, 1.6, 4.5]
        for k, cap, X in zip(keys, caps, xs):
            p = dict(POSES[k])
            p["_X"] = X
            if "hip" in p: p["hip"] = (p["hip"][0]+X, p["hip"][1])
            else: p["x"] = p.get("x", 0)+X
            draw(ax, p)
            ax.text(X+.2, -.32, cap, ha="center", fontsize=10, color="#444")
        ax.plot([-2.4, 6.9], [0, 0], color="#777", lw=1.2, zorder=0)
        ax.set_title(title, loc="left", fontsize=13, fontweight="bold")
        ax.set_xlim(-2.4, 6.9); ax.set_ylim(-.45, 2.4); ax.set_aspect("equal"); ax.axis("off")
    fig.text(.01, .002, "зелёная точка = опора, оранжевый крест = центр масс (с щитом 8 кг и гладием 1 кг), красный = скутум", fontsize=9, color="#555")
    fig.tight_layout(rect=(0, .01, 1, 1))
    fig.savefig(path); plt.close(fig)

if __name__ == "__main__":
    sheet(sys.argv[1], BEATS)
