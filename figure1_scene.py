"""
Figure 1 of the BioCCS policy commentary (conceptual figure, single scene).
"Why the date of a removal decides what it can offset."

One landscape, read from left to right:

  (1) Principle. A removal of 100 t CO2 and the part of it still absent from
      the atmosphere after 0 to 100 years (impulse response function, IRF).
      The ocean and the land return the rest.
  (2) Practice. Annual CO2 uptake behind the stored 900 t, 1927-2027, split
      into the part still absent from the atmosphere in 2027 and the part
      returned by the ocean and the land.
  (3) The conversion of 2027: 900 t CO2 into geological storage, 100 t at the
      stack, no removal.
  (4) The stored 900 t in two accounts: in the atmosphere of 2027 (438 t still
      absent) and on the CRCF removal unit (900 t removed in 2027).

CO2 absent from the atmosphere hangs below a zero line in (1) and (2): dark
green = still absent, pale green = returned by the ocean and the land.

All numbers are computed from the same model as Figure 2 (figure2_vintage.py):

  Growth:  Chapman-Richards, M(t) = Mmax * (1 - exp(-k t))**p
  IRF:     Jeltsch-Thoemmes & Joos (2020), five exponential terms plus constant
  Effect:  R(tau) = f_cap * sum_i dM_i * IRF(tau - t_i)      (Equation 1)

Usage:   python figure1_scene.py
Output:  Figure_1.png (600 dpi), Figure_1.pdf, Figure_1.svg, Figure_1_data.csv
Font:    Inter (https://rsms.me/inter, SIL Open Font License). The label
         positions are tuned for Inter. Without it the script falls back to
         DejaVu Sans and some labels may need small position changes.
PDF:     The SVG stores text as outlines. A PDF with outlined text, which
         needs no fonts at the publisher, is obtained from it with
         rsvg-convert -f pdf -o Figure_1.pdf Figure_1.svg
Option:  SHOW_FOOTER = True adds two text lines below the scene (consequence
         in the ETS and proposed rule).
"""
import logging
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch, Polygon, FancyArrowPatch, Circle

SHOW_FOOTER = False  # True adds two lines of text below the scene: consequence in the ETS, proposed rule

# ====================================================================== model
T_GROW   = 100
YR_PLANT = 1927
YR_HARV  = YR_PLANT + T_GROW      # 2027
M_HARV   = 1000.0                 # t CO2e in the wood at harvest
F_CAP    = 0.90                   # capture efficiency -> 900 t stored
K, P     = 0.03, 3.0              # Chapman-Richards rate constant and shape exponent

A0  = 0.008
A   = np.array([0.044, 0.112, 0.224, 0.310, 0.297])
TAU = np.array([68521.0, 5312.0, 362.0, 47.0, 6.0])


def irf(t):
    """Fraction of a CO2 pulse still in (or still absent from) the atmosphere after t years."""
    t = np.asarray(t, dtype=float)
    out = A0 + np.sum(A * np.exp(-t[..., None] / TAU), axis=-1)
    return np.where(t < 0, 0.0, out)


def stand(k=K, p=P, t_grow=T_GROW, m_harv=M_HARV):
    """Annual removals dM_i (t CO2), booked at mid-year, scaled to m_harv at harvest."""
    mmax = m_harv / (1.0 - np.exp(-k * t_grow)) ** p
    ages = np.arange(0, t_grow + 1)
    M = mmax * (1.0 - np.exp(-k * ages)) ** p
    return mmax, np.diff(M), np.arange(1, t_grow + 1) - 0.5


MMAX, dM, t_rem = stand()
STORED    = F_CAP * M_HARV                               # 900 t
STACK     = M_HARV - STORED                              # 100 t
uptake    = F_CAP * dM                                   # annual uptake behind the stored 900 t
absent_yr = uptake * irf(T_GROW - t_rem)                 # part of it still absent in 2027
ABSENT    = absent_yr.sum()                              # 438 t
RETURNED  = STORED - ABSENT                              # 462 t
MEAN_YEAR = YR_PLANT + np.sum(t_rem * dM) / np.sum(dM)   # 1976
LAG       = YR_HARV - MEAN_YEAR                          # 51 yr
IRF50, IRF100 = float(irf(50.0)), float(irf(100.0))      # 0.47, 0.37

print(f"stored {STORED:.0f} t | still absent in {YR_HARV}: {ABSENT:.1f} t | returned: {RETURNED:.1f} t")
print(f"mean year of removal {MEAN_YEAR:.1f} ({LAG:.1f} yr before harvest)")
print(f"IRF(50) = {IRF50:.3f}, IRF(100) = {IRF100:.3f}")

# ====================================================================== style
for _f in font_manager.findSystemFonts():
    if "Inter" in _f and "Display" not in _f:
        try:
            font_manager.fontManager.addfont(_f)
        except Exception:
            pass
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
plt.rcParams.update({
    "font.family": ["Inter", "DejaVu Sans"],
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "path",
})

INK    = "#1f2933"   # primary text
INK2   = "#55616b"   # secondary text
GREEN  = "#15632f"   # CO2 still absent from the atmosphere
GREENP = "#cfe2d2"   # removal returned by the ocean and the land
GREENL = "#7fae8a"   # outline of the returned part
RED    = "#de5b3f"   # account of the CRCF
REDD   = "#b23a22"   # red for small text
SKY    = "#e4eff7"
SKYT   = "#7d93a6"
SEA    = "#b9d5e8"
SEAD   = "#6f9dbf"
EARTH  = "#f1ece5"
SOIL   = "#dccdb7"
STRATA = "#e0d6c8"
SLATE  = "#34424d"   # geological storage
STEEL  = "#8693a0"
STEELD = "#5f6c78"
TREE   = "#2f7a45"
TREED  = "#215e33"
WOOD   = "#7a5a44"
LOG    = "#a07c61"

W, H = 180.0, (110.0 if SHOW_FOOTER else 100.5)   # mm
fig = plt.figure(figsize=(W / 25.4, H / 25.4))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(H, 0)     # origin top left, y downwards, units mm
ax.set_aspect("equal")
ax.axis("off")

FS, FS_S, FS_H = 6.5, 6.0, 7.2   # body, small, headings (pt)


# ---------------------------------------------------------------- primitives
def rect(x, y, w, h, fc, ec="none", lw=0.0, r=0.0, z=2, ls="-"):
    if r > 0:
        p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                           fc=fc, ec=ec, lw=lw, zorder=z, ls=ls)
    else:
        p = plt.Rectangle((x, y), w, h, fc=fc, ec=ec, lw=lw, zorder=z, ls=ls)
    ax.add_patch(p)


def poly(pts, fc, ec="none", lw=0.0, z=2):
    ax.add_patch(Polygon(pts, closed=True, fc=fc, ec=ec, lw=lw, zorder=z, joinstyle="round"))


def line(xs, ys, c=INK, lw=0.6, ls="-", z=3):
    ax.plot(xs, ys, color=c, lw=lw, ls=ls, zorder=z, solid_capstyle="butt", dash_capstyle="round")


def arrow(x1, y1, x2, y2, c=INK, lw=0.8, ms=5.0, z=4):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=ms, lw=lw,
                                 color=c, shrinkA=0, shrinkB=0, zorder=z, joinstyle="miter", capstyle="butt"))


def text(x, y, s, size=FS, c=INK, w=400, ha="left", va="center", rot=0, z=6):
    return ax.text(x, y, s, fontsize=size, color=c, fontweight=w, ha=ha, va=va, rotation=rot, zorder=z)


def lines(x, y, rows, dy=2.6, **kw):
    """Several lines of text with an explicit pitch dy (mm); y is the center of the first line."""
    for i, r in enumerate(rows):
        text(x, y + i * dy, r, **kw)


def text_width(s, size, w):
    """Width of a string in mm."""
    t = ax.text(0, 0, s, fontsize=size, fontweight=w)
    bb = t.get_window_extent(renderer=fig.canvas.get_renderer())
    t.remove()
    inv = ax.transData.inverted()
    return abs(inv.transform((bb.x1, 0))[0] - inv.transform((bb.x0, 0))[0])


def heading(x, y, n, s):
    """Numbered heading of a part of the scene."""
    ax.add_patch(Circle((x + 1.7, y), 1.7, fc=INK, ec="none", zorder=6))
    text(x + 1.7, y + 0.05, str(n), size=6.2, c="white", w=700, ha="center", z=7)
    text(x + 4.4, y, s, size=FS_H, w=700)


def conifer(x, y0, h, z=5):
    """Stylized conifer of height h (mm) standing at (x, y0)."""
    th, tw = 0.15 * h, max(0.07 * h, 0.35)
    rect(x - tw / 2, y0 - th, tw, th, WOOD, z=z)
    base, ch = y0 - 0.8 * th, h - 0.8 * th
    for a, b, wf, col in ((0.00, 0.46, 0.50, TREED), (0.24, 0.72, 0.41, TREE), (0.50, 1.00, 0.30, TREE)):
        yb, yt, w = base - a * ch, base - b * ch, wf * h
        poly([(x - w / 2, yb), (x + w / 2, yb), (x, yt)], col, z=z + 1)


# ====================================================================== the landscape
X0, X1 = 2.0, 178.0               # left and right edge of the scene
SKY_T, G, BOT = 2.0, 62.0, 98.5   # top of the sky, ground line, bottom of the scene
SHORE = 32.0                      # x where the land begins

rect(X0, SKY_T, X1 - X0, G - SKY_T, SKY, z=0)
rect(X0, G, X1 - X0, BOT - G, EARTH, z=0)
xs = np.linspace(X0, X1, 300)
for dy_, amp, ph in ((9.0, 0.5, 0.0), (20.0, 0.6, 1.3), (31.0, 0.5, 2.4)):
    line(xs, G + dy_ + amp * np.sin((xs - X0) / 9.0 + ph), c=STRATA, lw=0.7, z=1)
rect(SHORE, G, X1 - SHORE, 1.5, SOIL, z=1)                                   # topsoil
xw = np.linspace(X0, SHORE, 120)                                             # the ocean
yw = G + 0.45 + 0.35 * np.sin((xw - X0) / 0.75)
sb = np.linspace(0.0, 1.0, 40)                                                # seabed, from the shore outwards
poly(list(zip(xw, yw)) + list(zip(SHORE - (SHORE - X0) * sb, G + 0.45 + 27.0 * sb ** 1.5)), SEA, z=2)
line(xw, yw, c=SEAD, lw=0.7, z=3)
for x_a, x_b, dy_ in ((5.0, 12.0, 4.0), (14.0, 20.0, 6.0), (5.5, 10.5, 9.5)):
    xx = np.linspace(x_a, x_b, 40)
    line(xx, G + dy_ + 0.3 * np.sin((xx - x_a) / 0.75), c=SEAD, lw=0.5, z=3)
line([SHORE, X1], [G, G], c=INK, lw=0.7, z=5)
text(X0 + 2.2, G + 14.5, "O C E A N", size=FS_S, c="#4d7a9c", w=600)
text(SHORE + 2.5, G + 4.6, "L A N D", size=FS_S, c="#8a7a63", w=600)
for bx_, r_ in ((35.6, 1.25), (37.4, 0.95), (40.9, 1.1)):                    # shrubs on the shore
    ax.add_patch(Circle((bx_, G - r_ * 0.75), r_, fc=TREE, ec="none", zorder=5))
text(X1 - 2.6, 41.0, "A T M O S P H E R E", size=FS_S, c=SKYT, w=600, ha="center", rot=90)

HY, SY = 7.2, 12.7                # y of the headings and of the line below them
RZ = 16.5                         # zero line: atmosphere without the removal

# ====================================================================== (1) principle
vx0, vx1, vd = 8.5, 42.0, 22.0    # x of year 0 and of year 100; mm per 100 t
VX = lambda yr: vx0 + (vx1 - vx0) * yr / 100.0
heading(X0 + 1.5, HY, 1, "A removal loses its effect")
yrs = np.linspace(0, 100, 401)
rect(vx0, RZ, vx1 - vx0, vd, GREENP, ec=GREENL, lw=0.5, z=2)
poly([(vx0, RZ)] + [(VX(t), RZ + vd * v) for t, v in zip(yrs, irf(yrs))] + [(vx1, RZ)], GREEN, z=3)
line([vx0, vx1], [RZ, RZ], c=INK, lw=0.7, z=4)
for yr, lab, ha, dx in ((0, "removal", "left", -0.9), (50, "50 years", "center", 0.0), (100, "100 years", "right", 0.9)):
    line([VX(yr), VX(yr)], [RZ - 0.9, RZ], c=INK, lw=0.6, z=4)
    text(VX(yr) + dx, SY, lab, size=FS_S, c=INK2, ha=ha)
text(X0 + 3.6, RZ + vd / 2, "100 t CO₂ removed", size=FS_S, c=INK2, rot=90, ha="center")
text(VX(57), RZ + 4.2, "still absent", size=FS, c="white", w=700, ha="center")
text(VX(60), RZ + 17.6, "returned", size=FS, w=700, ha="center")
for yr, v in ((50, IRF50), (100, IRF100)):
    ax.add_patch(Circle((VX(yr), RZ + vd * v), 0.75, fc=GREEN, ec="white", lw=0.7, zorder=7))
    text(VX(yr) - (0 if yr < 100 else 1.5), RZ + vd * v + 2.4, f"{100 * v:.0f} t", size=FS, w=700,
         ha="center" if yr < 100 else "right")
for xa in (13.0, 38.0):                                                      # return by ocean and land
    arrow(xa, G - 1.6, xa, RZ + vd + 1.0, c=SEAD, lw=1.0, ms=5.5)
lines(25.5, 48.6, ["The ocean and the land", "return part of the CO₂."], dy=2.7, size=FS_S, ha="center")

# ====================================================================== (2) practice
tx0, tx1 = 52.0, 118.0            # x of 1927 and of 2027
TX = lambda yr: tx0 + (tx1 - tx0) * (yr - YR_PLANT) / T_GROW
rs = 18.5 / uptake.max()          # mm per (t CO2 per year)
heading(tx0 - 1.2, HY, 2, "A stand removes CO₂ year by year")
text(tx0, SY, f"annual uptake behind the stored {STORED:.0f} t", size=FS_S, c=INK2)

xr = np.r_[tx0, TX(YR_PLANT + t_rem), tx1]
up = np.r_[0.0, uptake, uptake[-1]] * rs
ab = np.r_[0.0, absent_yr, uptake[-1]] * rs
poly([(tx0, RZ)] + list(zip(xr, RZ + up)) + [(tx1, RZ)], GREENP, ec=GREENL, lw=0.5, z=2)
poly([(tx0, RZ)] + list(zip(xr, RZ + ab)) + [(tx1, RZ)], GREEN, z=3)
line([tx0, tx1], [RZ, RZ], c=INK, lw=0.7, z=4)
at = lambda yr: int(np.argmin(np.abs(YR_PLANT + t_rem - yr))) + 1
text(TX(1989), RZ + 2.5, f"still absent in {YR_HARV}: {ABSENT:.0f} t", size=FS, c="white", w=700, ha="center")

rows_ret = ["returned by the ocean", f"and the land: {RETURNED:.0f} t"]      # placed where the pale area is widest
lw_, lh_ = max(text_width(r, FS, 700) for r in rows_ret) + 0.6, 2.6 + 2.0
best = (-9.0, 0.0, 0.0)
for cx in np.arange(tx0 + lw_ / 2, tx1 - lw_ / 2, 0.25):
    xx = np.linspace(cx - lw_ / 2, cx + lw_ / 2, 31)
    top, bot = np.max(np.interp(xx, xr, RZ + ab)), np.min(np.interp(xx, xr, RZ + up))
    if bot - top - lh_ > best[0]:
        best = (bot - top - lh_, cx, (top + bot) / 2)
print(f"label 'returned' fits with {best[0]:.2f} mm to spare")
lines(best[1], best[2] - 1.3, rows_ret, dy=2.6, size=FS, ha="center", w=700)

# the same stand at six ages; height growth levels off after about 50 years
HMAX = 18.0
for yr in (1934, 1950, 1966, 1986, 2003, 2020):
    hgt = HMAX * (1.0 - np.exp(-0.05 * (yr - YR_PLANT))) ** 1.5
    conifer(TX(yr), G, hgt)
    y_from, y_to = RZ + up[at(yr)] + 1.0, G - hgt - 0.8
    if y_to - y_from > 2.5:
        arrow(TX(yr), y_from, TX(yr), y_to, c=GREEN, lw=0.7, ms=4.0)

xm = TX(MEAN_YEAR)
line([xm, xm], [RZ + up[at(MEAN_YEAR)], G + 2.2], c=INK, lw=0.6, ls=(0, (1, 2.2)), z=4)
for yr, wgt in ((YR_PLANT, 400), (YR_HARV, 700)):
    line([TX(yr), TX(yr)], [G, G + 2.2], c=INK, lw=0.7, z=5)
    text(TX(yr), G + 4.4, f"{yr}", size=FS, ha="center", w=wgt)
text(xm, G + 4.4, f"{MEAN_YEAR:.0f}", size=FS, ha="center", w=700)
text(xm, G + 7.3, f"mean year of removal, {LAG:.0f} years before the harvest", size=FS_S, c=INK2, ha="center")

# ====================================================================== (3) conversion
line([tx1, tx1], [RZ, G], c=INK, lw=0.6, z=4)
cx3 = tx1 + 4.5
heading(cx3 - 1.2, HY, 3, "The conversion moves the carbon")
text(cx3 + 3.2, SY, f"in {YR_HARV} from the wood into geological storage.", size=FS)
text(cx3 + 3.2, SY + 3.2, "It removes no CO₂ from the atmosphere.", size=FS, w=700)
for cx_, cy_ in ((tx1 + 3.9, G - 1.6), (tx1 + 7.1, G - 1.6), (tx1 + 5.5, G - 4.3)):
    ax.add_patch(Circle((cx_, cy_), 1.55, fc=LOG, ec=WOOD, lw=0.5, zorder=6))
    ax.add_patch(Circle((cx_, cy_), 0.65, fc="none", ec=WOOD, lw=0.35, zorder=7))
lines(tx1 + 2.2, G - 13.6, [f"{M_HARV:,.0f} t CO\u2082e", "in the wood,", "labile"], dy=2.4, size=FS_S)
arrow(tx1 + 9.6, G - 2.6, tx1 + 12.8, G - 2.6, c=INK, lw=0.8, ms=4.5)
px = tx1 + 13.6                                       # BioCCS plant
rect(px, G - 8.0, 15.0, 8.0, STEEL, z=5)
for k_ in range(3):
    rect(px + 1.7 + 4.3 * k_, G - 6.3, 3.0, 1.8, "#cfd7de", z=6)
rect(px + 9.9, G - 13.4, 3.3, 5.6, STEELD, r=0.6, z=5)
rect(px + 16.8, G - 21.0, 2.8, 21.0, STEELD, z=5)
text(px + 7.5, G - 2.2, "BioCCS", size=FS, c="white", w=600, ha="center")
sx = px + 18.2
arrow(sx, G - 21.8, sx, 24.0, c=INK2, lw=0.9, ms=5.0)
lines(sx + 1.8, 30.0, [f"{STACK:.0f} t CO\u2082", "at the stack"], dy=2.5, size=FS_S)

# ====================================================================== (4) two accounts of the stored 900 t
CT, CB = G + 15.3, G + 34.3       # top and bottom of the cards
HB = 4.5                          # height of a card header
sx0, sx1 = tx1 + 2.0, tx1 + 28.5  # geological storage
wx = px + 7.5
line([wx, wx], [G, CT - 0.4], c=SLATE, lw=1.6, z=4)
arrow(wx, CT - 3.6, wx, CT + 0.3, c=SLATE, lw=1.6, ms=6.0, z=4)
rect(sx0, CT, sx1 - sx0, CB - CT, SLATE, r=2.0, z=5)
smx = (sx0 + sx1) / 2
text(smx, CT + 7.0, f"{STORED:.0f} t CO₂", size=9.6, c="white", w=700, ha="center")
lines(smx, CT + 11.9, ["in geological storage,", "persistent"], dy=2.6, size=FS_S, c="#d5dde3", ha="center")

heading(tx0 - 1.2, G + 12.0, 4, f"The stored {STORED:.0f} t in two accounts")


def card(x0, x1, col, head):
    rect(x0, CT, x1 - x0, CB - CT, "white", ec=col, lw=0.9, r=1.2, z=5)
    rect(x0, CT, x1 - x0, HB, col, ec=col, lw=0.9, r=1.2, z=6)
    rect(x0, CT + HB - 1.4, x1 - x0, 1.4, col, ec=col, lw=0.9, z=6)
    text(x0 + 2.0, CT + HB / 2 + 0.1, head, size=FS, c="white", w=700, z=7)


lx0, lx1 = tx0, sx0 - 3.5                              # left: the atmosphere
card(lx0, lx1, GREEN, f"Atmosphere of {YR_HARV}")
ny = CT + HB + (CB - CT - HB) / 2
text(lx0 + 2.2, ny, f"{ABSENT:.0f} t", size=12.5, c=GREEN, w=700, z=7)
tx_ = lx0 + 2.2 + text_width(f"{ABSENT:.0f} t", 12.5, 700) + 2.2
text(tx_, ny - 3.6, f"of the {STORED:.0f} t are still absent.", size=FS, w=700, z=7)
lines(tx_, ny - 0.6, [f"The stand removed them {YR_PLANT}-{YR_HARV}.",
                      f"{RETURNED:.0f} t have been returned since."], dy=2.7, size=FS, z=7)
line([lx1, sx0], [ny, ny], c=INK, lw=0.6, z=4)

rx0, rx1 = sx1 + 3.5, X1 - 1.5                         # right: the CRCF
card(rx0, rx1, RED, "CRCF removal unit")
rmx = (rx0 + rx1) / 2
text(rmx, ny - 3.2, f"{STORED:.0f} t", size=12.5, c=RED, w=700, ha="center", z=7)
text(rmx, ny + 1.9, f"removed in {YR_HARV},", size=FS, w=700, ha="center", z=7)
text(rmx, ny + 4.7, f"overstated by {RETURNED:.0f} t", size=FS, c=REDD, w=700, ha="center", z=7)
line([sx1, rx0], [ny, ny], c=INK, lw=0.6, z=4)

# ====================================================================== text below the scene
if SHOW_FOOTER:
    for yy, lead, rest in (
        (BOT + 4.3, "In the ETS:",
         f"used to offset a fossil emission of {STORED:.0f} t in {YR_HARV}, the removal unit leaves "
         f"{RETURNED:.0f} t not compensated."),
        (BOT + 8.2, "Proposed rule:",
         "a removal unit offsets only an emission of the year in which its biomass grew.")):
        text(X0, yy, lead, size=FS + 0.3, w=700)
        text(X0 + text_width(lead, FS + 0.3, 700) + 1.3, yy, rest, size=FS + 0.3)

if __name__ == "__main__":
    fig.savefig("Figure_1.png", dpi=600)
    fig.savefig("Figure_1.pdf")
    fig.savefig("Figure_1.svg")
    # data behind the figure: part (2) by calendar year, part (1) by years since the removal
    n = np.arange(0, T_GROW + 1)
    np.savetxt("Figure_1_data.csv",
               np.column_stack([YR_PLANT + n, np.r_[np.nan, uptake], np.r_[np.nan, absent_yr], np.r_[np.nan, uptake - absent_yr],
                                n, 100.0 * irf(n)]),
               delimiter=",", comments="", fmt="%.3f",
               header="year,annual_uptake_behind_stored_900t_tCO2,still_absent_in_2027_tCO2,returned_by_2027_tCO2,"
                      "years_since_removal,still_absent_of_100t_removal_tCO2")
