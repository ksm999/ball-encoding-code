#!/usr/bin/env python3
"""make_fig1_mapping.py -- Fig. 1 of the manuscript: how the quantized RGB colors are placed in the Bloch ball.

  python make_fig1_mapping.py                               # Fig. 1: 3D cutaway + top view -> figs/fig1_mapping
  python make_fig1_mapping.py --layout si --out figs/figS_meridian   # SI: meridian sections, ball vs sphere
  python make_fig1_mapping.py --layout four                 # the earlier four-panel version
  options: --L 64 --elev 26 --azim -35 --mapping ball|bicone --formats pdf svg png --dpi 600

Fig. 1a draws the ball as an opaque solid with the hues between 240 and 360 degrees removed: the
visible outer surface carries the pure codewords, and the two cut faces carry every codeword of
hue 0 and 240 degrees, so the mixed states inside are seen on the faces. Fig. 1b is the equatorial
section seen from the north pole. Every point is a codeword drawn in its own color. Figures are
saved at --width-mm (180) with 7-pt text. Only numpy and matplotlib are needed.
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle

MM = 1 / 25.4
FS, FS_LABEL = 7.0, 9.0
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "TeX Gyre Termes", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": FS,
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "path",
    "axes.linewidth": 0.5,
})
GRID = "0.72"                     # light structural lines
EDGE = "0.30"                     # point outlines, so that white and pastel codewords stay visible


# ---------------------------------------------------------------- encodings
def hue_index(r, g, b):
    """Six-sector HSL hue index j, H = j pi / (3D); returns (j, D)."""
    mx, mn = max(r, g, b), min(r, g, b)
    D = mx - mn
    if D == 0:
        return 0, 0
    if r == mx:
        return (g - b) % (6 * D), D
    if g == mx:
        return (b - r) + 2 * D, D
    return (r - g) + 4 * D, D


def color_from_index(ell, D, j):
    """The color with lightness index ell = Mx + Mn, chroma D and hue index j."""
    mx, mn = (ell + D) // 2, (ell - D) // 2
    if D == 0:
        return (mx, mx, mx)
    s, k = divmod(j % (6 * D), D)
    return [(mx, mn + k, mn), (mx - k, mx, mn), (mn, mx, mn + k),
            (mn, mx - k, mx), (mn + k, mn, mx), (mx, mn, mx - k)][s]


def bloch_vector(c, L, mapping="ball"):
    """ball: radius = saturation x sphere radius at that height; bicone: radius = chroma D/N."""
    r, g, b = (int(v) for v in c)
    N, mx, mn = L - 1, max(r, g, b), min(r, g, b)
    ell, D = mx + mn, mx - mn
    z = 1.0 - ell / N
    j, _ = hue_index(r, g, b)
    H = j * np.pi / (3 * D) if D else 0.0
    if mapping == "bicone":
        rho = D / N
    else:
        m = min(ell, 2 * N - ell)
        rho = (D / m if m else 0.0) * np.sqrt(max(0.0, 1.0 - z * z))
    return np.array([rho * np.cos(H), rho * np.sin(H), z])


def sphere_theta(mx, mn, N):
    """Polar angle of the sphere encoding of the earlier formulation (black at the north pole)."""
    ell, h = mx + mn, np.pi / (2 * N)
    if ell == 0:
        return 0.0
    if ell == 2 * N:
        return np.pi
    if ell == N:
        i = mn
        if i == 0:
            return np.pi / 2
        if i % 2 == 0:
            return np.pi / 2 + (h / 2) * (i // 2) / ((N + 1) // 2 - 1)
        return np.pi / 2 - (h / 2) * ((i + 1) // 2) / ((N + 1) // 2)
    if ell < N:
        a, i = N - ell, mn
        f = (N - a) // 2
        return (N - a) * h - h / 2 + h * i / (f + 1) if a % 2 else (N - a) * h + h / 2 - h * (i + 1) / (f + 1)
    a, i = ell - N, N - mx
    f = (N - a) // 2
    return (N + a) * h + h / 2 - h * i / (f + 1) if a % 2 else (N + a) * h - h / 2 + h * (i + 1) / (f + 1)


def display_rgb(c, L):
    return tuple(round(255 * v / (L - 1)) / 255 for v in c)


def pairs(N):
    """All (ell, D) with D of the parity of ell and D <= min(ell, 2N - ell)."""
    for ell in range(2 * N + 1):
        m = min(ell, 2 * N - ell)
        for D in range(ell % 2, m + 1, 2):
            yield ell, D


# ---------------------------------------------------------------- panels
def psize(base, L):
    """Marker area that keeps neighbouring codewords apart as the grid gets finer (base is for L = 9)."""
    fill = 1.0 if L <= 9 else (3.0 if L <= 25 else 6.5)  # fine grids: markers touch
    return base * fill * (8.0 / (L - 1)) ** 2


def plw(L):
    return 0.25 if L <= 9 else (0.08 if L <= 25 else 0.0)


def pec(L):
    """Outline colour: at dense grids an outline is as wide as the marker and greys the colors."""
    return EDGE if L <= 25 else "face"


def dots(ax, xy, cols, size, L=9):
    ax.scatter(xy[:, 0], xy[:, 1], s=psize(size, L), c=cols, edgecolors=pec(L), linewidths=plw(L), zorder=3)


def frame2d(ax, lim=1.32):
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.add_patch(Circle((0, 0), 1.0, fill=False, lw=0.6, ec="0.25", zorder=1))
    ax.plot([-1.12, 1.12], [0, 0], color=GRID, lw=0.4, ls=(0, (3, 2)), zorder=0)
    ax.plot([0, 0], [-1.12, 1.12], color=GRID, lw=0.4, ls=(0, (3, 2)), zorder=0)


def note(ax, text, xy, xytext, ha="left", va="center"):
    ax.annotate(text, xy=xy, xytext=xytext, ha=ha, va=va, fontsize=FS,
                arrowprops=dict(arrowstyle="-", lw=0.4, color="0.35", shrinkA=0, shrinkB=2.5))


def panel_3d(ax, L, mapping, elev, azim):
    N = L - 1
    levels = sorted({int(round(f * 2 * N)) for f in (0, 0.25, 0.5, 0.75, 1.0)})
    t = np.linspace(0, 2 * np.pi, 181)
    for phi in np.arange(0, np.pi, np.pi / 6):            # meridians every 30 degrees
        ax.plot(np.sin(t) * np.cos(phi), np.sin(t) * np.sin(phi), np.cos(t), color=GRID, lw=0.3, alpha=0.6)
    ax.plot(np.cos(t), np.sin(t), 0 * t, color=GRID, lw=0.35, alpha=0.8)
    pts, cols = [], []
    for ell in levels:
        z = 1 - ell / N
        if 0 < ell < 2 * N:                                  # this level's disk boundary on the sphere
            rad = np.sqrt(1 - z * z) if mapping == "ball" else min(ell, 2 * N - ell) / N
            ax.plot(rad * np.cos(t), rad * np.sin(t), z + 0 * t, color="0.45", lw=0.35, ls=(0, (2, 2)))
        m = min(ell, 2 * N - ell)
        for D in range(ell % 2, m + 1, 2):
            for j in range(max(1, 6 * D)):
                c = color_from_index(ell, D, j)
                pts.append(bloch_vector(c, L, mapping))
                cols.append(display_rgb(c, L))
    pts = np.array(pts)
    ax.plot([0, 0], [0, 0], [-1, 1], color="0.45", lw=0.5, ls=(0, (3, 2)))   # gray axis
    ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], s=7, c=cols, edgecolors=EDGE, linewidths=0.2, depthshade=False)
    for v, lab in (((1.50, 0, 0), "$x$"), ((0, 0, 1.40), "$z$")):
        ax.quiver(0, 0, 0, *v, color="0.1", lw=0.5, arrow_length_ratio=0.06)
        ax.text(*(1.08 * np.array(v)), lab, fontsize=FS + 1, ha="center", va="center")
    arc = np.radians(np.linspace(12, 78, 40))               # direction of increasing hue
    ax.plot(1.22 * np.cos(arc), 1.22 * np.sin(arc), 0 * arc, color="0.1", lw=0.5)
    ax.quiver(1.22 * np.cos(arc[-2]), 1.22 * np.sin(arc[-2]), 0, -0.12 * np.sin(arc[-1]), 0.12 * np.cos(arc[-1]), 0,
              color="0.1", lw=0.5, arrow_length_ratio=0.9)
    ax.text(1.30 * np.cos(arc[20]), 1.30 * np.sin(arc[20]), 0.06, "$H$", fontsize=FS + 1, ha="left", va="bottom")
    ax.text(0.10, 0, 1.13, r"black $|0\rangle$", fontsize=FS, ha="left", va="bottom")
    ax.text(0.10, 0, -1.16, r"white $|1\rangle$", fontsize=FS, ha="left", va="top")
    ax.text(1.66, 0, -0.10, r"$H=0^\circ$", fontsize=FS, ha="center", va="top")
    ax.text(0.06, 0, -0.93, "gray axis", fontsize=FS, ha="left", va="center")
    ax.set_xlim(-1.05, 1.05)
    ax.set_ylim(-1.05, 1.05)
    ax.set_zlim(-1.05, 1.05)
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=elev, azim=azim)
    ax.set_axis_off()


def panel_equator(ax, L, mapping):
    N = L - 1
    ell = N                                                  # the equator z = 0
    xy, cols = [], []
    for D in range(ell % 2, min(ell, 2 * N - ell) + 1, 2):
        for j in range(max(1, 6 * D)):
            c = color_from_index(ell, D, j)
            xy.append(bloch_vector(c, L, mapping)[:2])
            cols.append(display_rgb(c, L))
    frame2d(ax)
    dots(ax, np.array(xy), cols, 11, L)
    for deg, name in ((0, "red"), (60, "yellow"), (120, "green"), (180, "cyan"), (240, "blue"), (300, "magenta")):
        a = np.radians(deg)
        x, y = 1.13 * np.cos(a), 1.13 * np.sin(a)
        ha = "left" if np.cos(a) > 0.3 else ("right" if np.cos(a) < -0.3 else "center")
        ax.text(x, y, f"{deg}$^\\circ$ {name}" if ha != "right" else f"{name} {deg}$^\\circ$",
                fontsize=FS, ha=ha, va="center")
    ax.text(1.17, -0.11, "$x$", fontsize=FS + 1, ha="center", va="top")
    ax.text(0.07, 1.17, "$y$", fontsize=FS + 1, ha="left", va="center")
    radius = r"saturation $S$" if mapping == "ball" else r"chroma $C$"
    ax.text(0, -1.24, r"azimuth $=$ hue $H$,  radius $=$ " + radius, fontsize=FS, ha="center", va="top")


def panel_3d_cutaway(ax, fig, L, mapping, elev, azim, cut=(240.0, 360.0)):
    """The ball as an opaque solid with the hues between cut[0] and cut[1] removed: the visible surface
    carries the pure codewords, and the two cut faces (hues cut[1] and cut[0]) carry every codeword
    of those hues, so the mixed states inside appear on the faces."""
    from mpl_toolkits.mplot3d import proj3d
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    N = L - 1
    c0, c1 = np.radians(cut[0]), np.radians(cut[1]) % (2 * np.pi)
    e, a = np.radians(elev), np.radians(azim)
    view = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
    ax.computed_zorder = False

    t = np.linspace(0, np.pi, 121)
    faces = []
    for phi in (c0, c1):                                         # cut faces: half disks, light fill
        faces.append(list(zip(np.sin(t) * np.cos(phi), np.sin(t) * np.sin(phi), np.cos(t))))
    ax.add_collection3d(Poly3DCollection(faces, facecolors="#eeeeee", edgecolors="0.25", linewidths=0.5,
                                         zorder=1))
    th, ph = np.meshgrid(np.linspace(0, np.pi, 61), np.linspace(0, c0, 81))   # remaining outer surface
    X, Y, Z = np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)
    vis = (np.stack([X, Y, Z], -1) @ view) > -0.02
    ax.plot_surface(np.where(vis, X, np.nan), np.where(vis, Y, np.nan), np.where(vis, Z, np.nan),
                    color="#f8f8f8", shade=False, linewidth=0, antialiased=True, zorder=0.5)
    sil = np.linspace(0, 2 * np.pi, 721)                      # silhouette circle of the ball
    u1 = np.cross(view, [0, 0, 1.0]); u1 /= np.linalg.norm(u1); u2 = np.cross(view, u1)
    sx, sy, sz = (np.outer(np.cos(sil), u1) + np.outer(np.sin(sil), u2)).T
    phs = np.mod(np.arctan2(sy, sx), 2 * np.pi)
    sx, sy, sz = (np.where(phs <= c0 + 1e-9, q, np.nan) for q in (sx, sy, sz))
    ax.plot(sx, sy, sz, color="0.25", lw=0.5, zorder=2)

    def front_line(x, y, z, **kw):                               # draw only the side facing the viewer
        v = np.c_[x, y, z] @ view
        x, y, z = (np.where(v > 0, q, np.nan) for q in (x, y, z))
        ax.plot(x, y, z, zorder=2, **kw)

    kept = np.linspace(0, c0, 161)                                # azimuths that remain
    for phi in np.radians(np.arange(30, cut[0], 30)):
        front_line(np.sin(t) * np.cos(phi), np.sin(t) * np.sin(phi), np.cos(t), color=GRID, lw=0.3)
    for z in (-0.5, 0.0, 0.5):
        r = np.sqrt(1 - z * z)
        front_line(r * np.cos(kept), r * np.sin(kept), z + 0 * kept, color=GRID, lw=0.3)

    face_pts, face_cols, skin_pts, skin_cols = [], [], [], []
    for ell, D in pairs(N):
        for j in range(max(1, 6 * D)):
            ang = j * np.pi / (3 * D) if D else 0.0
            c = color_from_index(ell, D, j)
            r = bloch_vector(c, L, mapping)
            on_face = D == 0 or abs(ang - c0) < 1e-9 or abs(ang) < 1e-9
            if on_face:
                face_pts.append(r); face_cols.append(display_rgb(c, L))
            elif ang < c0 and np.linalg.norm(r) > 1 - 1e-9 and r @ view > 0:
                skin_pts.append(r); skin_cols.append(display_rgb(c, L))
    for P, C, zo in ((np.array(face_pts), face_cols, 3), (np.array(skin_pts), skin_cols, 4)):
        ax.scatter(P[:, 0], P[:, 1], P[:, 2], s=psize(9, L), c=C, edgecolors=pec(L), linewidths=plw(L), depthshade=False,
                   zorder=zo)
    ax.plot([0, 0], [0, 0], [-1, 1], color="0.35", lw=0.5, ls=(0, (3, 2)), zorder=2.5)
    ax.plot([0, 0], [0, 0], [1, 1.36], color="0.1", lw=0.5, zorder=5)
    ax.set_xlim(-0.95, 0.95)
    ax.set_ylim(-0.95, 0.95)
    ax.set_zlim(-0.95, 0.95)
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=elev, azim=azim)
    ax.set_axis_off()
    fig.canvas.draw()
    Pm = ax.get_proj()

    def at(x, y, z):
        u, v, _ = proj3d.proj_transform(x, y, z, Pm)
        return u, v

    def lab(text, xyz, off, ha="left", va="center"):
        ax.annotate(text, xy=at(*xyz), xytext=off, textcoords="offset points", ha=ha, va=va, fontsize=FS,
                    arrowprops=dict(arrowstyle="-", lw=0.4, color="0.3", shrinkA=0, shrinkB=2.5), zorder=6)

    ax.annotate("", xy=at(0, 0, 1.40), xytext=at(0, 0, 1.0), zorder=6,
                arrowprops=dict(arrowstyle="-|>", lw=0.5, color="0.1", mutation_scale=6, shrinkA=0, shrinkB=0))
    ax.annotate("$z$", xy=at(0, 0, 1.47), ha="center", va="center", fontsize=FS + 1, zorder=6)
    q = N // 2
    lab(r"black $|0\rangle$", (0, 0, 1), (8, 10))
    lab(r"white $|1\rangle$", (0, 0, -1), (10, -8))
    lab(r"$H=0^\circ$ face", tuple(bloch_vector((N, q // 2, q // 2), L, mapping) * [1, 1, 1]), (34, -24))
    jf = int(round(cut[0] / 60)) * N                                 # hue index of the cut[0] face on the ring D = N
    lab(rf"$H={cut[0]:.0f}^\circ$ face", tuple(bloch_vector(color_from_index(N + q // 2, N - q // 2,
        int(round(cut[0] / 60)) * (N - q // 2)), L, mapping)), (-34, -30), ha="right")
    sk = np.array(skin_pts)
    lab("$S=1$: pure,\non the sphere", tuple(sk[int(np.argmax(sk @ np.array([0.574, 0.819, 0.10])))]),
        (26, 4), ha="left")
    p = bloch_vector((3 * q // 4, q // 4, q // 4), L, mapping)   # a mixed codeword high on the 0-degree face
    lab("$S<1$: mixed,\ninside", tuple(p), (78, 64))
    lab("gray axis, $S=0$", (0, 0, -0.5), (-40, -26), ha="right")


def panel_meridian_ball(ax, L, mapping):
    N = L - 1
    xy, cols = [], []
    for ell, D in pairs(N):
        mx, mn = (ell + D) // 2, (ell - D) // 2
        for c in ((mx, mn, mn), (mn, mx, mx)) if D else ((mx, mx, mx),):
            r = bloch_vector(c, L, mapping)
            xy.append((r[0], r[2]))
            cols.append(display_rgb(c, L))
    frame2d(ax)
    if mapping == "bicone":
        ax.plot([0, 1, 0, -1, 0], [1, 0, -1, 0, 1], color="0.5", lw=0.4)
    dots(ax, np.array(xy), cols, 11, L)
    q = N // 2
    ax.text(0, 1.10, r"black $|0\rangle$", ha="center", va="bottom", fontsize=FS)
    ax.text(0, -1.10, r"white $|1\rangle$", ha="center", va="top", fontsize=FS)
    ax.text(1.17, 0.05, "$x$", fontsize=FS + 1, ha="center", va="bottom")
    ax.text(1.15, -0.06, r"$H=0^\circ$", fontsize=FS, ha="center", va="top")
    ax.text(-1.15, -0.06, r"$H=180^\circ$", fontsize=FS, ha="center", va="top")
    p_pure = bloch_vector((q, 0, 0), L, mapping)                    # dark red, S = 1
    ell_m = N + 1                                                   # level just below the equator
    D_m = min(ell_m, 2 * N - ell_m) - 2                             # the interior codeword nearest the sphere
    p_mix = bloch_vector(((ell_m + D_m) // 2, (ell_m - D_m) // 2, (ell_m - D_m) // 2), L, mapping)
    if mapping == "ball":
        note(ax, "$S=1$: pure,\non the sphere", (p_pure[0], p_pure[2]), (0.98, 0.88))
        note(ax, "$S<1$: mixed,\ninside", (p_mix[0], p_mix[2]), (0.93, -0.70))
    else:
        note(ax, "cone surface,\n$C=1-|z|$", (p_pure[0], p_pure[2]), (0.98, 0.88))
        note(ax, "pure only at the\npoles and $z=0$, $C=1$", (1.0, 0.0), (0.80, -0.72))


def panel_meridian_sphere(ax, L):
    N = L - 1
    xy, cols = [], []
    for ell, D in pairs(N):
        mx, mn = (ell + D) // 2, (ell - D) // 2
        th = sphere_theta(mx, mn, N)
        xy.append((np.sin(th), np.cos(th)))                         # hue 0, and gray at phi = 0
        cols.append(display_rgb((mx, mn, mn) if D else (mx, mx, mx), L))
        if D:
            xy.append((-np.sin(th), np.cos(th)))                    # hue 180
            cols.append(display_rgb((mn, mx, mx), L))
    frame2d(ax)
    dots(ax, np.array(xy), cols, 8)
    ax.text(0, 1.10, r"black $|0\rangle$", ha="center", va="bottom", fontsize=FS)
    ax.text(0, -1.10, r"white $|1\rangle$", ha="center", va="top", fontsize=FS)
    ax.text(1.15, -0.06, r"$H=0^\circ$", fontsize=FS, ha="center", va="top")
    ax.text(-1.15, -0.06, r"$H=180^\circ$", fontsize=FS, ha="center", va="top")
    ax.text(0, 0.36, f"all {L * (L + 1) // 2} lightness" + "\u2013" + "chroma pairs\non the sphere, ordered\nby the polar angle",
            ha="center", va="center", fontsize=FS, linespacing=1.4, zorder=4,
            bbox=dict(fc="white", ec="none", pad=1.5))


# ---------------------------------------------------------------- figure
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--L", type=int, default=None,
                    help="levels per channel shown; odd L puts a level on the equator (default 64 for Fig. 1, 9 otherwise)")
    ap.add_argument("--mapping", choices=["ball", "bicone"], default="ball")
    ap.add_argument("--layout", choices=["two", "four", "si"], default="two",
                    help="two: 3D cutaway + top view (Fig. 1); si: meridian sections, ball vs sphere; four: old layout")
    ap.add_argument("--elev", type=float, default=26.0)
    ap.add_argument("--azim", type=float, default=-35.0)
    ap.add_argument("--width-mm", type=float, default=180.0)
    ap.add_argument("--out", default="figs/fig1_mapping")
    ap.add_argument("--formats", nargs="+", default=["pdf", "png"], choices=["pdf", "png", "svg", "eps"])
    ap.add_argument("--dpi", type=int, default=600)
    args = ap.parse_args()
    if args.L is None:
        args.L = 64 if args.layout == "two" else 9

    W = args.width_mm * MM
    ball_title = "Ball encoding" if args.mapping == "ball" else "Bicone encoding"
    if args.layout == "two":
        fig = plt.figure(figsize=(W, 0.50 * W))
        boxes = {"a": (-0.02, 0.00, 0.60, 0.93), "b": (0.60, 0.04, 0.39, 0.86)}
        titles = {"a": ball_title + ", hues $240^\\circ$" + "\u2013" + "$360^\\circ$ removed",
                  "b": "Equatorial section $z=0$, seen from the north pole"}
        panel_3d_cutaway(fig.add_axes(boxes["a"], projection="3d"), fig, args.L, args.mapping, args.elev, args.azim)
        panel_equator(fig.add_axes(boxes["b"]), args.L, args.mapping)
        tops = {"a": 0.99, "b": 0.99}
        xs = {"a": 0.005, "b": 0.60}
    elif args.layout == "si":
        fig = plt.figure(figsize=(W, 0.50 * W))
        boxes = {"a": (0.02, 0.0, 0.46, 0.92), "b": (0.52, 0.0, 0.46, 0.92)}
        titles = {"a": ball_title + ", meridian section through $H=0^\\circ$ and $180^\\circ$",
                  "b": "Sphere encoding (earlier formulation), same section"}
        panel_meridian_ball(fig.add_axes(boxes["a"]), args.L, args.mapping)
        panel_meridian_sphere(fig.add_axes(boxes["b"]), args.L)
        tops = {"a": 0.99, "b": 0.99}
        xs = {"a": 0.005, "b": 0.505}
    else:
        fig = plt.figure(figsize=(W, 0.92 * W))
        boxes = {"a": (0.00, 0.505, 0.50, 0.47), "b": (0.52, 0.515, 0.46, 0.45),
                 "c": (0.02, 0.01, 0.46, 0.45), "d": (0.52, 0.01, 0.46, 0.45)}
        titles = {"a": ball_title, "b": "Equatorial section, $z=0$",
                  "c": "Meridian section through $H=0^\\circ$ and $180^\\circ$",
                  "d": "Sphere encoding (earlier formulation)"}
        panel_3d(fig.add_axes(boxes["a"], projection="3d"), args.L, args.mapping, args.elev, args.azim)
        panel_equator(fig.add_axes(boxes["b"]), args.L, args.mapping)
        panel_meridian_ball(fig.add_axes(boxes["c"]), args.L, args.mapping)
        panel_meridian_sphere(fig.add_axes(boxes["d"]), args.L)
        tops = {"a": 0.995, "b": 0.995, "c": 0.490, "d": 0.490}
        xs = {k: boxes[k][0] + 0.005 for k in boxes}
    for k in boxes:
        fig.text(xs[k], tops[k], k, fontsize=FS_LABEL, fontweight="bold", ha="left", va="top")
        fig.text(xs[k] + 0.027, tops[k] - 0.004, titles[k], fontsize=FS, ha="left", va="top")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    for ext in args.formats:
        fig.savefig(f"{args.out}.{ext}", dpi=args.dpi, facecolor="white")
    w, h = fig.get_size_inches() / MM
    print(f"saved {args.out}.{{{','.join(args.formats)}}}: {w:.0f} x {h:.0f} mm, mapping = {args.mapping}, L = {args.L}")


if __name__ == "__main__":
    main()
