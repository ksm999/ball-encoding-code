#!/usr/bin/env python3
"""make_fig_circuit.py -- Qiskit drawings of the ball-encoding circuit (Eq. (6)) for the manuscript.

  python make_fig_circuit.py prep --hue --out figs/fig1c_qiskit            # Fig. 1c: preparation, hue gate, B_m
  python make_fig_circuit.py readout --out figs/figS_readout               # SI: the X, Y and Z readout settings
  python make_fig_circuit.py example --rgb 200 80 40 --L 256 --out figs/figS_example   # SI: one color, numbers
  common options: --width-mm 140 --font-pt 7 --formats pdf png svg --dpi 600

Figures are saved at their final printed width (--width-mm) with gate text at --font-pt, so include them
with \\includegraphics{figs/fig1c_qiskit.pdf} and no width option. Every run first checks the circuit builder
used for the drawing: the reduced state of d equals rho_c, each setting returns +1 with probability
(1 + r_m)/2, and R_z(k pi/3) maps rho_c to the hue-shifted codeword.
Requires qiskit >= 2.0, matplotlib and pylatexenc (pip install qiskit matplotlib pylatexenc).
"""
import argparse
import os
from fractions import Fraction

import matplotlib
matplotlib.use("Agg")                                   # no display needed on the server
import matplotlib.pyplot as plt
import numpy as np
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
from qiskit.circuit import Gate, Parameter
from qiskit.circuit.library import RZGate
from matplotlib.transforms import Bbox
from qiskit.quantum_info import DensityMatrix, Statevector, partial_trace

MM = 1 / 25.4
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "TeX Gyre Termes", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",                         # Times-like math, close to the manuscript
    "pdf.fonttype": 42, "ps.fonttype": 42,              # embed TrueType fonts (no Type 3)
})
STYLE = {"name": "bw", "creglinecolor": "#000000",
         "displaytext": {"h": "$H$", "sdg": "$S^\\dagger$"},
         "displaycolor": {"measure": ["#FFFFFF", "#000000"], "hue": ["#E6E6E6", "#000000"]}}
LATEX = {"two_alpha": r"2\alpha_c", "theta": r"\theta_c", "phi": r"\varphi_c", "hue": r"k\pi/3"}
SIGMA = (np.array([[0, 1], [1, 0]], complex), np.array([[0, -1j], [1j, 0]], complex),
         np.array([[1, 0], [0, -1]], complex))


# ---------------------------------------------------------------- ball encoding, Eqs. (1) and (5)
def hue_index(r, g, b):
    """Six-sector hue index j of Eq. (5), H = j pi / (3D); returns (j, D)."""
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
    mx, mn = (ell + D) // 2, (ell - D) // 2
    if D == 0:
        return (mx, mx, mx)
    s, k = divmod(j % (6 * D), D)
    return [(mx, mn + k, mn), (mx - k, mx, mn), (mn, mx, mn + k),
            (mn, mx - k, mx), (mn + k, mn, mx), (mx, mn, mx - k)][s]


def ball_vector(rgb, L):
    r, g, b = (int(v) for v in rgb)
    N, mx, mn = L - 1, max(r, g, b), min(r, g, b)
    ell, D = mx + mn, mx - mn
    m = min(ell, 2 * N - ell)
    S = D / m if m > 0 else 0.0
    z = 1.0 - ell / N
    j, _ = hue_index(r, g, b)
    H = j * np.pi / (3 * D) if D > 0 else 0.0
    rho = S * np.sqrt(max(0.0, 1.0 - z * z))
    return np.array([rho * np.cos(H), rho * np.sin(H), z])


def angles(rc):
    """(2 alpha_c, theta_c, phi_c) of Eq. (6)."""
    n = float(np.linalg.norm(rc))
    two_alpha = float(np.arccos(np.clip(n, 0.0, 1.0)))
    if n < 1e-15:
        return two_alpha, 0.0, 0.0
    return two_alpha, float(np.arccos(np.clip(rc[2] / n, -1, 1))), float(np.arctan2(rc[1], rc[0]))


# ---------------------------------------------------------------- the circuit (one builder for drawing and checks)
def build(two_alpha, theta, phi, hue=None, setting=None, measure=True):
    """Eq. (6) on (d, a), optional R_z(k pi/3) on d, readout setting 'X', 'Y', 'Z' or 'B' (symbolic B_m)."""
    d, a = QuantumRegister(1, "d"), QuantumRegister(1, "a")
    qc = QuantumCircuit(d, a)
    qc.ry(two_alpha, a[0])
    qc.cx(a[0], d[0])
    qc.ry(theta, d[0])
    qc.rz(phi, d[0])
    if hue is not None:
        qc.append(RZGate(hue, label="hue"), [d[0]])
    if setting == "X":
        qc.h(d[0])
    elif setting == "Y":
        qc.sdg(d[0])
        qc.h(d[0])
    elif setting == "B":
        qc.append(Gate("bm", 1, [], label="$B_m$"), [d[0]])
    if measure and setting is not None:
        qc.add_register(ClassicalRegister(1, "m"))
        qc.measure(d[0], qc.clbits[0])
    return qc


def fmt_angle(x):
    """LaTeX for an angle: a Parameter by name, a simple multiple of pi as a fraction, else 3 decimals."""
    if isinstance(x, Parameter):
        return LATEX.get(x.name, x.name)
    f = Fraction(float(x) / np.pi).limit_denominator(24)
    if abs(float(f) * np.pi - float(x)) < 1e-9 and f != 0:
        num = {1: "", -1: "-"}.get(f.numerator, str(f.numerator))
        return rf"{num}\pi" + (f"/{f.denominator}" if f.denominator != 1 else "")
    return f"{float(x):.3f}"


def printable(qc, prep_box=None):
    """The same circuit with one-line gate labels, R_y(theta_c) in place of R_Y over theta_c.
    prep_box: draw only wire d and replace the preparation (Eq. (6) and the trace over a) by one box."""
    if prep_box is None:
        out = QuantumCircuit(*qc.qregs, *qc.cregs)
        qmap = dict(zip(qc.qubits, out.qubits))
    else:
        out = QuantumCircuit(QuantumRegister(1, "d"), *qc.cregs)
        out.append(Gate("prep", 1, [], label=prep_box), [out.qubits[0]])
        qmap = {qc.qubits[0]: out.qubits[0]}
    cmap = dict(zip(qc.clbits, out.clbits))
    for inst in qc.data:
        op = inst.operation
        hue = getattr(op, "label", None) == "hue"
        if prep_box is not None and (op.name == "cx" or (op.name in ("ry", "rz") and not hue)):
            continue
        qargs = [qmap[q] for q in inst.qubits]
        if op.name in ("ry", "rz"):
            name = "hue" if hue else op.name
            out.append(Gate(name, 1, [], label=rf"$R_{op.name[1]}({fmt_angle(op.params[0])})$"), qargs)
        else:
            out.append(op, qargs, [cmap[c] for c in inst.clbits])
    return out


# ---------------------------------------------------------------- checks
def rho_of(rc):
    return 0.5 * (np.eye(2) + sum(x * s for x, s in zip(rc, SIGMA)))


def tdist(a, b):
    return 0.5 * float(np.abs(np.linalg.eigvalsh(a - b)).sum())


def check(n=60, seed=0):
    rng = np.random.default_rng(seed)
    td = pm = hu = 0.0
    for L in (64, 128, 256):
        cols = rng.integers(0, L, size=(n, 3))
        cols[:4] = [(0, 0, 0), (L - 1,) * 3, ((L - 1) // 2,) * 3, (L - 1, 0, 0)]
        for c in cols:
            rc = ball_vector(c, L)
            ang = angles(rc)
            td = max(td, tdist(partial_trace(DensityMatrix(build(*ang, measure=False)), [1]).data, rho_of(rc)))
            for m, s in enumerate("XYZ"):
                p0 = Statevector(build(*ang, setting=s, measure=False)).probabilities([0])[0]
                pm = max(pm, abs(p0 - 0.5 * (1 + rc[m])))
            j, D = hue_index(*map(int, c))
            for k in (1, 2):
                cp = color_from_index(int(max(c)) + int(min(c)), D, j + k * D)
                rot = partial_trace(DensityMatrix(build(*ang, hue=k * np.pi / 3, measure=False)), [1]).data
                hu = max(hu, tdist(rot, rho_of(ball_vector(cp, L))))
    print(f"check ({3 * n} codewords): rho_d vs rho_c {td:.1e} | P(+1) vs (1+r_m)/2 {pm:.1e} | "
          f"R_z(k pi/3) vs hue-shifted codeword {hu:.1e}")


# ---------------------------------------------------------------- drawing at final size
def open_cnot_target():
    """Textbook CNOT target (open circle with a plus) in place of Qiskit's filled disc; skipped if unavailable."""
    try:
        from qiskit.visualization.circuit import matplotlib as qmpl
        drawer, HIG = qmpl.MatplotlibDrawer, qmpl.HIG
        z0, z1, orig = qmpl.PORDER_GATE, qmpl.PORDER_GATE_PLUS, qmpl.MatplotlibDrawer._x_tgt_qubit
    except (ImportError, AttributeError):
        return

    def target(self, xy, glob_data, ec=None, ac=None):
        try:
            x, y, r, lw = xy[0], xy[1], HIG * 0.35, self._lwidth2
            self._ax.add_patch(glob_data["patches_mod"].Circle(xy=(x, y), radius=r, fc="#FFFFFF",
                                                               ec="#000000", linewidth=lw, zorder=z0))
            self._ax.plot([x, x], [y - r, y + r], color="#000000", linewidth=lw, zorder=z1)
            self._ax.plot([x - r, x + r], [y, y], color="#000000", linewidth=lw, zorder=z1)
        except Exception:
            orig(self, xy, glob_data, ec=ec, ac=ac)
    drawer._x_tgt_qubit = target


def strip_background(fig):
    """Hide Qiskit's full-size background rectangle so that tight bounding boxes follow the drawing."""
    r = fig.canvas.get_renderer()
    for ax in fig.axes:
        ax.patch.set_visible(False)
        aw = ax.get_window_extent(r).width
        for p in ax.patches:
            if p.get_window_extent(r).width > 0.95 * aw:
                p.set_visible(False)


def content_bbox(fig, pad_mm=0.4):
    """Bounding box (inches) of the drawn artists; matplotlib's tight box always keeps the whole axes."""
    r = fig.canvas.get_renderer()
    boxes = [t.get_window_extent(r) for t in fig.texts if t.get_text()]
    for ax in fig.axes:
        for a in (*ax.texts, *ax.lines, *ax.patches, *ax.collections):
            if not a.get_visible() or (hasattr(a, "get_text") and not a.get_text()):
                continue
            b = a.get_window_extent(r)
            if b.width > 0 or b.height > 0:
                boxes.append(b)
    bb = Bbox.union(boxes).transformed(fig.dpi_scale_trans.inverted())
    p = pad_mm * MM
    return Bbox.from_extents(bb.x0 - p, bb.y0 - p, bb.x1 + p, bb.y1 + p)


def style_for(scale, font_pt):
    st = dict(STYLE)
    st["fontsize"], st["subfontsize"] = font_pt / scale, 0.8 * font_pt / scale
    return st


def kw_for(scale, font_pt):
    return dict(output="mpl", style=style_for(scale, font_pt), scale=scale, fold=-1,
                initial_state=True, cregbundle=False)


def natural_width(qc, font_pt):
    fig = qc.draw(**kw_for(1.0, font_pt))
    w = fig.get_size_inches()[0]
    plt.close(fig)
    return w


def save(fig, out, formats, dpi):
    strip_background(fig)
    bb = content_bbox(fig)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    for ext in formats:
        fig.savefig(f"{out}.{ext}", bbox_inches=bb, dpi=dpi, facecolor="white")
    print(f"saved {out}.{{{','.join(formats)}}}: {bb.width / MM:.0f} x {bb.height / MM:.0f} mm")
    plt.close(fig)


def reference_scale(args):
    """Scale at which the widest circuit (Fig. 1c with the hue gate) is --width-mm wide.
    All figures use it, so gate boxes and text have the same printed size in every figure."""
    p = {k: Parameter(k) for k in ("two_alpha", "theta", "phi", "hue")}
    widest = printable(build(p["two_alpha"], p["theta"], p["phi"], hue=p["hue"], setting="B"))
    scale = args.width_mm * MM / natural_width(widest, args.font_pt)
    for _ in range(3):                                     # text does not scale with the boxes: iterate
        fig = widest.draw(**kw_for(scale, args.font_pt))
        strip_background(fig)
        scale *= args.width_mm * MM / content_bbox(fig).width
        plt.close(fig)
    return scale


def draw_single(qc, scale, args):
    save(qc.draw(**kw_for(scale, args.font_pt)), args.out, args.formats, args.dpi)


def text_width(text, fontsize):
    fig = plt.figure()
    t = fig.text(0, 0, text, fontsize=fontsize)
    w = t.get_window_extent(fig.canvas.get_renderer()).width / fig.dpi
    plt.close(fig)
    return w


def draw_rows(rows, notes, scale, args, gap_mm=4.0):
    """Readout rows stacked at the common scale with their visible content gap_mm apart,
    each with its formula to the right of wire d."""
    kw = kw_for(scale, args.font_pt)
    info = []                                   # standalone size, axes box and visible content of each row
    for qc in rows:
        f = qc.draw(**kw)
        strip_background(f)                     # measure the drawn artists only
        info.append((f.get_size_inches(), f.axes[0].get_position().bounds, content_bbox(f, pad_mm=0)))
        plt.close(f)
    gap = gap_mm * MM
    content_w = max(bb.width for _, _, bb in info)
    W = content_w + 3 * MM + max(text_width(n, args.font_pt) for n in notes)
    H = sum(bb.height for _, _, bb in info) + gap * (len(rows) - 1)
    fig = plt.figure(figsize=(W, H))
    top = H
    for ((w, h), (px, py, pw, ph), bb), qc, note in zip(info, rows, notes):
        ox, oy = -bb.x0, top - bb.y1             # place the row so its content starts at x = 0
        ax = fig.add_axes([(ox + px * w) / W, (oy + py * h) / H, pw * w / W, ph * h / H])
        qc.draw(ax=ax, **kw)
        yd = fig.transFigure.inverted().transform(ax.transData.transform((0, 0)))[1]   # height of wire d
        fig.text((content_w + 3 * MM) / W, yd, note, fontsize=args.font_pt, va="center", ha="left")
        top = oy + bb.y0 - gap
    save(fig, args.out, args.formats, args.dpi)


# ---------------------------------------------------------------- commands
def cmd_prep(args):
    p = {k: Parameter(k) for k in ("two_alpha", "theta", "phi", "hue")}
    qc = build(p["two_alpha"], p["theta"], p["phi"], hue=p["hue"] if args.hue else None, setting="B")
    draw_single(printable(qc), reference_scale(args), args)


def cmd_readout(args):
    p = {k: Parameter(k) for k in ("two_alpha", "theta", "phi")}
    rows = [printable(build(p["two_alpha"], p["theta"], p["phi"], setting=s), prep_box=r"$\rho_c$") for s in "XYZ"]
    notes = [rf"{s} setting:  $P(+1) = (1+{c}_c)/2$" for s, c in zip("XYZ", "xyz")]
    draw_rows(rows, notes, reference_scale(args), args)


def cmd_example(args):
    rc = ball_vector(args.rgb, args.L)
    ang = angles(rc)
    print(f"c = {tuple(args.rgb)}, L = {args.L}: r_c = {np.round(rc, 4)}, |r_c| = {np.linalg.norm(rc):.4f}")
    print("2alpha_c, theta_c, phi_c = " + ", ".join(f"{v:.4f}" for v in ang) + " rad")
    scale, base = reference_scale(args), args.out
    args.out = base + "_full"
    draw_single(printable(build(*ang, setting="B")), scale, args)
    rows = [printable(build(*ang, setting=s), prep_box=r"$\rho_c$") for s in "XYZ"]
    notes = [rf"{s} setting:  $P(+1) = (1+{c}_c)/2 = {(1 + rc[i]) / 2:.3f}$" for i, (s, c) in enumerate(zip("XYZ", "xyz"))]
    args.out = base + "_readout"
    draw_rows(rows, notes, scale, args)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, default_out in (("prep", "figs/fig1c_qiskit"), ("readout", "figs/figS_readout"),
                              ("example", "figs/figS_example")):
        s = sub.add_parser(name)
        s.add_argument("--out", default=default_out, help="output path without extension")
        s.add_argument("--width-mm", type=float, default=140.0, help="printed width (single 88, double 180)")
        s.add_argument("--font-pt", type=float, default=7.0, help="gate text size at the printed width")
        s.add_argument("--formats", nargs="+", default=["pdf", "png"], choices=["pdf", "png", "svg", "eps"])
        s.add_argument("--dpi", type=int, default=600, help="for png")
        s.add_argument("--qiskit-target", action="store_true", help="keep Qiskit's filled CNOT target")
        if name == "prep":
            s.add_argument("--hue", action="store_true", help="add the optional R_z(k pi/3) hue gate")
        if name == "example":
            s.add_argument("--rgb", type=int, nargs=3, required=True, help="quantized color in 0..L-1")
            s.add_argument("--L", type=int, default=256)
    args = ap.parse_args()
    if not args.qiskit_target:
        open_cnot_target()
    check()
    {"prep": cmd_prep, "readout": cmd_readout, "example": cmd_example}[args.cmd](args)


if __name__ == "__main__":
    main()
