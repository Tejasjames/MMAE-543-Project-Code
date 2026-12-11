"""Looping top-view clips for the two "The idea" slides.

Writes slides/anim_normal.mp4, slides/anim_drift.mp4 and a mid-arc poster PNG for each.
1920 x 1080, H.264, 60 fps, no audio. Run from the repo root:  python slides/make_idea_animations.py
Needs ffmpeg on the path.
"""
import math, os, subprocess, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle
from matplotlib.collections import PolyCollection
from matplotlib.transforms import Affine2D

HERE = os.path.dirname(os.path.abspath(__file__))
INK, MUTED, LIGHT, LINE, ANN, GOOD, MARK = "#1A1D23", "#5B6472", "#F1F3F6", "#C9CED6", "#8E5BD6", "#2E9E5B", "#3A3F47"
FAM = "Carlito" if any(f.name == "Carlito" for f in font_manager.fontManager.ttflist) else "DejaVu Sans"

W, H, FPS, DPI = 1920, 1080, 60, 100
R, V_REAL, SLOW = 12.0, 7.8, 0.75         # path radius (m), real speed (m/s), playback speed factor
V = V_REAL * SLOW
A, B, TRACK = 1.35, 1.15, 1.5              # P1 geometry (m)
BETA, DELTA_DRIFT = 23.0, -13.8            # drift angle, countersteer (deg, negative = out of the left turn)
DELTA_NORMAL = math.degrees(math.atan((A + B) / R))   # geometric steer into the turn
# Frame: the arc enters at the bottom right corner, tops out at mid height, leaves at the bottom left corner.
PXM = (960 ** 2 + 540 ** 2) / (2 * 540) / R            # pixels per metre
XH, YH = W / 2 / PXM, H / 2 / PXM
TH0, TH1 = math.radians(15), math.radians(165)         # car fully off-frame at both ends
T_EMPTY = 0.6
T_RUN = R * (TH1 - TH0) / V
NFR = int(round((T_RUN + 2 * T_EMPTY) * FPS))
PT = lambda slide_pt: slide_pt * 2 * 72 / DPI           # slide points -> matplotlib points (1920 px = 13.333 in)
FADE = 0.7                                              # tire-mark life (s)


def car_state(t, drift):
    th = TH0 + V * (t - T_EMPTY) / R
    pos = np.array([R * math.cos(th), R * math.sin(th)])
    vdir = th + math.pi / 2
    psi = vdir + (math.radians(BETA) if drift else 0.0)
    return th, pos, vdir, psi


def unit(a): return np.array([math.cos(a), math.sin(a)])


def draw_car(ax, pos, psi, steer_deg):
    arts = []
    base = Affine2D().rotate(psi).translate(*pos) + ax.transData
    L, Wd = A + B + 0.55, TRACK - 0.25
    body = FancyBboxPatch(((A - B) / 2 - L / 2, -Wd / 2), L, Wd, boxstyle="round,pad=0,rounding_size=0.2", fc=LIGHT, ec=MUTED, lw=PT(2.25), transform=base, zorder=5)
    arts.append(ax.add_patch(body))
    ww, wh = 0.42 * 1.6, 0.16 * 1.5
    for df, dl, st in ((-B, TRACK / 2, 0), (-B, -TRACK / 2, 0), (A, TRACK / 2, steer_deg), (A, -TRACK / 2, steer_deg)):
        tr = Affine2D().rotate_deg(st).translate(df, dl) + base
        arts.append(ax.add_patch(FancyBboxPatch((-ww / 2, -wh / 2), ww, wh, boxstyle="round,pad=0,rounding_size=0.07", fc=INK, ec=INK, lw=0, transform=tr, zorder=6)))
    arts.append(ax.add_patch(Circle(pos, 0.145, fc=ANN, ec=ANN, zorder=8)))
    return arts


def arrow(ax, p0, p1, color, lw, z=7):
    return ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=PT(3.5) * 4.5, color=color, lw=PT(lw), shrinkA=0, shrinkB=0, zorder=z, capstyle="butt"))


def render(name, drift):
    fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI); fig.patch.set_facecolor("white")
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(-XH, XH); ax.set_ylim(R - YH, R + YH); ax.set_aspect("equal"); ax.axis("off")
    q = np.linspace(0, 2 * math.pi, 721)
    ax.plot(R * np.cos(q), R * np.sin(q), color=LINE, lw=PT(3), dashes=(4, 3), zorder=1)
    ax.plot([0, 0], [R, R - 2 * YH], color=MUTED, lw=PT(2.5), dashes=(4, 3), zorder=1)          # radius, toward the turn centre (below the frame)
    ax.text(0.4, R - 3.0, "R", color=INK, fontsize=PT(26), fontweight="bold", family=FAM, ha="left", va="center", zorder=3)
    out = os.path.join(HERE, f"anim_{name}.mp4")
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
                           "-an", "-c:v", "libx264", "-profile:v", "high", "-pix_fmt", "yuv420p", "-crf", "17", "-movflags", "+faststart", out], stdin=subprocess.PIPE)
    hist = []                                            # (time, rear-left point, rear-right point)
    poster_k = 0                                         # poster = empty track; first = None
    for k in range(NFR):
        t = k / FPS; arts = []
        th, pos, vdir, psi = car_state(t, drift)
        on = TH0 <= th <= TH1
        if drift and on:
            f, l = unit(psi), unit(psi + math.pi / 2)
            hist.append((t, pos - B * f + TRACK / 2 * l, pos - B * f - TRACK / 2 * l))
        if drift:
            hist = [h for h in hist if t - h[0] < FADE]
            quads, cols = [], []
            for side in (1, 2):
                for h0, h1 in zip(hist[:-1], hist[1:]):
                    p0, p1 = h0[side], h1[side]; d = p1 - p0; n = np.array([-d[1], d[0]]) / (np.linalg.norm(d) + 1e-12) * 0.11
                    quads.append([p0 + n, p1 + n, p1 - n, p0 - n])
                    cols.append((0.227, 0.247, 0.278, 0.5 * max(0.0, 1 - (t - h1[0]) / FADE)))
            if quads:
                arts.append(ax.add_collection(PolyCollection(quads, facecolors=cols, edgecolors="none", zorder=2)))
        if on:
            f, l, v, rad = unit(psi), unit(psi + math.pi / 2), unit(vdir), unit(th)
            arts += draw_car(ax, pos, psi, DELTA_DRIFT if drift else DELTA_NORMAL)
            tip = pos + 3.3 * v
            arts.append(arrow(ax, pos, tip, INK, 3.5))
            arts.append(ax.text(*(tip + 0.75 * rad), "velocity", color=INK, fontsize=PT(22), fontweight="bold", family=FAM, ha="center", va="center", zorder=9))
            if drift:
                nose = pos + 3.5 * f
                arts += ax.plot([pos[0], nose[0]], [pos[1], nose[1]], color=ANN, lw=PT(2), dashes=(3, 2.5), zorder=7)
                aa = np.linspace(vdir, psi, 24)
                arts += ax.plot(pos[0] + 2.5 * np.cos(aa), pos[1] + 2.5 * np.sin(aa), color=ANN, lw=PT(3.5), zorder=7, solid_capstyle="round")
                arts.append(ax.text(*(pos + 3.7 * f + 0.8 * l), "drift angle", color=ANN, fontsize=PT(22), fontweight="bold", family=FAM, ha="center", va="center", zorder=9))
        fig.canvas.draw(); buf = bytes(fig.canvas.buffer_rgba())
        if k == 0: first = buf
        if k == poster_k: fig.savefig(os.path.join(HERE, f"anim_{name}_poster.png"), dpi=DPI, facecolor="white")
        ff.stdin.write(buf)
        for a_ in arts: a_.remove()
    ff.stdin.close(); ff.wait()
    assert buf == first, "first and last frames differ: loop would jump"
    plt.close(fig)
    print(f"wrote {out}: {NFR} frames, {NFR / FPS:.2f} s, first frame == last frame")


if __name__ == "__main__":
    which = sys.argv[1:] or ["normal", "drift"]
    for nm in which:
        render(nm, nm == "drift")
