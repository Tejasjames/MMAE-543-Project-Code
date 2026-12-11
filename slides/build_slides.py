"""Builds the presentation (PowerPoint, 16:9, white theme, Morph on every slide) with python-pptx.

    python slides/make_slide_figures.py                 # plots, from results/ and tables/
    python slides/build_slides.py [out.pptx] [title screenshot .png] [viewer recording .mp4] [recording poster .png]

Every number on the slides is read here from gains.json, design_center.json, tables/*.csv, results/*.json and
logs/step0_stanford_output.txt. Diagrams are native shapes. A shape whose name starts with "!!" and appears on two
consecutive slides is moved by the Morph transition. python-pptx has no Morph API, so the transition XML is
inserted directly (fade is the fallback for viewers without Morph)."""
import csv, json, math, os, re, sys
import numpy as np
from lxml import etree
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.dml import MSO_LINE
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches, Pt

sys.path.insert(0, os.getcwd())
from drift.model import P1

OUT = sys.argv[1] if len(sys.argv) > 1 else "slides/drift_control_slides.pptx"
TITLE_IMG = sys.argv[2] if len(sys.argv) > 2 else "slides/img/title_chase.png"
VIDEO = sys.argv[3] if len(sys.argv) > 3 else "slides/img/viewer_preset5.mp4"
POSTER = sys.argv[4] if len(sys.argv) > 4 else "slides/img/viewer_preset5_poster.png"
FIG = "slides/fig"

# ---- data ---------------------------------------------------------------------------------------------------
dc = json.load(open("design_center.json")); g = json.load(open("gains.json"))
ROA = json.load(open("results/roa.json")); ES = json.load(open("results/eig_sweep.json"))
ST = json.load(open("results/stanford_true_state.json")); VD = json.load(open("viewer_data.json"))
CMP = {r["metric"]: r for r in csv.DictReader(open("tables/comparison.csv"))}
WTS = list(csv.DictReader(open("tables/lqi_weights.csv")))
VAR = {r["controller"]: r for r in csv.DictReader(open("tables/lqi_variants_angle_step.csv"))}
C3 = ["LQI", "Stanford", "PID"]
m3 = lambda key: [CMP[key][c] for c in C3]
MINUS = "−"
num = lambda v, nd=2: f"{v:.{nd}f}".replace("-", MINUS)
txtnum = lambda s: str(s).replace("-", MINUS)

A, Bm = np.array(dc["A"]), np.array(dc["B"]); Cm = np.array(dc["C_m"])
rank_c = int(np.linalg.matrix_rank(np.hstack([Bm, A @ Bm, A @ A @ Bm])))
rank_o = int(np.linalg.matrix_rank(np.vstack([Cm, Cm @ A, Cm @ A @ A])))
eigA = sorted(dc["eig_A"])                                       # -10.76, +0.19, +2.32
w_main = g["weights"][g["chosen"]["lqi"]]
cl = sorted(w_main["eig"], key=lambda e: (e[0], e[1]))           # closed-loop poles of A_a + B_a [L_I L]
slow_identity = max(e[0] for e in g["weights"]["identity"]["eig"])
obs_poles = g["observer"]["main_fast_d"]["poles"]; obs_slow = g["observer"]["main_slow_d"]["poles"]
stan_txt = open("logs/step0_stanford_output.txt").read()
st_beta, st_r, st_F = [float(x) for x in re.search(r"beta deg \(atan\) (\S+)\s+r (\S+)\s+FxR (\S+)", stan_txt).groups()]
delta_eq = math.degrees(dc["u_eq"][0]); beta_eq = 23.0
roa_n = {c: int(np.sum(ROA["grid"][c])) for c in C3}; roa_tot = int(np.size(ROA["grid"]["LQI"]))
roa_true = int(np.sum(ST["roa_true"]))
Z = np.array(ES["lqi"], float); inside = np.array(ES["allowed"], float) == 1
sweep_best, sweep_worst = float(np.nanmin(Z[inside])), float(np.nanmax(Z[inside]))
muFzR = P1["mu"] * P1["m"] * P1["g"] * P1["a"] / (P1["a"] + P1["b"])


def est_rms(name):
    o = np.load(f"results/obs_{name}_noise__LQI.npz"); k = o["t"] > 5.0          # steady state, after the initial transient
    return round(float(np.sqrt(np.mean((o["beta_deg"][k] - o["betahat_deg"][k]) ** 2))) + 1e-9, 3)


# ---- theme --------------------------------------------------------------------------------------------------
rgb = lambda h: RGBColor.from_string(h)
INK, MUTED, LIGHT, LINE, WHITE = "1A1D23", "5B6472", "F1F3F6", "C9CED6", "FFFFFF"
LQI, STAN, PID, ANN, GOOD, BAD, RHP = "F25C1F", "0E9AD0", "DC9A00", "8E5BD6", "2E9E5B", "D64545", "FBE3E0"
CC = {"LQI": LQI, "Stanford": STAN, "PID": PID}
FONT = "Calibri"; MINPT = 18

prs = Presentation(); prs.slide_width = Inches(13.333); prs.slide_height = Inches(7.5)
prs._element.sldSz.attrib.pop("type", None)          # the default template says screen4x3; the deck is 16:9
BLANK = prs.slide_layouts[6]
MORPH = ('<mc:AlternateContent xmlns:mc="http://schemas.openxmlformats.org/markup-compatibility/2006" '
         'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">'
         '<mc:Choice xmlns:p159="http://schemas.microsoft.com/office/powerpoint/2015/09/main" Requires="p159">'
         '<p:transition xmlns:p14="http://schemas.microsoft.com/office/powerpoint/2010/main" spd="slow" p14:dur="1500">'
         '<p159:morph option="byObject"/></p:transition></mc:Choice>'
         '<mc:Fallback><p:transition spd="med"><p:fade/></p:transition></mc:Fallback></mc:AlternateContent>')
FADE = '<p:transition xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" spd="med"><p:fade/></p:transition>'
MORPH_SLIDES = []                       # (slide number, what moves) for the hand-off note


def runs(par, s, size, color, bold=False, italic=False):
    """Adds text to a paragraph; "_{x}" is a subscript, "^{x}" a superscript."""
    for part in re.split(r"([_^]\{[^}]*\})", s):
        if not part:
            continue
        r = par.add_run(); base = None
        if part[:2] in ("_{", "^{"):
            base = "-25000" if part[0] == "_" else "30000"; part = part[2:-1]
        r.text = part; f = r.font; f.name = FONT; f.size = Pt(max(size, MINPT)); f.bold = bold; f.italic = italic
        f.color.rgb = rgb(color)
        if base:
            r._r.get_or_add_rPr().set("baseline", base)


def fill_text(tf, s, size, color, bold=False, align="l", anchor="t", italic=False):
    tf.word_wrap = True; tf.margin_left = tf.margin_right = Inches(0.05); tf.margin_top = tf.margin_bottom = Inches(0.02)
    tf.vertical_anchor = {"t": MSO_ANCHOR.TOP, "m": MSO_ANCHOR.MIDDLE, "b": MSO_ANCHOR.BOTTOM}[anchor]
    lines = s if isinstance(s, list) else [s]
    for i, ln in enumerate(lines):
        par = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        par.alignment = {"l": PP_ALIGN.LEFT, "c": PP_ALIGN.CENTER, "r": PP_ALIGN.RIGHT}[align]
        runs(par, ln, size, color, bold, italic)


def text(s, t, x, y, w, h, size=18, color=INK, bold=False, align="l", anchor="t", name=None, italic=False):
    sh = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    fill_text(sh.text_frame, t, size, color, bold, align, anchor, italic)
    if name: sh.name = name
    return sh


def box(s, t, x, y, w, h, fill=LIGHT, line=None, color=INK, size=18, bold=False, name=None, shape=MSO_SHAPE.ROUNDED_RECTANGLE, lw=1.75, radius=0.18, rot=0):
    sh = s.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        sh.adjustments[0] = radius
    if fill: sh.fill.solid(); sh.fill.fore_color.rgb = rgb(fill)
    else: sh.fill.background()
    if line: sh.line.color.rgb = rgb(line); sh.line.width = Pt(lw)
    else: sh.line.fill.background()
    sh.shadow.inherit = False; sh.rotation = rot
    if t is not None and t != "":
        fill_text(sh.text_frame, t, size, color, bold, "c", "m")
    if name: sh.name = name
    return sh


def line(s, x1, y1, x2, y2, color=MUTED, w=2.25, arrow=False, dash=False, name=None):
    c = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.color.rgb = rgb(color); c.line.width = Pt(w)
    if dash: c.line.dash_style = MSO_LINE.DASH
    if arrow:
        ln = c.line._get_or_add_ln()
        ln.append(etree.fromstring('<a:tailEnd xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" type="triangle" w="med" len="med"/>'))
    if name: c.name = name
    return c


def poly(s, pts, color=INK, w=2.5, name=None, dash=False):
    fb = s.shapes.build_freeform(Inches(pts[0][0]), Inches(pts[0][1]), scale=1.0)
    fb.add_line_segments([(Inches(px), Inches(py)) for px, py in pts[1:]], close=False)
    sh = fb.convert_to_shape(); sh.fill.background(); sh.line.color.rgb = rgb(color); sh.line.width = Pt(w)
    sh.shadow.inherit = False
    if dash: sh.line.dash_style = MSO_LINE.DASH
    if name: sh.name = name
    return sh


def arrow_ends(sh, head=False, tail=True):
    ln = sh.line._get_or_add_ln()
    for tag, on in (("headEnd", head), ("tailEnd", tail)):
        if on: ln.append(etree.fromstring(f'<a:{tag} xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" type="triangle" w="med" len="med"/>'))
    return sh


def loop_video(s, path, poster):
    """Full-slide video that starts with the slide and loops until the next slide (PowerPoint: Start Automatically + Loop until Stopped)."""
    mv = s.shapes.add_movie(path, 0, 0, prs.slide_width, prs.slide_height, poster_frame_image=poster, mime_type="video/mp4")
    spid = mv.shape_id; P_ = "http://schemas.openxmlformats.org/presentationml/2006/main"
    old = s._element.find(f"{{{P_}}}timing")
    new = etree.fromstring(f'''<p:timing xmlns:p="{P_}"><p:tnLst><p:par><p:cTn id="1" dur="indefinite" restart="never" nodeType="tmRoot"><p:childTnLst>
<p:seq concurrent="1" nextAc="seek"><p:cTn id="2" dur="indefinite" nodeType="mainSeq"><p:childTnLst>
<p:par><p:cTn id="3" fill="hold"><p:stCondLst><p:cond delay="indefinite"/><p:cond evt="onBegin" delay="0"><p:tn val="2"/></p:cond></p:stCondLst><p:childTnLst>
<p:par><p:cTn id="4" fill="hold"><p:stCondLst><p:cond delay="0"/></p:stCondLst><p:childTnLst>
<p:par><p:cTn id="5" presetID="1" presetClass="mediacall" presetSubtype="0" fill="hold" nodeType="afterEffect"><p:stCondLst><p:cond delay="0"/></p:stCondLst><p:childTnLst>
<p:cmd type="call" cmd="playFrom(0.0)"><p:cBhvr><p:cTn id="6" dur="1" fill="hold"/><p:tgtEl><p:spTgt spid="{spid}"/></p:tgtEl></p:cBhvr></p:cmd>
</p:childTnLst></p:cTn></p:par></p:childTnLst></p:cTn></p:par></p:childTnLst></p:cTn></p:par></p:childTnLst></p:cTn>
<p:prevCondLst><p:cond evt="onPrev" delay="0"><p:tgtEl><p:sldTgt/></p:tgtEl></p:cond></p:prevCondLst>
<p:nextCondLst><p:cond evt="onNext" delay="0"><p:tgtEl><p:sldTgt/></p:tgtEl></p:cond></p:nextCondLst></p:seq>
<p:video><p:cMediaNode vol="0" mute="1"><p:cTn id="7" repeatCount="indefinite" fill="hold" display="0"><p:stCondLst><p:cond delay="indefinite"/></p:stCondLst></p:cTn><p:tgtEl><p:spTgt spid="{spid}"/></p:tgtEl></p:cMediaNode></p:video>
</p:childTnLst></p:cTn></p:par></p:tnLst></p:timing>''')
    old.getparent().replace(old, new)
    mv.name = "ideaVideo"
    return mv


def pic(s, name, x, y, w=None, h=None, shape_name=None, path=None):
    p = s.shapes.add_picture(path or f"{FIG}/{name}.png", Inches(x), Inches(y), Inches(w) if w else None, Inches(h) if h else None)
    p.name = shape_name or name
    return p


def new_slide(title, notes, morph=None, fade=False):
    s = prs.slides.add_slide(BLANK)
    text(s, title, 0.6, 0.35, 10.0, 0.75, size=32, bold=True, anchor="m", name="!!title")
    s.notes_slide.notes_text_frame.text = notes
    el = etree.fromstring(FADE if fade else MORPH); tim = s._element.find("{http://schemas.openxmlformats.org/presentationml/2006/main}timing")
    if tim is not None: tim.addprevious(el)
    else: s._element.append(el)
    if morph: MORPH_SLIDES.append((len(prs.slides), morph))
    return s


def strip(s, x, y, label, items, lw=1.6):
    """Alternatives strip: label, then chips. state: chosen (filled), alt (outline), rejected (grey, struck look), future (dashed)."""
    text(s, label, x, y, lw, 0.55, size=18, color=MUTED, anchor="m")
    cx = x + lw
    for t, state, color, w in items:
        if state == "chosen":
            box(s, t, cx, y, w, 0.55, fill=color, color=WHITE, bold=True)
        elif state == "rejected":
            box(s, t, cx, y, w, 0.55, fill=None, line=LINE, color=BAD)
        elif state == "future":
            b = box(s, t, cx, y, w, 0.55, fill=None, line=LINE, color=MUTED); b.line.dash_style = MSO_LINE.DASH
        else:
            box(s, t, cx, y, w, 0.55, fill=None, line=LINE, color=MUTED)
        cx += w + 0.15
    return cx


def car(s, cx, cy, phi, steer, sc, merged=False, body_line=False):
    """Top view of the car. (cx, cy) = center of gravity, phi = heading in deg (math convention, y up), sc = in per m."""
    a, b, tr = P1["a"] * sc, P1["b"] * sc, 1.5 * sc
    f = (math.cos(math.radians(phi)), -math.sin(math.radians(phi))); l = (-math.sin(math.radians(phi)), -math.cos(math.radians(phi)))
    P = lambda df, dl: (cx + f[0] * df + l[0] * dl, cy + f[1] * df + l[1] * dl)
    ww, wh = 0.42 * sc * 1.6, 0.16 * sc * 1.5
    if body_line:
        bx, by = P((a - b) / 2, 0); box(s, "", bx - (a + b) / 2, by - 0.05, a + b, 0.1, fill=MUTED, name="!!body", rot=-phi, radius=0.5)
    else:
        L, W = a + b + 0.55 * sc, tr - 0.25 * sc
        bx, by = P((a - b) / 2, 0); box(s, "", bx - L / 2, by - W / 2, L, W, fill=LIGHT, line=MUTED, name="!!body", rot=-phi, lw=2.25)
    half = 0 if merged else tr / 2
    for nm, df, dl, st in (("RL", -b, half, 0), ("RR", -b, -half, 0), ("FL", a, half, steer), ("FR", a, -half, steer)):
        wx, wy = P(df, dl)
        box(s, "", wx - ww / 2, wy - wh / 2, ww, wh, fill=INK, name="!!wheel" + nm, rot=-(phi + st), radius=0.3)
    s_ = 0.26; box(s, "", cx - s_ / 2, cy - s_ / 2, s_, s_, fill=ANN, name="!!cg", shape=MSO_SHAPE.OVAL)
    return P, f


def arc(cx, cy, r, a0, a1, n=24):
    return [(cx + r * math.cos(math.radians(t)), cy - r * math.sin(math.radians(t))) for t in np.linspace(a0, a1, n)]


def polemap(s, x0, y0, sx, sy, re_min, re_max, half_h, poles, ms, ghosts=()):
    box(s, "", x0, y0 - half_h, re_max * sx, 2 * half_h, fill=RHP, name="!!rhp", shape=MSO_SHAPE.RECTANGLE)
    line(s, x0 + re_min * sx, y0, x0 + re_max * sx, y0, color=MUTED, w=2, name="!!reAxis")
    line(s, x0, y0 - half_h, x0, y0 + half_h, color=MUTED, w=2, name="!!imAxis")
    for re_, im_ in ghosts:
        box(s, "", x0 + re_ * sx - ms / 2, y0 - im_ * sy - ms / 2, ms, ms, fill=LINE, shape=MSO_SHAPE.MATH_MULTIPLY)
    for k, (re_, im_, col) in enumerate(poles):
        box(s, "", x0 + re_ * sx - ms / 2, y0 - im_ * sy - ms / 2, ms, ms, fill=col, shape=MSO_SHAPE.MATH_MULTIPLY, name=f"!!pole{k + 1}")


def table(s, x, y, colw, rows, rowh=0.62, head_colors=None, best=None, hi_row=None, size=18):
    """rows[0] is the header. best = {row index: [col indexes]} cells to highlight; hi_row = row to tint."""
    gt = s.shapes.add_table(len(rows), len(colw), Inches(x), Inches(y), Inches(sum(colw)), Inches(rowh * len(rows)))
    tblPr = gt._element.graphic.graphicData.tbl.tblPr
    tblPr.set("firstRow", "0"); tblPr.set("bandRow", "0")
    sid = tblPr.find("{http://schemas.openxmlformats.org/drawingml/2006/main}tableStyleId")
    if sid is not None: sid.text = "{5940675A-B579-460E-94D1-54222C63F5DA}"            # No Style, Table Grid
    t = gt.table
    for j, wd in enumerate(colw): t.columns[j].width = Inches(wd)
    for i, row in enumerate(rows):
        t.rows[i].height = Inches(rowh)
        for j, val in enumerate(row):
            c = t.cell(i, j); c.fill.solid(); c.fill.fore_color.rgb = rgb(LIGHT if (i == 0 or i == hi_row) else WHITE)
            c.vertical_anchor = MSO_ANCHOR.MIDDLE; c.margin_left = c.margin_right = Inches(0.12)
            col, bold = INK, i == 0
            if i == 0 and head_colors and head_colors[j]: col = head_colors[j]
            if best and j in best.get(i, []): col, bold = (head_colors[j] if head_colors and head_colors[j] else GOOD), True
            elif best and i in best and j > 0: col = MUTED
            par = c.text_frame.paragraphs[0]; par.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
            if isinstance(val, tuple):
                runs(par, val[0] + "  ", size, col, bold); runs(par, val[1], 18, MUTED)
            else:
                runs(par, str(val), size, col, bold)
    return gt


# =============================================================================================================
# v5 order: title, 8 main slides (idea, model, controllers, setup, analysis, design, observer, results),
# live demo, backup. "!!" names carry objects through the Morph steps.
ang, rad = m3("Angle step: 5% settling time (s)"), m3("Radius step: path-radius settling time (s)")
fb, fR = m3("Side force 800 N: final beta error (deg)"), m3("Side force 800 N: final R error (m)")
fr_, sg_ = m3("Friction range held within 3 deg and 1 m (% of design)"), m3("Peak barsigma(S)")
wind = m3("Wind 800 N: peak beta error (deg)"); mu20 = abs(float(CMP["mu -20%: final beta error (deg)"]["LQI"]))
sg = VD["stanford"]
rank_i = int(np.linalg.matrix_rank(np.block([[A, Bm], [np.array(dc["C_r"]), np.array(dc["D_r"])]])))


def best_of(vals, lower=True):
    f = [abs(float(v)) for v in vals]; b = min(f) if lower else max(f)
    return [k + 1 for k, v in enumerate(f) if abs(v - b) < 1e-9]


def chain(s, x, y, items, color, h=0.8, gap=0.25):
    for k, (t, w, kind) in enumerate(items):
        if kind == "gain": box(s, t, x, y, w, h, fill=color, color=WHITE, bold=True, size=18)
        else: box(s, t, x, y, w, h, fill=LIGHT, size=18)
        x += w
        if k < len(items) - 1: line(s, x, y + h / 2, x + gap, y + h / 2, arrow=True); x += gap


# Title
s = new_slide("", "Stanford P1 car, Hindiyeh 2013 thesis. Goal: hold a steady drift at a set angle and radius. LQI + Luenberger observer, against the Stanford controller and PID.")
pic(s, None, 5.0, 1.45, w=7.75, shape_name="!!hero", path=TITLE_IMG)
text(s, ["Automated", "Drift Control"], 0.6, 1.9, 4.3, 1.9, size=44, bold=True, anchor="b")
text(s, "Tejas James", 0.6, 4.0, 4.3, 0.5, size=24, color=INK)
text(s, "MMAE 543", 0.6, 4.5, 4.3, 0.5, size=24, color=MUTED)

# 1. The idea: two looping clips (slides/make_idea_animations.py), plain fade between them
HERE_ = os.path.dirname(os.path.abspath(__file__))
for step in (0, 1):
    nm = ("normal", "drift")[step]
    s = new_slide("",
                  ["Normal cornering: nose along the path, small sideslip.",
                   f"Drift: rear slides out, nose inside the turn. Drift angle beta = {beta_eq:.0f} deg at the design point. Front wheels countersteer {abs(delta_eq):.1f} deg. Rear tire saturated, drive force {dc['u_eq'][1]:.0f} N. Production drift modes only relax stability control; the driver holds the drift. Here the controller holds beta and R."][step],
                  fade=bool(step))
    title_shape = [sh for sh in s.shapes if sh.name == "!!title"][0]; title_shape._element.getparent().remove(title_shape._element)
    loop_video(s, f"{HERE_}/anim_{nm}.mp4", f"{HERE_}/anim_{nm}_poster.png")
    text(s, "The idea", 0.6, 0.35, 6.0, 0.75, size=32, bold=True, anchor="m", name="!!title")
    text(s, "drift" if step else "normal cornering", 7.3, 0.3, 5.5, 0.85, size=36, bold=True, color=ANN if step else MUTED, align="r", anchor="m", name="!!mode")
    if step:
        box(s, "Production drift modes: the driver holds it", 4.2, 5.8, 4.95, 0.65, fill=LIGHT, color=MUTED, name="!!tagA")
        box(s, "Here: the controller holds β and R", 4.2, 6.55, 4.95, 0.65, fill=INK, color=WHITE, bold=True, name="!!tagB")

# 2. Model section: wide shot (auto-advances) -> full model -> bicycle model -> bicycle model with variables. Same layout on the last three.
PHI_D = 180 + beta_eq
FX, FY, FS = 5.9, 3.45, 1.6
VS = 1920 / 20.51 / 144                                  # clip scale, inches per metre
C_STATE, C_INPUT, C_TRACK, C_MEAS = ANN, GOOD, BAD, BAD


def model_car(s, cx, cy, sc, bicycle=False):
    """Path through the centre of gravity and the car in its drift pose, front wheels countersteered.
    Tires: front right '!!tireF', rear right '!!tireR' (these become the bicycle tires); the left tires fade. Returns P(forward, left) in inches."""
    rad = 12.0 * sc
    box(s, "", cx - rad, cy, 2 * rad, 2 * rad, fill=None, line=LINE, shape=MSO_SHAPE.OVAL, lw=3, name="!!path").line.dash_style = MSO_LINE.DASH
    a_, b_, tr = P1["a"] * sc, P1["b"] * sc, 1.5 * sc
    f = (math.cos(math.radians(PHI_D)), -math.sin(math.radians(PHI_D))); l = (-math.sin(math.radians(PHI_D)), -math.cos(math.radians(PHI_D)))
    P = lambda df, dl: (cx + f[0] * df + l[0] * dl, cy + f[1] * df + l[1] * dl)
    ww, wh = 0.42 * sc * 1.6, 0.16 * sc * 1.5
    bx, by = P((a_ - b_) / 2, 0)
    if bicycle:
        box(s, "", bx - (a_ + b_) / 2, by - 0.05, a_ + b_, 0.1, fill=MUTED, name="!!body", rot=-PHI_D, radius=0.5)
    else:
        L, W = a_ + b_ + 0.55 * sc, tr - 0.25 * sc
        box(s, "", bx - L / 2, by - W / 2, L, W, fill=LIGHT, line=MUTED, name="!!body", rot=-PHI_D, lw=2.25)
    wheels = [("!!tireR", -b_, 0, 0), ("!!tireF", a_, 0, delta_eq)] if bicycle else \
             [("!!tireRL", -b_, tr / 2, 0), ("!!tireR", -b_, -tr / 2, 0), ("!!tireFL", a_, tr / 2, delta_eq), ("!!tireF", a_, -tr / 2, delta_eq)]
    for nm, df, dl, st in wheels:
        wx, wy = P(df, dl)
        box(s, "", wx - ww / 2, wy - wh / 2, ww, wh, fill=INK, name=nm, rot=-(PHI_D + st), radius=0.3)
    s_ = 0.26; box(s, "", cx - s_ / 2, cy - s_ / 2, s_, s_, fill=ANN, name="!!cg", shape=MSO_SHAPE.OVAL)
    return P


def model_frame(s, bar, bicycle):
    P = model_car(s, FX, FY, FS, bicycle)
    Lv = 2.7 * FS
    line(s, FX, FY, FX - Lv, FY, color=INK, w=3.5, arrow=True, name="!!vel")
    text(s, "velocity", FX - Lv - 1.45, FY - 0.27, 1.35, 0.54, size=20, bold=True, align="r", anchor="m", name="!!velLabel")
    box(s, bar, 2.4, 6.5, 8.5, 0.7, fill=INK, color=WHITE, bold=True, size=22, name="!!tag")
    return P, Lv


def cg_vectors(s, P, Lv, uy=True, r_lab=(-0.3, -0.85), uy_lab=(0.5, -1.4)):
    """U_x along the axis, U_y to the car's right (outside of the turn), yaw rate r. U_x + U_y = velocity."""
    ux = Lv * math.cos(math.radians(beta_eq)); ex, ey = P(ux, 0)
    line(s, FX, FY, ex, ey, color=C_STATE, w=2.5, arrow=True, name="!!uxArrow"); lx, ly = P(ux + 0.5, 0.3); lab(s, "U_{x}", lx, ly, C_STATE, name="!!uxLabel")
    if uy:
        uyl = Lv * math.sin(math.radians(beta_eq)); ex, ey = P(0, -uyl)
        line(s, FX, FY, ex, ey, color=C_STATE, w=2.5, arrow=True, name="!!uyArrow"); lx, ly = P(*uy_lab); lab(s, "U_{y}", lx, ly, C_STATE, name="!!uyLabel")
    arrow_ends(poly(s, arc(FX, FY, 0.32 * FS, PHI_D - 150, PHI_D + 100), color=C_STATE, w=2.5, name="!!rArc"))
    lx, ly = P(*r_lab); lab(s, "r", lx, ly, C_STATE, name="!!rLabel")


def axle_loads(s, P):
    """Static axle loads, drawn as into-the-page markers beside each tire."""
    for df, nm in ((fa, "F"), (-fb_, "R")):
        mx, my = P(df, 0.95)
        box(s, "", mx - 0.2, my - 0.2, 0.4, 0.4, fill=WHITE, line=INK, shape=MSO_SHAPE.OVAL, lw=2.25, name=f"!!fz{nm}Mark")
        for sx_ in (1, -1): line(s, mx - 0.14, my - 0.14 * sx_, mx + 0.14, my + 0.14 * sx_, color=INK, w=2.25, name=f"!!fz{nm}X{sx_ + 1}")
        lx, ly = P(df, 1.5); lab(s, f"F_{{z{nm}}}", lx, ly, INK, name=f"!!fz{nm}Label")


def beta_delta(s, P):
    """Drift angle arc (velocity to car axis) and steering arc (front tire to car axis)."""
    ra = 2.3 * FS
    poly(s, arc(FX, FY, ra, 180, PHI_D), color=C_STATE, w=3.5, name="!!betaArc")
    am = math.radians(180 + beta_eq / 2); lab(s, "β", FX + (ra + 0.4) * math.cos(am), FY - (ra + 0.4) * math.sin(am), C_STATE, name="!!betaLabel")
    wx, wy = P(fa, 0); td = PHI_D + delta_eq + 180
    line(s, wx, wy, wx + 1.35 * math.cos(math.radians(td)), wy - 1.35 * math.sin(math.radians(td)), color=C_INPUT, w=1.75, dash=True, name="!!deltaLine")
    poly(s, arc(wx, wy, 1.0, td, PHI_D + 180), color=C_INPUT, w=3, name="!!deltaArc")
    dm = math.radians(td - 31); lab(s, "δ", wx + 1.0 * math.cos(dm), wy - 1.0 * math.sin(dm), C_INPUT, name="!!deltaLabel")


def fxr_arrow(s, P):
    x0, y0 = P(-fb_ - 1.25 * FS, 0); x1, y1 = P(-fb_ - 0.45 * FS, 0)
    line(s, x0, y0, x1, y1, color=C_INPUT, w=3.5, arrow=True, name="!!fxArrow"); lx, ly = P(-fb_ - 1.55 * FS, 0); lab(s, "F_{xR}", lx, ly, C_INPUT, name="!!fxLabel")


def lab(s, t_, x, y, color, size=24, w=1.0, name=None):
    return text(s, t_, x - w / 2, y - 0.27, w, 0.54, size=size, bold=True, color=color, align="c", anchor="m", name=name)


fa, fb_, ft = P1["a"] * FS, P1["b"] * FS, 1.5 * FS / 2

# 2a. wide shot, same framing as the clip; fades in, then moves on by itself into the zoom
s = new_slide("The idea", "Same framing as the drift clip. Advances by itself into the zoom.", fade=True)
s._element.find("{http://schemas.openxmlformats.org/presentationml/2006/main}transition").set("advTm", "0")
model_car(s, 13.333 / 2, 3.75, VS)
text(s, "drift", 7.3, 0.3, 5.5, 0.85, size=36, bold=True, color=ANN, align="r", anchor="m", name="!!mode")

# 2b. full model
s = new_slide("Full model",
              "Full vehicle model of the P1. Body rolls, pitches and heaves on its suspension. Four tires, each with its own vertical load; in a turn load moves to the outside tires. Each wheel's spin speed is a state (4 wheel speeds). Motor torque at each rear wheel: T_RL, T_RR. Front wheels countersteered in the drift. At the centre of gravity: Ux along the car's axis, Uy along its sideways axis (toward the right side, the outside of the turn), yaw rate r. Ux and Uy add up to the velocity.",
              morph="zoom along the path onto the car; full-model labels appear")
P, Lv = model_frame(s, "full model: body motion, 4 tires, 4 wheel speeds", False)
arrow_ends(poly(s, [P(1.02 * FS + 0.15 * math.cos(math.radians(q)), 0.5 * math.sin(math.radians(q))) for q in range(-150, 151, 10)], color=ANN, w=2.5), head=True)
lx, ly = P(1.02 * FS, 0.78); lab(s, "roll", lx, ly, ANN, 18)
arrow_ends(poly(s, [P(-0.6 * FS + 0.45 * math.sin(math.radians(q)), 0.2 - 0.16 * math.cos(math.radians(q))) for q in range(-150, 151, 10)], color=ANN, w=2.5), head=True)
lx, ly = P(-0.6 * FS, 0.68); lab(s, "pitch", lx, ly, ANN, 18)
hx, hy = P(-0.45 * FS, -0.6)
box(s, "", hx - 0.17, hy - 0.17, 0.34, 0.34, fill=None, line=ANN, shape=MSO_SHAPE.OVAL, lw=2.5); box(s, "", hx - 0.05, hy - 0.05, 0.1, 0.1, fill=ANN, shape=MSO_SHAPE.OVAL)
lx, ly = P(-0.45 * FS - 0.75, -0.6); lab(s, "heave", lx, ly, ANN, 18)
cg_vectors(s, P, Lv, r_lab=(0.2, 0.75))
for nm, df, side in (("FR", fa, -1), ("RR", -fb_, -1), ("FL", fa, 1), ("RL", -fb_, 1)):
    lx, ly = P(df + (1.5 if df < 0 else 0), side * (ft + 0.62) - (0.4 if nm == "RR" else 0))
    lab(s, f"ω_{{{nm}}},  load {'high' if side < 0 else 'low'}", lx, ly, INK, 18, w=2.8)
for nm, side in (("RR", -1), ("RL", 1)):                 # motor torque: curved arrow around each rear wheel
    arrow_ends(poly(s, [P(-fb_ - 0.78 * math.cos(math.radians(q)), side * ft + 0.36 * math.sin(math.radians(q))) for q in range(-115, 116, 10)], color=GOOD, w=3))
    lx, ly = P(-fb_ - 1.3, side * ft); lab(s, f"T_{{{nm}}}", lx, ly, GOOD, 22)
line(s, 10.8, FY + 1.5, 10.8, FY - 0.6, color=BAD, w=3, arrow=True)
text(s, ["load transfer", "in a turn"], 10.95, FY, 1.9, 0.9, size=18, bold=True, color=BAD, anchor="m")


def dims(s, P):
    dl_ = -1.3
    for d0, d1, tx in ((0, fa, f"a = {P1['a']} m"), (-fb_, 0, f"b = {P1['b']} m")):
        (xa, ya), (xb, yb) = P(d0, dl_), P(d1, dl_); line(s, xa, ya, xb, yb, color=MUTED, w=1.75)
        for d_ in (d0, d1):
            (xa, ya), (xb, yb) = P(d_, dl_ - 0.15), P(d_, dl_ + 0.15); line(s, xa, ya, xb, yb, color=MUTED, w=1.75)
        lx, ly = P((d0 + d1) / 2, dl_ - 0.42); lab(s, tx, lx, ly, MUTED, 18, w=1.9, name="!!dim_" + tx[0])


# 2c. bicycle model, reduced
s = new_slide("Bicycle model",
              f"Removed: roll, pitch, heave (flat body). Removed: the two tires on each axle lumped into one, with fixed axle loads, so load transfer is dropped. Removed: wheel-speed states; wheel spin is fast, so the rear drive force is the input. Kept: nonlinear tires and the rear friction circle. Planar motion only. Validated by Hindiyeh (2013) on the P1. Shown: velocity, Ux, Uy and yaw rate r at the centre of gravity; rear drive force FxR along the axis at the rear tire; axle loads FzF and FzR, into the page.",
              morph="body becomes the centerline bar, right tires become the front and rear tire, left tires and full-model labels fade out")
P, Lv = model_frame(s, "bicycle model: one tire per axle, planar motion", True)
cg_vectors(s, P, Lv)
fxr_arrow(s, P)
axle_loads(s, P)

# 2c2. Stanford bicycle model: parameters
FzF_, FzR_ = P1["m"] * P1["g"] * P1["b"] / (P1["a"] + P1["b"]), P1["m"] * P1["g"] * P1["a"] / (P1["a"] + P1["b"])
s = new_slide("Stanford bicycle model",
              f"m: mass. Iz: yaw inertia. a, b: centre of gravity to the front and rear axle. L = a + b: wheelbase. CaF, CaR: front and rear cornering stiffness. mu: tire-road friction. delta_max: steering lock. FzF = m g b / L = {FzF_:.0f} N and FzR = m g a / L = {FzR_:.0f} N: static axle loads. mu FzR = {muFzR:.0f} N: rear grip limit (radius of the rear friction circle). Values from Hindiyeh 2013.",
              morph="Ux, Uy, r and FxR fade out; parameters and the table fade in")
P, Lv = model_frame(s, "bicycle model parameters, Stanford P1", True)
axle_loads(s, P)
for dl_, segs in ((-1.3, ((0, fa, "a"), (-fb_, 0, "b"))), (-2.05, ((-fb_, fa, "L = a + b"),))):
    for d0, d1, tx in segs:
        (xa, ya), (xb, yb) = P(d0, dl_), P(d1, dl_); line(s, xa, ya, xb, yb, color=MUTED, w=1.75)
        for d_ in (d0, d1):
            (xa, ya), (xb, yb) = P(d_, dl_ - 0.15), P(d_, dl_ + 0.15); line(s, xa, ya, xb, yb, color=MUTED, w=1.75)
        lx, ly = P((d0 + d1) / 2, dl_ - 0.38); lab(s, tx, lx, ly, MUTED, 20, w=1.6)
lx, ly = P(-0.75, 0.5); lab(s, "m, I_{z}", lx, ly, ANN, 22, w=1.2)
lx, ly = P(fa + 1.15, 0.15); lab(s, "C_{αF}", lx, ly, INK, 22)
lx, ly = P(-fb_ - 1.35, 0.45); lab(s, "C_{αR}", lx, ly, INK, 22)
lx, ly = P(fa + 0.35, -0.62); lab(s, "δ_{max}", lx, ly, INK, 22, w=1.1)
rx, ry = P(-fb_, 0); fcr = 0.7
box(s, "", rx - fcr, ry - fcr, 2 * fcr, 2 * fcr, fill=None, line=GOOD, shape=MSO_SHAPE.OVAL, lw=2.5)
lx, ly = P(-fb_ - 0.95, -0.9); lab(s, "μ F_{zR}", lx, ly, GOOD, 22, w=1.3)
TXX, TY, RH = 9.75, 1.25, 0.345
rows_p = [("m", f"{P1['m']:.0f} kg"), ("I_{z}", f"{P1['Iz']:.0f} kg·m^{{2}}"), ("a", f"{P1['a']:.2f} m"), ("b", f"{P1['b']:.2f} m"), ("L", f"{P1['a'] + P1['b']:.2f} m"),
          ("C_{αF}", f"{P1['CF']:,.0f} N/rad"), ("C_{αR}", f"{P1['CR']:,.0f} N/rad"), ("μ", f"{P1['mu']:.2f}"), ("δ_{max}", "23 deg")]
rows_c = [("F_{zF}", f"{FzF_:.0f} N"), ("F_{zR}", f"{FzR_:.0f} N"), ("μ F_{zR}", f"{muFzR:.0f} N")]
box(s, "", TXX, TY - 0.08, 3.25, RH * 12 + 0.55, fill=LIGHT, radius=0.05)
y = TY
for sy_, val in rows_p + [(None, None)] + rows_c:
    if sy_ is None:
        line(s, TXX + 0.15, y + 0.2, TXX + 1.0, y + 0.2, color=LINE, w=1.25); line(s, TXX + 2.25, y + 0.2, TXX + 3.1, y + 0.2, color=LINE, w=1.25)
        text(s, "computed", TXX + 1.0, y, 1.25, 0.4, size=18, color=MUTED, align="c", anchor="m"); y += 0.4; continue
    text(s, sy_, TXX + 0.15, y, 1.1, RH, size=18, bold=True, anchor="m"); text(s, val, TXX + 1.25, y, 1.9, RH, size=18, anchor="m"); y += RH
text(s, "Hindiyeh 2013", TXX, y + 0.12, 3.25, 0.4, size=18, color=MUTED, align="r", anchor="m")

# 2d. states, inputs and outputs
s = new_slide("States, inputs, outputs",
              f"States: beta, drift (sideslip) angle between the velocity and the car's axis; r, yaw rate; Ux, speed along the car's axis. Inputs: delta, front steering angle; FxR, rear drive force. Tracked outputs: beta and R, path radius; pair beta + R chosen over beta + r and beta + V. Measured outputs: r, Ux and ay. ay is the sideways component of acceleration measured in the car's frame. Challenges: equilibrium open-loop unstable (poles {num(eigA[1])}, {num(eigA[2])}); rear tire at its friction limit ({muFzR:.0f} N), so drive force and side force trade off; that couples the two inputs; beta has no sensor.",
              morph="car stays; parameters and the table fade out, states, inputs and outputs fade in")
P, Lv = model_frame(s, "3 states, 2 inputs, 2 tracked outputs, 3 measured outputs", True)
line(s, FX, FY, FX, 6.5, color=C_TRACK, w=2.5, dash=True); lab(s, "R", FX + 0.35, 5.9, C_TRACK)                 # tracked: R
ax_, ay_ = P(0, 1.45); line(s, FX, FY, ax_, ay_, color=C_MEAS, w=3, arrow=True); lx, ly = P(-0.1, 1.85); lab(s, "a_{y}", lx + 0.35, ly, C_MEAS)   # measured: ay
cg_vectors(s, P, Lv, uy=False)                                                                                                                # states: Ux, r
beta_delta(s, P)
fxr_arrow(s, P)
for k, (nm, col, syms) in enumerate((("states", C_STATE, (("β", C_STATE), ("r", C_STATE), ("U_{x}", C_STATE))), ("inputs", C_INPUT, (("δ", C_INPUT), ("F_{xR}", C_INPUT))),
                                     ("tracked", C_TRACK, (("β", C_STATE), ("R", C_TRACK))), ("measured", C_MEAS, (("r", C_STATE), ("U_{x}", C_STATE), ("a_{y}", C_MEAS))))):
    y = 2.3 + k * 0.72
    box(s, "", 10.3, y, 2.65, 0.6, fill=LIGHT)
    text(s, nm, 10.4, y, 1.2, 0.6, size=18, color=col, anchor="m")
    for j, (sy_, c_) in enumerate(syms):
        text(s, sy_, 11.62 + j * 0.44, y, 0.5, 0.6, size=18, bold=True, color=c_, anchor="m")
text(s, "tracked outputs", 10.3, 5.1, 2.65, 0.42, size=18, color=MUTED, anchor="m")
for k, (tx, chosen) in enumerate((("β + R", True), ("β + r", False), ("β + V", False))):
    if chosen: box(s, tx, 10.3 + k * 0.9, 5.55, 0.85, 0.55, fill=LQI, color=WHITE, bold=True)
    else: box(s, tx, 10.3 + k * 0.9, 5.55, 0.85, 0.55, fill=None, line=LINE, color=MUTED)

# 2e. Challenges
def callout(s, tx, x, y, w, to, h=0.55, frm=None):
    fx_, fy_ = frm if frm else (x + w / 2, y + h / 2)
    line(s, fx_, fy_, to[0], to[1], color=BAD, w=1.75)
    return box(s, tx, x, y, w, h, fill=WHITE, line=BAD, color=BAD, bold=True, lw=1.5)


pole_txt = ", ".join(f"{e:+.2f}" for e in sorted(float(num(e_)) for e_ in eigA[1:]))
s = new_slide("Challenges",
              f"The drift is open-loop unstable: poles {pole_txt}; a 0.1 deg nudge leaves the drift within 2.5 s. The rear tire is at its grip limit mu FzR = {muFzR:.0f} N, so its side force cannot grow. Drive force and side force share that limit, so each input moves both beta and R. beta has no sensor on a normal car and is estimated from r, Ux, ay.",
              morph="car, velocity, path, beta arc, delta arc and FxR stay; legend, strip, R, ay, Ux and r fade out; callouts fade in")
P, Lv = model_frame(s, "why it is hard to control", True)
beta_delta(s, P)
fxr_arrow(s, P)
rx, ry = P(-fb_, 0); fcr = 1.0                                                     # rear friction circle
box(s, "", rx - fcr, ry - fcr, 2 * fcr, 2 * fcr, fill=None, line=GOOD, shape=MSO_SHAPE.OVAL, lw=2.5)
fxn = dc["u_eq"][1] / muFzR; fyn = math.sqrt(1 - fxn ** 2)
dx_, dy_ = P(-fb_ + fxn * fcr, 0); sx2, sy2 = P(-fb_, fyn * fcr); qx, qy = P(-fb_ + fxn * fcr, fyn * fcr)
line(s, rx, ry, qx, qy, color=WHITE, w=4); line(s, rx, ry, qx, qy, color=INK, w=1.75, dash=True)
line(s, rx, ry, dx_, dy_, color=GOOD, w=3.5, arrow=True); line(s, rx, ry, sx2, sy2, color=BAD, w=3.5, arrow=True)
lx, ly = P(-fb_ + 0.2, 1.3); lab(s, "side", lx, ly, BAD, 18, w=0.8)
lx, ly = P(-fb_ + 0.3, -0.62); lab(s, "drive", lx, ly, GOOD, 18, w=0.9)
callout(s, "Unstable equilibrium", FX - 1.0, FY + 1.75, 3.0, (FX, FY + 0.12), frm=(FX + 0.5, FY + 1.75))            # 1
box(s, f"open-loop poles {pole_txt}", FX - 1.0, FY + 2.38, 3.9, 0.5, fill=LIGHT, color=INK)
callout(s, "Rear tire saturated", 9.75, 2.75, 3.2, (rx + fcr * 0.98, ry + 0.15), frm=(9.75, 3.02))                     # 2
callout(s, ["Steering and drive", "force coupled"], 9.75, 3.75, 3.2, (qx + 0.05, qy + 0.05), h=0.9, frm=(9.75, 4.2))   # 3
am = math.radians(180 + beta_eq * 0.72); ra = 2.3 * FS
callout(s, "β not measured", 0.5, 5.3, 2.5, (FX + ra * math.cos(am), FY - ra * math.sin(am) + 0.05), frm=(1.9, 5.3))   # 4
ix, iy = 3.15, 5.3                                                                 # crossed-out sensor icon
box(s, "", ix, iy, 0.55, 0.55, fill=LIGHT, line=MUTED, lw=1.75, radius=0.2)
box(s, "", ix + 0.16, iy + 0.16, 0.23, 0.23, fill=MUTED, shape=MSO_SHAPE.OVAL)
line(s, ix - 0.08, iy + 0.63, ix + 0.63, iy - 0.08, color=BAD, w=3.5)

# 3. Three controllers: name and one line each
s = new_slide("Three controllers",
              f"Configuration only. LQI: integrators on the beta and R errors, state feedback L on the observer estimate. Stanford (Hindiyeh eqs. 4.29 to 4.37): beta error sets a desired yaw rate, yaw-rate error sets steering; Ux error sets drive force; thesis gains K_beta = {sg['K_beta']:g}, K_r = {sg['K_r']:g}, K_Ux = {sg['K_Ux']:g}; no integral action. PID: R error to steering, beta error to drive force. Same nonlinear model, same observer, same limits, same tests." + " Real P1: beta from GPS + INS with an extended Kalman filter.")
for k, (nm, col, ln_) in enumerate((("LQI", LQI, "state feedback + integral action, gains from LQR"),
                                    ("Cascade control", STAN, "nested loops: sideslip → yaw-rate target → steering, speed → drive force"),
                                    ("PID", PID, "one loop per input: radius → steering, sideslip → drive force"))):
    x = 0.45 + k * 4.2
    box(s, "", x, 1.7, 4.05, 3.3, fill=WHITE, line=col, lw=2.25, radius=0.06)
    text(s, nm, x + 0.15, 2.0, 3.75, 0.8, size=30, bold=True, color=col, align="c", anchor="m")
    text(s, ln_, x + 0.3, 3.0, 3.45, 1.7, size=20, color=INK, align="c")
box(s, "same Luenberger observer, same model, same tests", 2.6, 5.6, 8.1, 0.85, fill=INK, color=WHITE, bold=True, size=24)

# 4. Setup
_z = np.load("region.npz"); _i = int(np.argmin(abs(_z["Rs"] - 12.0)))
_ok = (_z["D"][_i] <= 0.8 * 23) & (_z["FU"][_i] <= 0.90)
AL_LO, AL_HI = float(_z["betas"][_ok].min()), float(_z["betas"][_ok].max())
s = new_slide("Linearization at equilibrium",
              f"Equilibria solved on a grid of drift angle and radius. Allowed: steering under 80% of lock ({0.8 * 23:.1f} deg) and front tire under 90% of its grip. Design point 23 deg, 12 m. x_eq = [{dc['x_eq'][0]:.3f}, {dc['x_eq'][1]:.3f} rad/s, {dc['x_eq'][2]:.2f} m/s], u_eq = [{delta_eq:.1f} deg, {dc['u_eq'][1]:.0f} N]. Linearized there: A, B, C, D, an LTI model. Solver reproduces the thesis equilibrium: {num(abs(st_beta))} deg drift angle, {st_r:.3f} rad/s, {st_F:.0f} N. Nonlinear model x_dot = f(x, u); deviations from the design point give x~_dot = A x~ + B u~. LTV along a trajectory not needed for a steady drift. R, the 80% steering margin and the 90% front-grip margin are design choices that leave room for the controller to act. The allowed range at 12 m ({AL_LO:g} to {AL_HI:g} deg) comes from solving the equilibrium over a grid of drift angles; 23 deg is near its middle. The upward slope of the tangent at the equilibrium means the drift is unstable.")
g_ = lambda u_: 0.5 + 0.5 * math.tanh(3.4 * (u_ - 0.5)) / math.tanh(1.7)
CXS, CYS = 6.6, 3.0
cpt = lambda u_: (1.5 + CXS * u_, 4.75 - CYS * g_(u_))
u0 = 0.33; h_ = 1e-4; sl = (g_(u0 + h_) - g_(u0 - h_)) / (2 * h_)
ex_, ey_ = cpt(u0)
line(s, 1.0, 5.0, 1.0, 1.35, color=MUTED, w=1.75, arrow=True); line(s, 1.0, 5.0, 8.5, 5.0, color=MUTED, w=1.75, arrow=True)   # axes
text(s, "ẋ", 0.45, 1.3, 0.5, 0.5, size=20, bold=True, color=MUTED, align="c"); text(s, "x", 8.3, 5.0, 0.5, 0.45, size=20, bold=True, color=MUTED, align="c")
line(s, 1.0, ey_, 8.4, ey_, color=LINE, w=2.25)                                                     # x_dot = 0
text(s, "ẋ = 0", 7.3, ey_ - 0.5, 1.1, 0.45, size=20, bold=True, color=MUTED, align="r")
poly(s, [cpt(u0 + d_ / 100) for d_ in range(-7, 8)], color="D8F0DF", w=34)                          # accurate here
(tx0, ty0), (tx1, ty1) = [(1.5 + CXS * (u0 + d_), 4.75 - CYS * (g_(u0) + sl * d_)) for d_ in (-0.2, 0.36)]
line(s, tx0, ty0, tx1, ty1, color=LQI, w=3)                                                         # linear model (tangent)
poly(s, [cpt(k / 100) for k in range(0, 101)], color=INK, w=3.5)                                    # nonlinear model
box(s, "", ex_ - 0.14, ey_ - 0.14, 0.28, 0.28, fill=ANN, shape=MSO_SHAPE.OVAL)
text(s, "nonlinear model f(x, u)", 2.0, cpt(0.92)[1] - 0.55, 3.9, 0.5, size=20, bold=True, color=INK, align="r")
text(s, "linear model: A, B, C, D", tx1 - 0.55, ty1 + 0.3, 3.4, 0.5, size=20, bold=True, color=LQI)
text(s, "equilibrium: 23 deg, 12 m", ex_ + 0.3, ey_ + 0.15, 3.6, 0.5, size=20, bold=True, color=ANN)
text(s, "accurate here", ex_ - 2.7, ey_ - 0.75, 2.2, 0.5, size=20, bold=True, color=GOOD, align="r")
for k, tx in enumerate(("Radius: R = 12 m", ["Steering ≤ 80% of lock", f"({0.8 * 23:.1f} deg)"], "Front grip ≤ 90%")):
    box(s, tx, 9.0, 1.35 + k * 0.85, 3.85, 0.75, fill=None, line=MUTED, color=INK, lw=1.5)
line(s, 10.925, 3.9, 10.925, 4.25, color=MUTED, w=2.5, arrow=True)
box(s, [f"allowed {AL_LO:g} to {AL_HI:g} deg →", "drift angle 23 deg (middle)"], 9.0, 4.3, 3.85, 0.9, fill=ANN, color=WHITE, bold=True)
text(s, "ẋ = f(x, u)   →   x̃̇ = A x̃ + B ũ,     x̃ = x − x_{eq},   ũ = u − u_{eq}", 0.6, 5.5, 12.1, 0.6, size=22, bold=True, align="c", anchor="m")
strip(s, 0.6, 6.35, "model", [("LTI at the equilibrium", "chosen", LQI, 3.3), ("LTV along a trajectory", "alt", None, 3.3)], lw=2.2)

# 5. Analysis (2 steps)
P5a = dict(x0=9.6, y0=3.2, sx=0.62, sy=1.0, re_min=-13.5, re_max=4.2, half_h=1.35)
P5b = dict(x0=11.3, y0=3.2, sx=0.315, sy=1.0, re_min=-33.5, re_max=4.2, half_h=1.35)
tgt = [cl[0], [c for c in cl if c[1] > 1e-6][0], [c for c in cl if c[1] < -1e-6][0], [c for c in cl if abs(c[1]) < 1e-6][1], [c for c in cl if abs(c[1]) < 1e-6][2]]
real_mid = [c for c in cl if abs(c[1]) < 1e-6][1:]
cl_txt = ", ".join(f"{num(e[0])}{'' if abs(e[1]) < 1e-6 else (' +/- ' + num(abs(e[1])) + 'j')}" for e in cl if e[1] >= 0)


def lqi_diagram(s, ox, oy, k):
    """LQI block diagram, drawn on the v5 coordinates and scaled by k about its top-left corner."""
    _t, _b, _l = globals()["text"], globals()["box"], globals()["line"]
    X = lambda x: ox + k * (x - 0.1); Y = lambda y: oy + k * (y - 1.3); fs = lambda z: 18 if z <= 20 else 20
    def text(s, t_, x, y, w, h, size=18, **kw): return _t(s, t_, X(x), Y(y), w * k, h * k, size=fs(size), **kw)
    def box(s, t_, x, y, w, h, size=18, **kw): return _b(s, t_, X(x), Y(y), w * k, h * k, size=fs(size), **kw)
    def line(s, x1, y1, x2, y2, **kw): return _l(s, X(x1), Y(y1), X(x2), Y(y2), **kw)
    yb, bh, yo, yf, yfb = 2.05, 0.7, 3.25, 1.3, 4.25
    text(s, ["β, R", "targets"], 0.1, yb - 0.8, 1.1, 0.75, size=18, bold=True, anchor="b", align="c")
    box(s, "", 1.45, yb + 0.075, 0.55, 0.55, fill=WHITE, line=INK, shape=MSO_SHAPE.OVAL)
    box(s, "∫  z", 2.5, yb, 1.3, bh, fill=LQI, color=WHITE, bold=True, size=22)
    box(s, "L_{I}", 4.3, yb, 1.2, bh, fill=LQI, color=WHITE, bold=True, size=22)
    box(s, "", 6.0, yb + 0.075, 0.55, 0.55, fill=WHITE, line=INK, shape=MSO_SHAPE.OVAL)
    box(s, "car", 7.2, yb, 1.9, bh, fill=INK, color=WHITE, bold=True, size=22)
    text(s, "β, R", 9.75, yb - 0.5, 1.0, 0.45, size=20, bold=True, align="c")
    box(s, "feedforward", 2.9, yf, 2.2, 0.55, fill=LIGHT, line=LQI, size=18)
    box(s, "observer", 7.2, yo, 1.9, bh, fill=STAN, color=WHITE, bold=True, size=22)
    box(s, "L", 4.3, yo, 1.2, bh, fill=LQI, color=WHITE, bold=True, size=22)
    ym, yom, yff = yb + bh / 2, yo + bh / 2, yf + 0.275
    line(s, 0.45, ym, 1.45, ym, arrow=True); line(s, 2.0, ym, 2.5, ym, arrow=True); line(s, 3.8, ym, 4.3, ym, arrow=True)
    line(s, 5.5, ym, 6.0, ym, arrow=True); line(s, 6.55, ym, 7.2, ym, arrow=True); line(s, 9.1, ym, 10.6, ym, arrow=True)
    line(s, 1.3, ym, 1.3, yff); line(s, 1.3, yff, 2.9, yff, arrow=True); line(s, 5.1, yff, 6.275, yff); line(s, 6.275, yff, 6.275, yb + 0.075, arrow=True)
    line(s, 8.15, yb + bh, 8.15, yo, arrow=True); text(s, "r, U_{x}, a_{y}", 8.25, yb + bh + 0.03, 1.7, 0.42, size=18, color=MUTED)
    line(s, 7.2, yom, 5.5, yom, arrow=True); text(s, "x̂", 6.1, yom - 0.5, 0.6, 0.45, size=20, bold=True, align="c")
    line(s, 4.3, yom, 3.6, yom); line(s, 3.6, yom, 3.6, yb + bh + 0.25); line(s, 3.6, yb + bh + 0.25, 6.275, yb + bh + 0.25); line(s, 6.275, yb + bh + 0.25, 6.275, yb + 0.625, arrow=True)
    line(s, 8.15, yo + bh, 8.15, yfb, color=STAN); line(s, 8.15, yfb, 1.725, yfb, color=STAN); line(s, 1.725, yfb, 1.725, yb + 0.625, color=STAN, arrow=True)
    text(s, "estimated β, R", 3.9, yfb, 2.6, 0.4, size=18, bold=True, color=STAN, align="c"); text(s, "+", 1.82, yb + 0.68, 0.4, 0.45, size=20, bold=True)
    text(s, MINUS, 0.92, ym + 0.02, 0.4, 0.45, size=20, bold=True)
    line(s, 6.9, ym, 6.9, yo + 0.2); line(s, 6.9, yo + 0.2, 7.2, yo + 0.2, arrow=True)            # the observer runs the model with the same input u
    text(s, "u", 6.62, ym - 0.52, 0.55, 0.45, size=20, bold=True, align="c")


# 6. Controller design: block diagram + one pole map
s = new_slide("Controller design",
              f"eig(A) = {num(eigA[0])}, {num(eigA[1])}, {num(eigA[2])}: two unstable. Controllability matrix rank {rank_c} of 3. Observability matrix rank {rank_o} of 3 with r, Ux, ay. rank [A B; C_r D_r] = {rank_i} = 3 states + 2 tracked outputs, so integral action on both outputs is possible. No uncontrollable or unobservable modes. "
              + f"LQI: u = L x_hat + L_I z, z_dot = y_hat - y_ref (estimated beta and R minus their targets), plus constant reference feedforward. Gains from the Riccati equation on the augmented system (A_a, B_a): 5 states. Alternatives: pole placement, plain LQR (no integral action). Weights: identity rejected, slowest pole {slow_identity:.4f}. Normalized weights (5 deg steering; drive force 1000 / 500 / 300 N); 500 N chosen: peak sensitivity {WTS[1]['peak sigma(S) with observer']} against {WTS[0]['peak sigma(S) with observer']} for 1000 N, no time at the drive limit."
              + f" A_cl = A + BL on the augmented system (3 states + 2 integrators). Closed-loop poles {cl_txt}. Pole map: real axis compressed so all poles fit, not to scale; the two grey crosses at 0 are the integrators, so the open loop has 5 poles like the closed loop. The observer runs the model with the same input u. "
              + f"Luenberger observer on a copy of the nonlinear model, gain K, error dynamics A + KC. Sensors r, Ux, ay (car sensors); GPS set r, Ux, R also observable, kept as the alternative. Fourth state: constant side-force disturbance d; without it the estimate is biased and the integrators cannot remove the side-force error. Poles {', '.join(num(p_, 0) for p_ in obs_poles)} (fast) against {', '.join(num(p_, 0) for p_ in obs_slow)} (slow). Plot: wrong initial estimate plus sensor noise. Noise rms error {est_rms('main_fast_d'):.3f} deg fast, {est_rms('main_slow_d'):.3f} deg slow. Kalman filter not built: future work.")
lqi_diagram(s, 0.4, 2.6, 0.75)
text(s, "u = L x̂ + L_{I} z,    ż = ŷ − y_{ref},    gains from LQR", 0.4, 5.35, 8.0, 0.55, size=20, bold=True, align="c", anchor="m")
box(s, f"controllable: rank {rank_c} of 3", 0.57, 1.38, 3.5, 0.7, fill=GOOD, color=WHITE, bold=True, size=20)
box(s, f"observable: rank {rank_o} with r, U_{{x}}, a_{{y}}", 4.22, 1.38, 4.2, 0.7, fill=GOOD, color=WHITE, bold=True, size=20)
box(s, f"integral action possible: rank = {rank_i}", 8.57, 1.38, 4.2, 0.7, fill=GOOD, color=WHITE, bold=True, size=20)
PX0, PY0, PK, PSY, PH = 11.6, 3.67, 0.85, 0.55, 1.05
px_ = lambda re_: PX0 + math.copysign(abs(re_) ** 0.35, re_) * PK
box(s, "", PX0, PY0 - PH, 12.95 - PX0, 2 * PH, fill=RHP, shape=MSO_SHAPE.RECTANGLE)
text(s, "unstable", PX0, PY0 - PH, 12.95 - PX0, 0.45, size=18, color=BAD, bold=True, align="c")
line(s, 8.6, PY0, 12.95, PY0, color=MUTED, w=2); line(s, PX0, PY0 - PH, PX0, PY0 + PH, color=MUTED, w=2)
for e_ in eigA:
    box(s, "", px_(e_) - 0.19, PY0 - 0.19, 0.38, 0.38, fill=MUTED, shape=MSO_SHAPE.MATH_MULTIPLY)
for dx_ in (-0.09, 0.09):                                     # the two integrators: open-loop poles at 0
    box(s, "", PX0 + dx_ - 0.19, PY0 - 0.19, 0.38, 0.38, fill=MUTED, shape=MSO_SHAPE.MATH_MULTIPLY)
line(s, PX0 + 0.08, PY0 + 0.2, PX0 + 0.22, PY0 + 0.58, color=MUTED, w=1.25)
text(s, "integrators (0)", PX0 - 0.25, PY0 + 0.55, 1.7, 0.4, size=18, color=MUTED, align="c")
text(s, "not to scale", 8.6, PY0 + PH, 4.35, 0.4, size=18, color=MUTED, align="c")
for re_, im_ in cl:
    box(s, "", px_(re_) - 0.19, PY0 - im_ * PSY - 0.19, 0.38, 0.38, fill=LQI, shape=MSO_SHAPE.MATH_MULTIPLY)
cpx = px_([c for c in cl if c[1] > 1e-6][0][0]); cim = [c for c in cl if c[1] > 1e-6][0][1] * PSY
for e_, sg_y in ((eigA[2], -1), (eigA[1], 1)):                 # unstable poles move left
    line(s, px_(e_) - 0.1, PY0 + sg_y * 0.14, cpx + 0.3, PY0 + sg_y * (cim - 0.06), color=LQI, w=2.5, arrow=True)
ol_txt = ", ".join(f"{e_:+.2f}".replace("-", MINUS) for e_ in eigA)
cl_parts = cl_txt.replace(" +/- ", " ± ").split(", "); cl_parts[0] = num(cl[0][0], 1)
text(s, f"open loop: {ol_txt}", 8.6, 5.15, 4.35, 0.42, size=18, bold=True, color=MUTED)
text(s, ["closed loop: " + ", ".join(cl_parts[:2]) + ",", ", ".join(cl_parts[2:])], 8.6, 5.57, 4.35, 0.85, size=18, bold=True, color=LQI)
strip(s, 0.6, 6.35, "design", [("pole placement", "alt", None, 2.3), ("LQR", "alt", None, 1.1), ("LQI", "chosen", LQI, 1.1)], lw=1.3)

# 7. Results: scoreboard only
rows = [["", "LQI", "Stanford", "PID"],
        ["angle settling (s)"] + ang,
        ["path-radius settling (s)"] + rad,
        ["side force error (deg)"] + fb,
        ["wind, peak error (deg)"] + wind,
        ["friction range held (%)", fr_[0].replace("-", " to "), "100 only", fr_[2].replace("-", " to ")],
        ["peak sensitivity"] + sg_,
        [f"starts recovered (of {roa_tot})"] + [str(roa_n[c]) for c in C3]]
best = {1: best_of(ang), 2: best_of(rad), 3: best_of(fb), 4: best_of(wind), 5: [1, 3], 6: best_of(sg_), 7: best_of([roa_n[c] for c in C3], lower=False)}
s = new_slide("Results",
              f"Left: constant 800 N side force from 1 s. Final error LQI {fb[0]}, PID {fb[2]}, Stanford {fb[1]} deg and {txtnum(fR[1])} m. Zero steady error holds for a constant side force only. Table: best cell per row highlighted. LQI is not the best on angle settling (Stanford) or wind peak error (PID). Friction: LQI and PID hold {fr_[0].replace('-', ' to ')}%; Stanford does not hold the target away from the design value. Recovery: LQI and PID return from all {roa_tot} tested points, Stanford from {roa_n['Stanford']}. Limits: about {mu20:.0f} deg of bias per 20% friction mismatch; one design point.")
HINT = {1: "lower", 2: "lower", 3: "lower", 4: "lower", 5: "wider", 6: "lower", 7: "higher"}
rows = [r_ if i_ == 0 else [(r_[0], f"({HINT[i_]} = better)")] + r_[1:] for i_, r_ in enumerate(rows)]
table(s, 0.7, 1.3, [6.2, 1.9, 1.9, 1.9], rows, rowh=0.5, head_colors=[None, LQI, STAN, PID], best=best, size=22)
strip(s, 0.7, 5.55, "limits", [(f"about {mu20:.0f} deg bias per 20% friction mismatch", "alt", None, 5.0), ("one design point", "alt", None, 2.1)], lw=0.9)
strip(s, 0.7, 6.3, "next", [("gain scheduling", "future", None, 2.4), ("Kalman filter", "future", None, 2.1), ("drift entry and exit", "future", None, 2.9)], lw=0.9)

# Live demo
s = new_slide("", "Switch to the viewer. Physics runs live in the browser at 1 ms steps with the same gains. Presets: 1 steady hold, 2 angle step, 3 radius step, 4 side force with integral on / off, 5 LQI against Stanford.")
box(s, "Live demo", 3.4, 2.6, 6.5, 1.7, fill=LQI, color=WHITE, bold=True, size=60, name="!!demo")
text(s, "Render URL goes here", 3.4, 4.6, 6.5, 0.6, size=24, color=MUTED, align="c", name="demoUrl")

# ---- backup ---------------------------------------------------------------------------------------------------
# 10. Tracking
ang, rad = m3("Angle step: 5% settling time (s)"), m3("Radius step: path-radius settling time (s)")
s = new_slide("Backup: allowed region",
              f"Equilibria solved on a grid of drift angle and radius. Allowed: steering under 80% of lock ({0.8 * 23:.1f} deg) and front tire under 90% of its grip. Star: design point 23 deg, 12 m.")
pic(s, "region", 0.5, 1.4, w=8.0)
text(s, "23 deg, 12 m", 8.85, 2.4, 4.2, 0.75, size=36, bold=True)

s = new_slide("Backup: observer",
              f"Luenberger observer on a copy of the nonlinear model, gain K, error dynamics A + KC. Sensors r, Ux, ay (car sensors); GPS set r, Ux, R also observable, kept as the alternative. Fourth state: constant side-force disturbance d; without it the estimate is biased and the integrators cannot remove the side-force error. Poles {', '.join(num(p_, 0) for p_ in obs_poles)} (fast) against {', '.join(num(p_, 0) for p_ in obs_slow)} (slow). Plot: wrong initial estimate plus sensor noise. Noise rms error {est_rms('main_fast_d'):.3f} deg fast, {est_rms('main_slow_d'):.3f} deg slow. Kalman filter not built: future work.")
for k, lb_ in enumerate(("r", "U_{x}", "a_{y}")):
    box(s, lb_, 0.6, 1.45 + k * 0.75, 1.1, 0.6, fill=LIGHT, size=22, bold=True); line(s, 1.7, 1.75 + k * 0.75, 2.3, 2.5, arrow=True)
box(s, ["observer", "gain K"], 2.3, 1.8, 2.0, 1.4, fill=STAN, color=WHITE, bold=True, size=22)
line(s, 4.3, 2.2, 4.9, 1.95, arrow=True); line(s, 4.3, 2.8, 4.9, 3.05, arrow=True)
box(s, "β estimate", 4.9, 1.6, 1.55, 0.7, fill=LIGHT, size=18, bold=True)
box(s, "side force d", 4.9, 2.7, 1.55, 0.7, fill=LIGHT, size=18, bold=True)
pic(s, "estimate", 6.6, 1.3, w=6.6)
strip(s, 0.6, 4.1, "model", [("linear", "alt", None, 1.2), ("nonlinear copy", "chosen", STAN, 2.3)], lw=1.9)
strip(s, 0.6, 4.85, "side-force state", [("without", "alt", None, 1.3), ("with", "chosen", STAN, 1.1)], lw=1.9)
strip(s, 0.6, 5.6, "poles", [("slow", "alt", None, 1.2), ("fast", "chosen", STAN, 1.1)], lw=1.9)
strip(s, 0.6, 6.35, "sensors", [("car sensors", "chosen", STAN, 1.9), ("GPS", "alt", None, 1.1)], lw=1.9)
strip(s, 7.0, 6.35, "later", [("Kalman filter: future work", "future", None, 3.9)], lw=0.9)
text(s, "wrong initial estimate, noisy sensors", 7.4, 5.4, 5.6, 0.45, size=18, color=MUTED, align="c")

s = new_slide("Backup: side force",
              f"Constant 800 N side force from 1 s. Final error LQI {fb[0]}, PID {fb[2]}, Stanford {fb[1]} deg and {txtnum(fR[1])} m. Zero steady error holds for a constant side force only.")
pic(s, "side_beta", 3.2, 1.3, w=6.9)
text(s, "800 N side force", 3.2, 5.95, 6.9, 0.4, size=18, color=MUTED, align="c")
text(s, f"integral action: LQI and PID return to the target, Stanford stays {fb[1]} deg off", 1.5, 6.35, 10.3, 0.5, size=20, bold=True, align="c")

s = new_slide("Backup: tracking",
              f"Nonlinear model, observer in the loop, step at 1 s. Angle step 23 to 26 deg: 5% settling {ang[0]} / {ang[1]} / {ang[2]} s (LQI / Stanford / PID); overshoot {' / '.join(m3('Angle step: overshoot (%)'))} %. Stanford is fastest on the angle step. Radius step 12 to 14 m: path-radius settling {rad[0]} / {rad[1]} / {rad[2]} s. Peak drive force on the angle step {' / '.join(m3('Angle step: peak F_{xR} (N)'))} N.")
pic(s, "step_beta", 0.5, 1.3, w=6.0); pic(s, "step_R", 6.85, 1.3, w=6.0)
for x0, vals, lab in ((0.5, ang, "angle settling (s)"), (6.85, rad, "path-radius settling (s)")):
    text(s, lab, x0 + 0.4, 5.7, 5.6, 0.45, size=18, color=MUTED, align="c")
    for k, c in enumerate(C3):
        text(s, vals[k], x0 + 0.4 + k * 1.87, 6.1, 1.87, 0.7, size=32, bold=True, color=CC[c], align="c")


# 12. Robustness
fr_, sg_ = m3("Friction range held within 3 deg and 1 m (% of design)"), m3("Peak barsigma(S)")
s = new_slide("Backup: robustness",
              f"Friction: plant friction swept, design fixed. LQI and PID hold {fr_[0].replace('-', ' to ')}% (within 3 deg and 1 m); Stanford holds the target only near the design value. Recovery: {roa_tot} start points on the nonlinear model; LQI and PID return from all {roa_tot} tested points, Stanford from {roa_n['Stanford']}. Sensitivity: peak largest singular value of S {sg_[0]} / {sg_[1]} / {sg_[2]}; LQI with full state {max(json.load(open('results/frequency.json'))['LQI, full state']['sigma_S']):.2f}, so the observer costs margin.")
for k, (nm, head) in enumerate((("rob_mu", "friction mismatch"), ("rob_roa", "recovery, Stanford"), ("rob_sigma", "sensitivity"))):
    x = 0.45 + k * 4.2
    text(s, head, x, 1.25, 4.05, 0.5, size=22, bold=True, align="c"); pic(s, nm, x, 1.8, w=4.05)
lo, hi = fr_[0].split("-")
text(s, f"LQI, PID: {lo} to {hi}%", 0.45, 5.9, 4.05, 0.5, size=20, bold=True, color=LQI, align="c")
text(s, "Stanford: near design only", 0.45, 6.4, 4.05, 0.5, size=20, bold=True, color=STAN, align="c")
text(s, f"LQI, PID: {roa_n['LQI']} of {roa_tot}", 4.65, 5.9, 4.05, 0.5, size=20, bold=True, color=LQI, align="c")
text(s, f"Stanford: {roa_n['Stanford']}", 4.65, 6.4, 4.05, 0.5, size=20, bold=True, color=STAN, align="c")
text(s, "peak", 8.85, 5.9, 4.05, 0.5, size=18, color=MUTED, align="c")
for k, c in enumerate(C3):
    text(s, sg_[k], 8.85 + k * 1.35, 6.3, 1.35, 0.6, size=28, bold=True, color=CC[c], align="c")


s = new_slide("Backup: weight comparison", f"Gains from the Riccati equation on the augmented system (A_a, B_a). Identity weights rejected: slowest pole {slow_identity:.4f}. Normalized weights: steering 5 deg, drive force as listed. 500 N chosen: lower sensitivity peak than 1000 N and no time at the drive limit; faster than 300 N.")
rows = [["drive weight", "slowest pole", "peak σ(S)", "angle settling (s)", "peak F_{xR} (N)"],
        ["identity", f"{slow_identity:.4f}".replace("-", MINUS), MINUS, MINUS, MINUS]]
for r in WTS:
    rows.append([r["drive force weight (largest acceptable deviation)"].replace(" (main)", ""), txtnum(r["slowest pole 1/s"]), r["peak sigma(S) with observer"], r["angle step settling s"], r["angle step peak FxR N"]])
table(s, 0.6, 1.6, [2.6, 2.4, 2.2, 2.9, 2.4], rows, hi_row=3)
strip(s, 0.6, 5.0, "weights", [(f"identity: pole {slow_identity:.4f}".replace("-", MINUS), "rejected", None, 3.6), ("1000 N", "alt", None, 1.3), ("500 N", "chosen", LQI, 1.2), ("300 N", "alt", None, 1.2)], lw=1.3)
box(s, "", 0.6, 5.85, 12.2, 0.65, fill=LIGHT)
text(s, "Riccati:   P A_{a} + A_{a}^{T} P − P B_{a} Q_{u}^{−1} B_{a}^{T} P + Q = 0        [L_{I}  L] = −Q_{u}^{−1} B_{a}^{T} P", 0.75, 5.85, 11.9, 0.65, size=20, bold=True, anchor="m", align="c")

s = new_slide("Backup: PID pairings", f"Relative gain array near 0.42 / 0.58, so the pairing is not obvious. Same quadratic cost as the LQI from the same initial condition: A {g['pid']['A']['J']:.2f}, B {g['pid']['B']['J']:.2f}, static decoupler {g['pid']['D']['J']:.2f}, LQI {g['lqi_cost_same_ic']:.2f}. Pairing B: steering from R, drive force from beta. Decoupler hits the drive limit on the angle step.")
rows = [["", "cost", "angle settling (s)", "overshoot (%)", "peak F_{xR} (N)"]]
for key, lab, vk in (("A", "pairing A: δ from β", "PID pairing A"), ("B", "pairing B: δ from R", "PID pairing B (main PID)"), ("D", "static decoupler", "PID static decoupler")):
    v = VAR[vk]; rows.append([lab, f"{g['pid'][key]['J']:.2f}", v["settling s"], v["overshoot %"], v["peak FxR N"]])
rows.append(["LQI", f"{g['lqi_cost_same_ic']:.2f}", VAR["LQI with reference feedforward (main)"]["settling s"], VAR["LQI with reference feedforward (main)"]["overshoot %"], VAR["LQI with reference feedforward (main)"]["peak FxR N"]])
table(s, 0.6, 1.6, [3.7, 1.3, 2.7, 2.2, 2.2], rows, hi_row=2)
box(s, "pairing B chosen", 0.6, 5.2, 3.0, 0.65, fill=PID, color=WHITE, bold=True)

s = new_slide("Backup: eigenvalue sweep", f"Design-point LQI gains applied to the linearization at every equilibrium on the grid. Inside the allowed region (black outline) the slowest pole stays between {num(sweep_best)} and {num(sweep_worst)} 1/s. One fixed LTI design is stable over the whole allowed region; gain scheduling not needed for stability.")
pic(s, "eig_sweep", 0.6, 1.4, w=8.2)
text(s, f"{num(sweep_best)} to {num(sweep_worst)}", 9.2, 2.0, 3.8, 0.8, size=32, bold=True, color=LQI)
text(s, "slowest pole inside the allowed region (1/s)", 9.2, 2.8, 3.6, 0.9, size=18, color=MUTED)
box(s, "fixed gains, stable", 9.2, 4.2, 3.3, 0.7, fill=GOOD, color=WHITE, bold=True)

s = new_slide("Backup: observer speed", f"Fast poles {', '.join(num(p_, 0) for p_ in obs_poles)}; slow poles {', '.join(num(p_, 0) for p_ in obs_slow)}. Sensor noise rms error after convergence: fast {est_rms('main_fast_d'):.3f} deg, slow {est_rms('main_slow_d'):.3f} deg. Fast passes more noise but both are small; fast chosen so the observer stays ahead of the controller.")
pic(s, "obs_fast_slow", 0.6, 1.4, w=8.2)
text(s, f"{est_rms('main_fast_d'):.3f} deg", 9.2, 2.0, 3.8, 0.8, size=32, bold=True, color=LQI); text(s, "noise rms, fast", 9.2, 2.75, 3.6, 0.45, size=18, color=MUTED)
text(s, f"{est_rms('main_slow_d'):.3f} deg", 9.2, 3.6, 3.8, 0.8, size=32, bold=True, color=STAN); text(s, "noise rms, slow", 9.2, 4.35, 3.6, 0.45, size=18, color=MUTED)

s = new_slide("Backup: Stanford, true states", f"Stanford controller fed the true state instead of the observer estimate: recovers from {roa_true} of {roa_tot} start points, against {roa_n['Stanford']} with the observer. Its limits come from the structure (no integral action, table targets), not from the estimator.")
pic(s, "stanford_true", 1.85, 1.5, w=9.6)

s = new_slide("Backup: wind test", f"800 N wind fixed to the ground: the car turns through it, so the disturbance is periodic in the car frame (period about 9.7 s). Not rejected by integral action. Peak drift-angle error: LQI {wind[0]}, Stanford {wind[1]}, PID {wind[2]} deg. PID is best here.")
pic(s, "wind", 0.5, 1.4, w=8.6)
text(s, "peak error (deg)", 9.5, 1.6, 3.4, 0.45, size=18, color=MUTED)
for k, c in enumerate(C3):
    text(s, c, 9.5, 2.2 + k * 1.3, 3.4, 0.45, size=20, bold=True, color=CC[c]); text(s, wind[k], 9.5, 2.6 + k * 1.3, 3.4, 0.7, size=36, bold=True, color=CC[c])

if os.path.exists(VIDEO):
    s = new_slide("Backup: recorded demo", "30 s recording of the viewer, preset 5: LQI (solid car) against Stanford (second car). Use if the site or Wi-Fi fails.")
    s.shapes.add_movie(VIDEO, Inches(1.67), Inches(1.3), Inches(10.0), Inches(5.625), poster_frame_image=POSTER if os.path.exists(POSTER) else None, mime_type="video/mp4")

os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)
for rel in prs.part.rels.values():
    if rel.reltype.endswith("/presProps"):
        blob = rel.target_part.blob
        if b"showMediaCtrls" not in blob:
            ext = b'<p:ext uri="{2FDB2607-1784-4EEB-B798-7EB5836EED8A}"><p14:showMediaCtrls xmlns:p14="http://schemas.microsoft.com/office/powerpoint/2010/main" val="0"/></p:ext>'
            if b"</p:extLst>" in blob: blob = blob.replace(b"</p:extLst>", ext + b"</p:extLst>", 1)
            else: blob = blob.replace(b"</p:presentationPr>", b"<p:extLst>" + ext + b"</p:extLst></p:presentationPr>")
            rel.target_part._blob = blob
ONLY = os.environ.get("ONLY_SLIDES")
if ONLY:
    keep = {int(k) for k in ONLY.split(",")}; ids = prs.slides._sldIdLst
    for k, sid in reversed(list(enumerate(list(ids), start=1))):
        if k not in keep:
            prs.part.drop_rel(sid.rId); ids.remove(sid)
cp = prs.core_properties
cp.author = cp.last_modified_by = "Tejas James"; cp.title = "Automated Drift Control on a Skid Pad"; cp.comments = ""
prs.save(OUT)
print("wrote", OUT, "with", len(prs.slides), "slides")
print("Morph steps to test in PowerPoint:")
for n, what in MORPH_SLIDES:
    print(f"  slide {n - 1} -> {n}: {what}")
