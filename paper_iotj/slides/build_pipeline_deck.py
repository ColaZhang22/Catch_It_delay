#!/usr/bin/env python3
"""Build the Chinese walkthrough deck of the edge -> cloud pipeline (Fig. 5 episode).

Every number on the slides is read from the evaluation outputs listed below, so
the deck shows the same run as Fig. 5 of the paper (test episode seed 100002,
tau = 0.95, no prior, ideal link). Needs python-pptx, numpy and Pillow:

    pip install python-pptx numpy pillow
    python paper_iotj/slides/build_pipeline_deck.py

Inputs (read only)
    outputs/pipeline_eval/episode100002_tau0.95_noprior.npz     frames + edge softmax (Fig. 5)
    outputs/pipeline_eval/configs/tau0.95_noprior_r2_steps.npz  per-step log of that run
    outputs/pipeline_eval/capacity_stats.json                   Table VII / Fig. 7
Outputs
    paper_iotj/slides/assets/*.png
    paper_iotj/slides/pipeline_walkthrough.pptx
"""
from __future__ import annotations

import copy
import io
import json
import math
import os
import re
import uuid
import zipfile

import numpy as np
from lxml import etree
from PIL import Image, ImageDraw
from pptx import Presentation
from pptx.chart.data import CategoryChartData, XyChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import (XL_AXIS_CROSSES, XL_CHART_TYPE, XL_LABEL_POSITION,
                             XL_LEGEND_POSITION, XL_MARKER_STYLE, XL_TICK_MARK)
from pptx.enum.dml import MSO_LINE_DASH_STYLE, MSO_THEME_COLOR
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE, PP_PLACEHOLDER
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
RES = os.path.join(ROOT, "outputs", "pipeline_eval")
EP = os.path.join(RES, "episode100002_tau0.95_noprior.npz")
STEPS = os.path.join(RES, "configs", "tau0.95_noprior_r2_steps.npz")
CAPS = os.path.join(RES, "capacity_stats.json")
ASSETS = os.path.join(HERE, "assets")
OUT = os.path.join(HERE, "pipeline_walkthrough.pptx")
SEED = 100002

# system constants (paper Sec. III-IV, eval_pipeline.py, models_measure.py)
N_SIDE, P = 14, 16
PATCH_B = P * P * 3 + P * P * 2 + 1          # 1281
STATE_B = 24 * 4 + 3 * 4                      # 108
FULL_B = N_SIDE * N_SIDE * PATCH_B + STATE_B  # 251184
DT_MS = 40.0
FOCAL = 112.0 / math.tan(math.radians(29.0))
TAU = 0.95

# palette: the paper's figure colors (make_figures.py S1/S2/S3) + a message purple
HEX = dict(ink="1B1F27", ink2="4A4F59", panel="F3F4F6", white="FFFFFF",
           blue="2A78D6", orange="EB6834", green="1BAF7A", purple="7C5CD6",
           policy="3D4350", muted="6B717B", grid="D9DCE1",
           navy="13213A", navy2="22324F", navy_text="C9D3E3", navy_kicker="8FB8F0")
THEME_COLORS = dict(dk1=HEX["ink"], lt1=HEX["white"], dk2=HEX["ink2"], lt2=HEX["panel"],
                    accent1=HEX["blue"], accent2=HEX["orange"], accent3=HEX["green"],
                    accent4=HEX["purple"], accent5=HEX["policy"], accent6=HEX["muted"],
                    hlink=HEX["blue"], folHlink=HEX["purple"])
T = MSO_THEME_COLOR
TC = {  # name -> (theme slot, brightness)
    "ink": (T.TEXT_1, 0), "ink2": (T.TEXT_2, 0), "white": (T.BACKGROUND_1, 0),
    "panel": (T.BACKGROUND_2, 0), "grid": (T.BACKGROUND_2, -0.12), "muted": (T.ACCENT_6, 0),
    "blue": (T.ACCENT_1, 0), "blue_t": (T.ACCENT_1, 0.88), "blue_d": (T.ACCENT_1, -0.3),
    "orange": (T.ACCENT_2, 0), "orange_t": (T.ACCENT_2, 0.88), "orange_d": (T.ACCENT_2, -0.3),
    "green": (T.ACCENT_3, 0), "green_t": (T.ACCENT_3, 0.85), "green_d": (T.ACCENT_3, -0.35),
    "purple": (T.ACCENT_4, 0), "purple_t": (T.ACCENT_4, 0.85), "purple_d": (T.ACCENT_4, -0.3),
    "policy": (T.ACCENT_5, 0), "policy_t": (T.ACCENT_5, 0.85),
}
STEP_KIND = {1: "edge", 2: "edge", 3: "edge", 4: "edge", 5: "edge", 6: "link", 7: "meas",
             8: "meas", 9: "ekf", 10: "ekf", 11: "policy", 12: "link"}
KC = {"edge": "blue", "link": "purple", "meas": "orange", "ekf": "green", "policy": "policy"}
ALL = list(range(1, 13))

# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #
E = dict(np.load(EP))
_s = np.load(STEPS)
_m = _s["seed"] == SEED
S = {k: _s[k][_m] for k in _s.files}
_o = np.argsort(S["step"])
S = {k: v[_o] for k, v in S.items()}
assert np.array_equal(S["K"].astype(int), E["K"].astype(int)), "log is not the Fig. 5 run"
since = E["since"].astype(int)
REL = int(np.flatnonzero(since == 0)[0])
HELD = int(np.flatnonzero(since == -1)[5])
NSTEP = len(since)


def st(t):
    """frame index of control step t since release"""
    return REL + t


K2 = st(2)
w2, c2 = E["w_sel"][K2], E["counts"][K2]
o2 = np.argsort(-w2)
cum2 = np.cumsum(w2[o2])
k2 = int(E["K"][K2])
tx2 = [int(i) for i in o2[:k2]]                     # transmission order
B2 = PATCH_B * k2 + STATE_B
obj2 = [int(i) for i in np.flatnonzero(c2 > 0)]
npix2 = int(c2.sum())
wm2 = {i: float(E["w_meas"][K2][i]) for i in tx2}
caps = json.load(open(CAPS))["capacity"]


def f3(x):
    return f"{x:.3f}"


def mm(x):
    return f"{abs(x) * 1000:.0f}"


# --------------------------------------------------------------------------- #
# images (real frames of the episode)
# --------------------------------------------------------------------------- #
GREEN, BLUE, ORANGE = (27, 175, 122), (42, 120, 214), (235, 104, 52)


def glow(k, floor=-4.0):
    w = E["w_sel"][k]
    g = np.clip((np.log10(np.maximum(w, 10 ** floor)) - floor) / -floor, 0, 1)
    gp = np.kron(g.reshape(N_SIDE, N_SIDE), np.ones((P, P)))
    fr = E["rgb"][k].astype(np.float32) / 255
    lit = fr * (0.22 + 0.78 * gp)[..., None] + (gp ** 2.2)[..., None] * \
        np.array([0.98, 0.70, 0.22]) * 0.40
    return np.clip(lit, 0, 1)


def to_img(a):
    a = np.asarray(a)
    if a.dtype != np.uint8:
        a = (np.clip(a, 0, 1) * 255).astype(np.uint8)
    return Image.fromarray(a)


def up(img, s):
    return img.resize((img.width * s, img.height * s), Image.NEAREST)


def dashed_rect(d, x0, y0, x1, y1, col, w, dash):
    for (a, b, c_, e) in ((x0, y0, x1, y0), (x1, y0, x1, y1), (x1, y1, x0, y1), (x0, y1, x0, y0)):
        L = math.hypot(c_ - a, e - b)
        n = max(int(L // (2 * dash)), 1)
        for j in range(n + 1):
            t0, t1 = 2 * j * dash / L, min((2 * j + 1) * dash / L, 1.0)
            if t0 >= 1:
                break
            d.line([(a + (c_ - a) * t0, b + (e - b) * t0), (a + (c_ - a) * t1, b + (e - b) * t1)],
                   fill=col, width=w)


def boxes(img, k, s, lw, only_obj=False):
    d = ImageDraw.Draw(img)
    sel, cnt = E["sel"][k], E["counts"][k]
    for idx in range(N_SIDE * N_SIDE):
        r, c = divmod(idx, N_SIDE)
        x0, y0 = c * P * s, r * P * s
        x1, y1 = x0 + P * s - 1, y0 + P * s - 1
        if only_obj:
            if cnt[idx] > 0:
                d.rectangle([x0, y0, x1, y1], outline=GREEN, width=lw)
        elif sel[idx]:
            d.rectangle([x0, y0, x1, y1], outline=GREEN if cnt[idx] > 0 else BLUE, width=lw)
        elif cnt[idx] > 0:
            dashed_rect(d, x0 + lw / 2, y0 + lw / 2, x1 - lw / 2, y1 - lw / 2, ORANGE, lw, 3 * lw)
    return img


def grid(img, step, alpha=95, width=2):
    ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    for v in range(step, img.width, step):
        d.line([(v, 0), (v, img.height)], fill=(255, 255, 255, alpha), width=width)
        d.line([(0, v), (img.width, v)], fill=(255, 255, 255, alpha), width=width)
    return Image.alpha_composite(img.convert("RGBA"), ov).convert("RGB")


def make_assets():
    os.makedirs(ASSETS, exist_ok=True)
    A = {}
    # frame + patch grid, object patches outlined
    im = grid(up(to_img(E["rgb"][K2]), 4), 64)
    A["frame"] = boxes(im, K2, 4, 5, only_obj=True)
    # 56x56 thumbnail (4x4 average pooling), shown with the same grid
    th = E["rgb"][K2].reshape(56, 4, 56, 4, 3).mean((1, 3)).astype(np.uint8)
    A["thumb"] = boxes(grid(up(to_img(th), 16), 64), K2, 4, 5, only_obj=True)
    # edge softmax as glow + sent patches
    A["glow2"] = boxes(up(to_img(glow(K2)), 4), K2, 4, 5)
    # zoom on the 2x2 object block (rows 4-5, cols 8-9)
    rs, cs = sorted({i // N_SIDE for i in obj2}), sorted({i % N_SIDE for i in obj2})
    assert len(rs) == 2 and len(cs) == 2
    crop = E["rgb"][K2][rs[0] * P:(rs[1] + 1) * P, cs[0] * P:(cs[1] + 1) * P]
    z = up(to_img(crop), 20)
    d = ImageDraw.Draw(z)
    d.line([(320, 0), (320, 640)], fill=(255, 255, 255), width=3)
    d.line([(0, 320), (640, 320)], fill=(255, 255, 255), width=3)
    for idx in obj2:
        r, c = divmod(idx, N_SIDE)
        x0, y0 = (c - cs[0]) * 320, (r - rs[0]) * 320
        if idx in tx2:
            d.rectangle([x0 + 4, y0 + 4, x0 + 315, y0 + 315], outline=GREEN, width=8)
        else:
            dashed_rect(d, x0 + 8, y0 + 8, x0 + 311, y0 + 311, ORANGE, 8, 22)
    A["zoom2"] = z
    # transmitted patches of t=2, raw RGB
    for idx in tx2:
        r, c = divmod(idx, N_SIDE)
        A[f"patch{idx}"] = up(to_img(E["rgb"][K2][r * P:(r + 1) * P, c * P:(c + 1) * P]), 12)
    # episode strip (the frames of Fig. 5)
    for name, k in PICKS:
        A[f"ep_{name}"] = boxes(up(to_img(glow(k)), 2), k, 2, 3)
    # crops for the three budget cases
    for name, t, (r0, c0), n in (("k1", 10, (2, 7), 5), ("k4", 4, (1, 6), 5)):
        g = boxes(up(to_img(glow(st(t))), 4), st(t), 4, 5)
        A[f"case_{name}"] = g.crop((c0 * 64, r0 * 64, (c0 + n) * 64, (r0 + n) * 64))
    A["case_k0"] = boxes(up(to_img(glow(st(19))), 2), st(19), 2, 3)
    paths = {}
    for k, im in A.items():
        p = os.path.join(ASSETS, f"{k}.png")
        im.save(p)
        paths[k] = p
    return paths


PICKS = [("held", HELD)] + [(f"t{t}", st(t)) for t in (0, 2, 4, 10, 17, 19, 27)]

# --------------------------------------------------------------------------- #
# pptx helpers
# --------------------------------------------------------------------------- #
TOK = re.compile(r"(\*\*|_\{[^}]*\}|\^\{[^}]*\})")


def parse_runs(s):
    out, bold = [], False
    for part in TOK.split(s):
        if not part:
            continue
        if part == "**":
            bold = not bold
        elif part.startswith("_{"):
            out.append((part[2:-1], {"bold": bold, "baseline": -25000}))
        elif part.startswith("^{"):
            out.append((part[2:-1], {"bold": bold, "baseline": 30000}))
        else:
            out.append((part, {"bold": bold}))
    return out


def set_color(cf, c):
    if c in TC:
        slot, b = TC[c]
        cf.theme_color = slot
        if b:
            cf.brightness = b
    else:
        cf.rgb = RGBColor.from_string(HEX.get(c, c))


def set_name(shape, name, descr=None):
    cnv = shape._element[0][0]
    cnv.set("name", name)
    if descr:
        cnv.set("descr", descr)


def set_bullet(p):
    pPr = p._p.get_or_add_pPr()
    pPr.set("marL", str(int(Inches(0.22))))
    pPr.set("indent", str(-int(Inches(0.22))))
    for tag in ("a:buNone", "a:buChar", "a:buAutoNum", "a:buFont"):
        for e in pPr.findall(qn(tag)):
            pPr.remove(e)
    etree.SubElement(pPr, qn("a:buFont")).set("typeface", "Arial")
    etree.SubElement(pPr, qn("a:buChar")).set("char", "•")


def fill_tf(tf, paras, size=14, color="ink", align="l", anchor="t", margin=(0, 0, 0, 0),
            spacing=None, after=0, bold=False, cell=False):
    if not cell:
        tf.word_wrap = True
        tf.auto_size = MSO_AUTO_SIZE.NONE
        tf.margin_left, tf.margin_top, tf.margin_right, tf.margin_bottom = \
            [Inches(v) for v in margin]
        tf.vertical_anchor = {"t": MSO_ANCHOR.TOP, "m": MSO_ANCHOR.MIDDLE,
                              "b": MSO_ANCHOR.BOTTOM}[anchor]
    if isinstance(paras, (str, tuple)):
        paras = [paras]
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        po = {}
        if isinstance(para, dict):
            po, para = para, para["t"]
        p.alignment = {"l": PP_ALIGN.LEFT, "c": PP_ALIGN.CENTER,
                       "r": PP_ALIGN.RIGHT}[po.get("align", align)]
        if po.get("spacing", spacing):
            p.line_spacing = po.get("spacing", spacing)
        p.space_after = Pt(po.get("after", after))
        if po.get("before"):
            p.space_before = Pt(po["before"])
        if po.get("bullet"):
            set_bullet(p)
        segs = para if isinstance(para, list) else [para]
        for seg in segs:
            text, o = (seg if isinstance(seg, tuple) else (seg, {}))
            for t, ro in parse_runs(text):
                r = p.add_run()
                r.text = t
                f = r.font
                f.size = Pt(o.get("size", po.get("size", size)))
                f.bold = bool(ro.get("bold") or o.get("bold", po.get("bold", bold)))
                if o.get("italic"):
                    f.italic = True
                set_color(f.color, o.get("color", po.get("color", color)))
                f._rPr.set("lang", "zh-CN")
                if ro.get("baseline"):
                    f._rPr.set("baseline", str(ro["baseline"]))


def add_text(slide, x, y, w, h, paras, name=None, **kw):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    fill_tf(tb.text_frame, paras, **kw)
    if name:
        set_name(tb, name)
    return tb


def add_shape(slide, x, y, w, h, fill="white", line=None, lw=1.0, dash=False,
              shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.08, name=None):
    s = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        s.adjustments[0] = min(0.5, radius / max(min(w, h), 1e-3))
    if fill is None:
        s.fill.background()
    else:
        s.fill.solid()
        set_color(s.fill.fore_color, fill)
    if line is None:
        s.line.fill.background()
    else:
        set_color(s.line.color, line)
        s.line.width = Pt(lw)
        if dash:
            s.line.dash_style = MSO_LINE_DASH_STYLE.DASH
    s.shadow.inherit = False
    if name:
        set_name(s, name)
    return s


def box_text(slide, x, y, w, h, paras, fill="white", line=None, lw=1.0, dash=False,
             radius=0.08, name=None, shape=MSO_SHAPE.ROUNDED_RECTANGLE, pad=0.12, **kw):
    s = add_shape(slide, x, y, w, h, fill=fill, line=line, lw=lw, dash=dash, radius=radius,
                  name=name, shape=shape)
    kw.setdefault("margin", (pad, pad * 0.7, pad, pad * 0.7))
    fill_tf(s.text_frame, paras, **kw)
    return s


def add_arrow(slide, x1, y1, x2, y2, color="ink2", lw=1.5, dash=False, head=True, tail=False,
              name=None):
    c = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1),
                                   Inches(x2), Inches(y2))
    set_color(c.line.color, color)
    c.line.width = Pt(lw)
    if dash:
        c.line.dash_style = MSO_LINE_DASH_STYLE.DASH
    ln = c.line._get_or_add_ln()
    if tail:
        e = etree.SubElement(ln, qn("a:headEnd"))
        e.set("type", "triangle"), e.set("w", "med"), e.set("len", "med")
    if head:
        e = etree.SubElement(ln, qn("a:tailEnd"))
        e.set("type", "triangle"), e.set("w", "med"), e.set("len", "med")
    if name:
        set_name(c, name)
    return c


def add_line(slide, x1, y1, x2, y2, color="grid", lw=1.0, dash=False, name=None):
    return add_arrow(slide, x1, y1, x2, y2, color=color, lw=lw, dash=dash, head=False, name=name)


def badge(slide, x, y, d, label, fill, size=12, color="white"):
    s = add_shape(slide, x, y, d, d, fill=fill, shape=MSO_SHAPE.OVAL, name=f"badge {label}")
    fill_tf(s.text_frame, [str(label)], size=size, color=color, align="c", anchor="m", bold=True)
    return s


def add_pic(slide, path, x, y, w, h, alt, line=None):
    pic = slide.shapes.add_picture(path, Inches(x), Inches(y), Inches(w), Inches(h))
    set_name(pic, os.path.basename(path), alt)
    if line:
        set_color(pic.line.color, line)
        pic.line.width = Pt(0.75)
    return pic


def tracker(slide, active):
    d, gap, gg = 0.23, 0.035, 0.13
    x = 12.83 - (12 * d + 11 * gap + 3 * gg)
    pos = {}
    for n in ALL:
        if n in (6, 7, 12):
            x += gg
        pos[n] = x
        x += d + gap
    for n in ALL:
        kind = STEP_KIND[n]
        on = n in active
        s = add_shape(slide, pos[n], 0.57, d, d, fill=KC[kind] if on else "white",
                      line=KC[kind] if on else "grid", lw=0.75, shape=MSO_SHAPE.OVAL,
                      name=f"tracker {n}")
        fill_tf(s.text_frame, [str(n)], size=10, color="white" if on else "muted",
                align="c", anchor="m", bold=True)
    for text, a, b, col, ext in (("端侧", 1, 5, "blue_d", 0), ("上行", 6, 6, "purple_d", 0.1),
                                 ("云端", 7, 11, "orange_d", 0), ("下行", 12, 12, "purple_d", 0.1)):
        add_text(slide, pos[a] - ext, 0.29, pos[b] + d - pos[a] + 2 * ext, 0.26, [text], size=10,
                 color=col, align="c", name=f"tracker label {text}")


def caption(slide, text, y=7.0):
    add_text(slide, 0.5, y, 11.2, 0.32, [text], size=10, color="muted", name="source caption")


def chart_fonts(ch, size=12):
    ch.font.size = Pt(size)
    set_color(ch.font.color, "ink2")
    defRPr = ch._chartSpace.find(qn("c:txPr")).find(".//" + qn("a:defRPr"))
    for tag, face in (("a:latin", "+mn-lt"), ("a:ea", "+mn-ea")):
        el = defRPr.find(qn(tag))
        if el is None:
            el = etree.SubElement(defRPr, qn(tag))
        el.set("typeface", face)


def chart_title(ch, text, size=13):
    ch.has_title = True
    tf = ch.chart_title.text_frame
    tf.text = text
    r = tf.paragraphs[0].runs[0]
    r.font.size = Pt(size)
    r.font.bold = True
    set_color(r.font.color, "ink")


def style_axes(ch, vmin=None, vmax=None, major=None, fmt=None, vtitle=None, ctitle=None, size=11):
    va = ch.value_axis
    if vmin is not None:
        va.minimum_scale = vmin
    if vmax is not None:
        va.maximum_scale = vmax
    if major:
        va.major_unit = major
    va.has_major_gridlines = True
    va.major_gridlines.format.line.color.rgb = RGBColor.from_string(HEX["grid"])
    va.major_gridlines.format.line.width = Pt(0.75)
    va.format.line.fill.background()
    va.major_tick_mark = XL_TICK_MARK.NONE
    va.minor_tick_mark = XL_TICK_MARK.NONE
    va.tick_labels.font.size = Pt(size)
    set_color(va.tick_labels.font.color, "muted")
    if fmt:
        va.tick_labels.number_format = fmt
        va.tick_labels.number_format_is_linked = False
    ca = ch.category_axis
    ca.format.line.color.rgb = RGBColor.from_string("B8BDC5")
    ca.major_tick_mark = XL_TICK_MARK.NONE
    ca.minor_tick_mark = XL_TICK_MARK.NONE
    ca.tick_labels.font.size = Pt(size)
    set_color(ca.tick_labels.font.color, "muted")
    for ax, t in ((va, vtitle), (ca, ctitle)):
        if t:
            ax.has_title = True
            ax.axis_title.text_frame.text = t
            r = ax.axis_title.text_frame.paragraphs[0].runs[0]
            r.font.size = Pt(size)
            r.font.bold = False
            set_color(r.font.color, "ink2")


TS = [int(k) - REL for k in range(NSTEP)]     # control steps since release


def xy_chart(slide, x, y, w, h, series, name, fmt="0.000"):
    """native XY chart over the episode's steps; series = [(name, ys), ...] with len(ys) =
    NSTEP and None where a series has no point. Every series spans the full x range:
    LibreOffice misreads XY series whose x ranges differ in length (it drew only the last)."""
    cd = XyChartData()
    for nm, ys in series:
        se = cd.add_series(nm, number_format=fmt)
        for a, b in zip(TS, ys):
            se.add_data_point(a, None if b is None else round(float(b), 4))
    gf = slide.shapes.add_chart(XL_CHART_TYPE.XY_SCATTER_LINES, Inches(x), Inches(y),
                                Inches(w), Inches(h), cd)
    set_name(gf, name)
    ch = gf.chart
    chart_fonts(ch)
    return ch


def style_xy_axes(ch, ymin, ymax, ymajor, yfmt, xtitle=None, ytitle=None, size=11):
    style_axes(ch, vmin=ymin, vmax=ymax, major=ymajor, fmt=yfmt, vtitle=ytitle, ctitle=xtitle,
               size=size)
    xa = ch.category_axis                      # the x value axis of an XY chart
    xa.minimum_scale, xa.maximum_scale, xa.major_unit = TS[0], TS[-1], 5
    xa.has_major_gridlines = False
    xa.tick_labels.number_format = "0"
    xa.tick_labels.number_format_is_linked = False
    ch.value_axis.crosses = XL_AXIS_CROSSES.MINIMUM   # x axis along the bottom
    xa.crosses = XL_AXIS_CROSSES.MINIMUM              # y axis along the left edge


def style_line(s, color, width=2.25, dash=False, marker=None, msize=7, noline=False):
    s.smooth = False
    if noline:
        s.format.line.fill.background()
    else:
        set_color(s.format.line.color, color)
        s.format.line.width = Pt(width)
        if dash:
            s.format.line.dash_style = MSO_LINE_DASH_STYLE.DASH
    if marker is None:
        s.marker.style = XL_MARKER_STYLE.NONE
    else:
        s.marker.style = marker
        s.marker.size = msize
        s.marker.format.fill.solid()
        set_color(s.marker.format.fill.fore_color, color)
        set_color(s.marker.format.line.color, "white")
        s.marker.format.line.width = Pt(0.75)


def legend(ch, pos=XL_LEGEND_POSITION.TOP, size=11):
    ch.has_legend = True
    ch.legend.position = pos
    ch.legend.include_in_layout = False
    ch.legend.font.size = Pt(size)


def cell_border(cell, side, color="D9DCE1", w=0.75):
    tcPr = cell._tc.get_or_add_tcPr()
    tag = qn("a:ln" + side)
    old = tcPr.find(tag)
    if old is not None:
        tcPr.remove(old)
    ln = etree.Element(tag, w=str(int(Pt(w))), cap="flat", cmpd="sng", algn="ctr")
    sf = etree.SubElement(ln, qn("a:solidFill"))
    etree.SubElement(sf, qn("a:srgbClr")).set("val", color)
    etree.SubElement(ln, qn("a:prstDash")).set("val", "solid")
    order = ["L", "R", "T", "B"]
    later = [qn("a:ln" + s) for s in order[order.index(side) + 1:]] + \
        [qn(t) for t in ("a:lnTlToBr", "a:lnBlToTr", "a:cell3D", "a:noFill", "a:solidFill",
                         "a:gradFill", "a:blipFill", "a:pattFill", "a:grpFill", "a:headers",
                         "a:extLst")]
    for ch in tcPr:
        if ch.tag in later:
            ch.addprevious(ln)
            return
    tcPr.append(ln)


def add_table(slide, x, y, col_w, header, rows, row_h=0.4, size=12, name="table",
              head_fill="policy", fills=None, aligns=None):
    nr, nc = len(rows) + 1, len(header)
    gf = slide.shapes.add_table(nr, nc, Inches(x), Inches(y), Inches(sum(col_w)),
                                Inches(row_h * nr))
    set_name(gf, name)
    tbl = gf.table
    tblPr = tbl._tbl.tblPr
    sid = tblPr.find(qn("a:tableStyleId"))
    if sid is None:
        sid = etree.SubElement(tblPr, qn("a:tableStyleId"))
    sid.text = "{2D5ABB26-0587-4C30-8999-92F81FD0307C}"       # No Style, No Grid
    tbl.first_row = True
    tbl.horz_banding = False
    for i, cw in enumerate(col_w):
        tbl.columns[i].width = Inches(cw)
    for r in range(nr):
        tbl.rows[r].height = Inches(row_h)
    for r in range(nr):
        for c in range(nc):
            cell = tbl.cell(r, c)
            cell.margin_left = cell.margin_right = Inches(0.08)
            cell.margin_top = cell.margin_bottom = Inches(0.03)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            text = header[c] if r == 0 else rows[r - 1][c]
            al = (aligns[c] if aligns else "l")
            if r == 0:
                fill_tf(cell.text_frame, [text], size=size, color="white", bold=True, align=al,
                        cell=True)
                cell.fill.solid()
                set_color(cell.fill.fore_color, head_fill)
            else:
                fill_tf(cell.text_frame, [text], size=size, color="ink", align=al, cell=True)
                f = fills(r - 1, c) if fills else None
                if f:
                    cell.fill.solid()
                    set_color(cell.fill.fore_color, f)
                else:
                    cell.fill.background()
                cell_border(cell, "B")
    return tbl


def add_slide_number(slide):
    for ph in slide.slide_layout.placeholders:
        if ph.placeholder_format.type == PP_PLACEHOLDER.SLIDE_NUMBER:
            el = copy.deepcopy(ph._element)
            ids = [int(e.get("id")) for e in slide.shapes._spTree.iter(qn("p:cNvPr"))]
            el.find(".//" + qn("p:cNvPr")).set("id", str(max(ids + [1]) + 1))
            spPr = el.find(qn("p:spPr"))
            for x in list(spPr):
                spPr.remove(x)
            slide.shapes._spTree.append(el)
            return


# --------------------------------------------------------------------------- #
# deck skeleton: 16:9, theme fonts/colors, title-only layout with slide number
# --------------------------------------------------------------------------- #
def setup():
    prs = Presentation()
    fx = 13.333 / 10.0
    prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
    for t in [prs.slide_master] + list(prs.slide_layouts):
        for sh in t.placeholders:
            if sh._element.spPr.find(qn("a:xfrm")) is not None:
                sh.left, sh.width = int(sh.left * fx), int(sh.width * fx)
    # master title style: 36 pt bold, left aligned
    ts = prs.slide_master._element.find(qn("p:txStyles")).find(qn("p:titleStyle"))
    lvl1 = ts.find(qn("a:lvl1pPr"))
    lvl1.set("algn", "l")
    dr = lvl1.find(qn("a:defRPr"))
    dr.set("sz", "3600")
    dr.set("b", "1")
    lay_title, lay_tonly = prs.slide_layouts[0], prs.slide_layouts[5]
    for ph in lay_tonly.placeholders:
        pt = ph.placeholder_format.type
        if pt == PP_PLACEHOLDER.TITLE:
            ph.left, ph.top, ph.width, ph.height = Inches(0.5), Inches(0.3), Inches(8.55), Inches(0.85)
            ph.text_frame.vertical_anchor = MSO_ANCHOR.MIDDLE
        elif pt == PP_PLACEHOLDER.SLIDE_NUMBER:
            ph.left, ph.top, ph.width, ph.height = Inches(11.83), Inches(7.0), Inches(1.0), Inches(0.32)
            p = ph._element.find(".//" + qn("a:p"))
            pPr = p.find(qn("a:pPr"))
            if pPr is None:
                pPr = etree.Element(qn("a:pPr"))
                p.insert(0, pPr)
            pPr.set("algn", "r")
            for rPr in p.iter(qn("a:rPr")):
                rPr.set("sz", "1000")
                for x in list(rPr):
                    rPr.remove(x)
                sf = etree.SubElement(rPr, qn("a:solidFill"))
                etree.SubElement(sf, qn("a:srgbClr")).set("val", HEX["muted"])
    for ph in lay_title.placeholders:
        pt = ph.placeholder_format.type
        if pt == PP_PLACEHOLDER.CENTER_TITLE:
            ph.left, ph.top, ph.width, ph.height = Inches(0.7), Inches(2.25), Inches(6.9), Inches(1.4)
        elif pt == PP_PLACEHOLDER.SUBTITLE:
            ph.left, ph.top, ph.width, ph.height = Inches(0.7), Inches(3.75), Inches(6.9), Inches(1.6)
    cp = prs.core_properties
    cp.title = "从一帧图像到一个动作：边云协同流水线"
    cp.author = ""
    cp.last_modified_by = ""
    cp.subject = "IoTJ 稿件配套讲解"
    return prs, lay_title, lay_tonly


def content_slide(prs, layout, title, active, notes):
    s = prs.slides.add_slide(layout)
    s.shapes.title.text = title
    for r in s.shapes.title.text_frame.paragraphs[0].runs:
        r.font._rPr.set("lang", "zh-CN")
    if active is not None:
        tracker(s, active)
    s.notes_slide.notes_text_frame.text = notes
    return s


def dark(slide):
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = RGBColor.from_string(HEX["navy"])


# --------------------------------------------------------------------------- #
# slides
# --------------------------------------------------------------------------- #
def s_title(prs, L, A):
    s = prs.slides.add_slide(L)
    dark(s)
    s.shapes.title.text = ""
    fill_tf(s.shapes.title.text_frame, ["从一帧图像到一个动作"], size=44, color="white", bold=True,
            anchor="b")
    sub = s.placeholders[1]
    sub.text_frame.text = ""
    fill_tf(sub.text_frame, [
        {"t": "端侧选块 → 上行消息 → 云端测量与滤波 → 下行动作", "size": 20, "color": "E6EBF2",
         "after": 10},
        {"t": f"示例：论文图 5 的测试回合（seed {SEED}，τ = 0.95，无先验）", "size": 14,
         "color": HEX["navy_text"]},
    ], anchor="t")
    add_text(s, 0.7, 1.75, 6.9, 0.4, ["IoTJ 稿件 · 系统流水线讲解"], size=14,
             color=HEX["navy_kicker"], name="kicker")
    add_pic(s, A["glow2"], 8.05, 1.05, 4.75, 4.75, "t=2 帧，选择器 softmax 的亮度图和发送的 patch")
    add_text(s, 8.05, 5.9, 4.75, 0.6,
             ["t = 2 这一帧：亮处为选择器的 softmax，绿框为发送的 3 个 patch"], size=11,
             color=HEX["navy_text"], name="image caption")
    s.notes_slide.notes_text_frame.text = (
        "这套幻灯片按数据流向，把机器人一帧图像变成一个动作的全过程拆成 12 步。"
        "所有图片和数字都来自论文图 5 的那个测试回合，和论文是同一次运行。")


def s_overview(prs, L, A):
    s = content_slide(prs, L, "全局：一个控制周期里的 12 步", ALL, (
        "左边是机器人，中间是无线链路，右边是服务器。数据在机器人上自上而下：相机、缩略图、选择器、预算规则、打包；"
        "经上行链路到服务器后自下而上：MeasureNet、反投影、EKF、延迟补偿、策略；动作再经下行链路回到执行器。"
        "颜色和论文图 1 一致。"))
    Y, H = 1.35, 5.55
    add_shape(s, 0.5, Y, 4.75, H, fill="blue_t", radius=0.12, name="edge panel")
    add_shape(s, 5.4, Y, 2.55, H, fill="panel", radius=0.12, name="link panel")
    add_shape(s, 8.1, Y, 4.73, H, fill="orange_t", radius=0.12, name="cloud panel")
    add_text(s, 0.7, 1.45, 2.6, 0.38, ["机器人（端侧）"], size=16, bold=True, color="blue_d")
    add_text(s, 3.1, 1.5, 2.0, 0.32, ["18.5 MMAC/帧"], size=11, color="ink2", align="r")
    add_text(s, 5.4, 1.45, 2.55, 0.38, ["无线链路"], size=16, bold=True, color="purple_d",
             align="c")
    add_text(s, 8.3, 1.45, 2.6, 0.38, ["服务器（云端）"], size=16, bold=True, color="orange_d")
    add_text(s, 10.6, 1.5, 2.05, 0.32, ["≈ 4 MMAC/patch + EKF"], size=11, color="ink2", align="r")
    rows = [1.95, 2.95, 3.95, 4.95, 5.95]
    h = 0.78

    def sbox(x, y, w, n, title, io):
        kind = STEP_KIND[n]
        add_shape(s, x, y, w, h, fill="white", line=KC[kind], lw=1.5, name=f"step {n}")
        badge(s, x + 0.12, y + (h - 0.36) / 2, 0.36, n, KC[kind])
        add_text(s, x + 0.6, y + 0.05, w - 0.68, h - 0.1,
                 [{"t": title, "size": 14, "bold": True, "after": 1},
                  {"t": io, "size": 12, "color": "ink2"}], anchor="m", name=f"step {n} text")

    sbox(0.65, rows[0], 2.3, 1, "RGB-D 相机", "224×224，25 Hz")
    box_text(s, 3.05, rows[0], 2.05, h,
             [{"t": "执行器", "size": 14, "bold": True, "after": 1},
              {"t": "底盘 · 机械臂 · 手", "size": 12, "color": "ink2"}],
             line="policy", lw=1.5, anchor="m", name="actuators")
    sbox(0.65, rows[1], 4.45, 2, "缩略图", "→ 5×56×56：RGB、1/深度、先验（置 0）")
    sbox(0.65, rows[2], 4.45, 3, "边端选择器 CNN", "→ 197 个 logit → softmax ρ")
    sbox(0.65, rows[3], 4.45, 4, "熵自适应预算", "→ K_{t} 个 patch；ρ_{abs} > ½ 时 K_{t} = 0")
    sbox(0.65, rows[4], 4.45, 5, "打包", "K_{t} × 1,281 B + 108 B 状态")
    sbox(8.25, rows[4], 4.43, 7, "MeasureNet", "→ (û, v̂, ẑ, σ_{uv}, σ_{z}, found)")
    sbox(8.25, rows[3], 4.43, 8, "反投影", "→ 世界坐标测量 m_{t} 与协方差 Σ_{t}")
    sbox(8.25, rows[2], 4.43, 9, "物理 EKF", "x = [p, v, k, g]；静止 / 飞行 / 吸附")
    sbox(8.25, rows[1], 4.43, 10, "延迟补偿", "把估计预测到当前步 t")
    sbox(8.25, rows[0], 4.43, 11, "冻结策略 π_{T}", "s_{t} ∈ ℝ^{30} → a_{t} ∈ ℝ^{18}")
    for i in range(4):
        x = 1.8 if i == 0 else 2.875
        add_arrow(s, x, rows[i] + h, x, rows[i + 1], color="blue_d", lw=1.5)
        add_arrow(s, 10.465, rows[4 - i], 10.465, rows[3 - i] + h, color="ink2", lw=1.5)
    yu = rows[4] + h / 2
    add_arrow(s, 5.1, yu, 8.25, yu, color="purple", lw=2.5, name="uplink arrow")
    badge(s, 5.55, yu - 0.62, 0.32, 6, "purple", size=11)
    add_text(s, 5.95, yu - 0.64, 1.9, 0.36, ["上行数据包"], size=13, bold=True, color="purple_d")
    add_text(s, 5.5, yu + 0.1, 2.4, 0.34, ["B_{t} = 1281·K_{t} + 108 B"], size=12, color="ink2",
             align="c")
    yd = rows[0] + h / 2
    add_arrow(s, 8.25, yd, 5.1, yd, color="purple", lw=2.5, dash=True, name="downlink arrow")
    badge(s, 5.55, yd + 0.14, 0.32, 12, "purple", size=11)
    add_text(s, 5.95, yd + 0.12, 1.9, 0.36, ["下行动作"], size=13, bold=True, color="purple_d")
    add_text(s, 5.5, yd + 0.52, 2.4, 0.34, ["a_{t}：18 × float32 = 72 B"], size=12, color="ink2",
             align="c")
    add_text(s, 5.55, 3.55, 2.25, 1.8, [
        {"t": "容量 C", "size": 14, "bold": True, "after": 4},
        {"t": "延迟 d_{t} = ⌈8B_{t} / (CΔ)⌉", "size": 12, "after": 4},
        {"t": "Δ = 40 ms", "size": 12, "color": "ink2", "after": 10},
        {"t": f"t = 2 这一帧：K = {k2}，共 {B2:,} B", "size": 12, "color": "ink2"},
    ], name="link note")
    caption(s, "颜色与论文图 1 一致：蓝 = 选择器，橙 = 测量网络，绿 = 滤波与预测，紫 = 链路上的消息")
    add_slide_number(s)


def s_sequence(prs, L, A):
    k3 = int(E["K"][st(3)])
    B3 = PATCH_B * k3 + STATE_B
    s = content_slide(prs, L, "怎么发消息：一个控制步的时序", [5, 6, 12], (
        f"按论文的带宽模型画 C = 1 Mb/s 的情形。t = 2 这一帧 K = {k2}，{B2:,} B，"
        f"在链路上要 {8 * B2 / 1e3:.1f} ms，最后一位在第一个周期内到达，服务器从下一个控制步开始使用它，"
        "所以 d = 1。服务器在 t+1 处理帧 t、输出 a(t+1) 并下发；同时机器人已经在发下一帧。"
        "注意：图 5 的回合本身用的是理想链路（d = 0）。"))
    x0, Pd = 2.35, 5.2
    xs = lambda ms: x0 + ms / DT_MS * Pd  # noqa: E731
    lanes = [("机器人", 1.45, 1.2, "blue_t", "blue_d"), ("链路", 2.8, 1.0, "purple_t", "purple_d"),
             ("服务器", 3.95, 1.2, "orange_t", "orange_d")]
    for name, y, h, f, c in lanes:
        add_shape(s, 0.5, y, 12.33, h, fill=f, radius=0.06, name=f"lane {name}")
        add_text(s, 0.65, y, 1.5, h, [name], size=15, bold=True, color=c, anchor="m")
    for i, lab in enumerate(["t（0 ms）", "t+1（40 ms）", "t+2（80 ms）"]):
        x = x0 + i * Pd
        add_line(s, x, 1.4, x, 5.25, color="muted", lw=1.0, dash=True, name=f"boundary {i}")
        if i < 2:
            add_text(s, x - 0.9, 5.27, 1.8, 0.3, [lab], size=12, color="ink2", align="c")
        else:
            add_text(s, 12.83 - 1.8, 5.27, 1.8, 0.3, [lab], size=12, color="ink2", align="r")
    box_text(s, 2.45, 1.57, 2.6, 0.96, [
        {"t": "采集帧 t，选块", "size": 13, "bold": True, "after": 2},
        {"t": f"K_{{t}} = {k2}（t = 2 这一帧）", "size": 12, "color": "ink2"}],
        line="blue", lw=1.25, anchor="m", name="robot t")
    box_text(s, 7.65, 1.57, 2.75, 0.96, [
        {"t": "采集帧 t+1", "size": 13, "bold": True, "after": 2},
        {"t": "链路已空闲，照常发送", "size": 12, "color": "ink2"}],
        line="blue", lw=1.0, dash=True, anchor="m", name="robot t+1")
    box_text(s, 10.85, 1.57, 1.85, 0.96, [
        {"t": "执行 a_{t+1}", "size": 13, "bold": True, "after": 2},
        {"t": "底盘、机械臂、手", "size": 12, "color": "ink2"}],
        line="policy", lw=1.25, anchor="m", name="robot act")
    ms2, ms3 = 8 * B2 / 1e3, 8 * B3 / 1e3
    box_text(s, xs(0), 2.98, xs(ms2) - xs(0), 0.62,
             [f"帧 t：{B2:,} B，8B/C = {ms2:.1f} ms"], fill="purple", size=12, color="white",
             anchor="m", radius=0.04, name="uplink frame t")
    add_text(s, xs(ms2) + 0.05, 2.98, 1.0, 0.3, ["到齐"], size=11, color="purple_d")
    box_text(s, xs(40), 2.98, xs(40 + ms3) - xs(40), 0.62,
             [f"帧 t+1：{B3:,} B，{ms3:.1f} ms"], fill="purple_t", line="purple", dash=True,
             size=12, color="purple_d", anchor="m", radius=0.04, name="uplink frame t+1")
    add_arrow(s, 2.6, 2.53, 2.6, 2.98, color="purple", lw=1.5)
    add_arrow(s, 7.9, 2.53, 7.9, 2.98, color="purple", lw=1.25)
    box_text(s, 2.45, 4.07, 3.3, 0.96, [
        {"t": "t：处理帧 t−1 的包 → a_{t}", "size": 12, "color": "ink2", "after": 2},
        {"t": "（上一帧，流水线式重叠）", "size": 11, "color": "muted"}],
        line="orange", lw=1.0, dash=True, anchor="m", name="server t")
    box_text(s, 7.65, 4.07, 2.75, 0.96, [
        {"t": "t+1：处理帧 t 的包", "size": 13, "bold": True, "after": 2},
        {"t": "MeasureNet → EKF → π_{T}", "size": 12, "color": "ink2"}],
        line="orange", lw=1.25, anchor="m", name="server t+1")
    add_arrow(s, xs(ms2), 3.6, 7.65, 4.3, color="purple", lw=1.25, dash=True, name="arrival")
    add_arrow(s, 10.45, 4.07, 10.95, 2.53, color="purple", lw=2.0, name="downlink")
    add_text(s, 11.0, 3.0, 1.75, 0.6, [{"t": "下行 a_{t+1}", "size": 12, "bold": True,
                                       "color": "purple_d"},
                                      {"t": "72 B", "size": 12, "color": "purple_d"}])
    add_text(s, 0.5, 5.7, 12.33, 1.25, [
        {"t": "上行：每帧一个包（K_{t} 个 patch + 108 B 状态）。链路一次只传一个包，链路忙时新帧直接跳过，只发最新帧。",
         "bullet": True, "after": 4},
        {"t": "延迟：d_{t} = ⌈8B_{t} / (CΔ)⌉ ≥ 1 个控制步。本页按论文第 III 节的带宽模型画 C = 1 Mb/s 的情形。",
         "bullet": True, "after": 4},
        {"t": "图 5 的回合用的是理想链路（d = 0）。本体感受按仿真器约定不延迟，下行的 72 B 不计延迟。",
         "bullet": True},
    ], size=13, color="ink2", name="notes bullets")
    add_slide_number(s)


def s_frame(prs, L, A):
    s = content_slide(prs, L, "①② 原始帧与缩略图", [1, 2], (
        "左边是 t = 2 的原始 RGB 帧，按 16×16 切成 196 个 patch，绿框是含物体像素的 4 个 patch。"
        "右边是送入选择器的 56×56 缩略图：RGB 取 4×4 平均，深度取 4×4 最小值后取倒数。"
        "缩略图上 4×4 个像素对应原图一个 patch，所以选择器的 14×14 输出图正好对上 patch 网格。"))
    add_pic(s, A["frame"], 0.5, 1.45, 3.95, 3.95, "t=2 原始帧，14×14 网格，含物体的 patch 用绿框标出")
    add_arrow(s, 4.55, 3.42, 5.25, 3.42, color="ink2", lw=2.0)
    add_text(s, 4.45, 2.85, 0.9, 0.5, ["4×4", "池化"], size=12, color="ink2", align="c")
    add_pic(s, A["thumb"], 5.35, 1.45, 3.95, 3.95, "t=2 的 56×56 缩略图（RGB）")
    add_text(s, 0.5, 5.5, 3.95, 1.3, [
        f"原始帧 224×224，切成 14×14 = 196 个 16×16 patch。绿框：含物体像素的 patch "
        f"{'、'.join(str(i) for i in obj2)}（共 {npix2} 个物体像素）"], size=12, color="ink2")
    add_text(s, 5.35, 5.5, 3.95, 1.3, [
        "56×56 缩略图：一个 patch 对应 4×4 个缩略图像素，所以选择器的 14×14 输出图与 patch 网格一一对应"],
        size=12, color="ink2")
    box_text(s, 9.6, 1.45, 3.23, 2.15, [
        {"t": "输入：一帧 RGB-D", "size": 14, "bold": True, "color": "blue_d", "after": 6},
        {"t": "RGB 224×224×3，uint8", "size": 13, "bullet": True, "after": 3},
        {"t": "深度 224×224，uint16（毫米）", "size": 13, "bullet": True, "after": 3},
        {"t": f"整帧 {FULL_B:,} B（196 个 patch + 状态）", "size": 13, "bullet": True, "after": 3},
        {"t": "patch 编号 i = 14·行 + 列", "size": 13, "bullet": True},
    ], line="blue", lw=1.25, name="input card")
    box_text(s, 9.6, 3.8, 3.23, 2.6, [
        {"t": "输出：选择器的输入", "size": 14, "bold": True, "color": "blue_d", "after": 6},
        {"t": "5 × 56 × 56 浮点张量", "size": 13, "bullet": True, "after": 3},
        {"t": "通道 1–3：RGB/255 − 0.5", "size": 13, "bullet": True, "after": 3},
        {"t": "通道 4：1/z，近处物体值大，无回波（z < 5 cm）记 0", "size": 13, "bullet": True,
         "after": 3},
        {"t": "通道 5：先验图，本文系统恒为 0", "size": 13, "bullet": True},
    ], line="blue", lw=1.25, name="output card")
    caption(s, f"数据：图 5 回合 t = 2（第 {K2} 步）。该回合没有保存深度图，图中只显示 RGB。")
    add_slide_number(s)


def s_selector_net(prs, L, A):
    s = content_slide(prs, L, "③ 边端选择器：6 层小 CNN", [3], (
        "选择器是 6 层 3×3 卷积（每层带 BN 和 ReLU），步长 1、1、2、2、1、1，把 56×56 缩到 14×14，"
        "正好一格对应一个 patch。1×1 卷积给每格一个 logit，全局最大池化后接线性层给“缺席”一个 logit，"
        "拼成 197 个 logit 再做 softmax。整个网络 35,666 个参数，每帧 18.5 MMAC。"))
    yc = 2.95
    layers = [("输入", "5@56²", 56, 0.32), ("conv1", "16@56²", 56, 0.5), ("conv2", "16@56²", 56, 0.5),
              ("conv3", "32@28²", 28, 0.7), ("conv4", "32@14²", 14, 0.7),
              ("conv5", "32@14²", 14, 0.7), ("conv6", "32@14²", 14, 0.7)]
    x = 0.6
    xs_ = []
    for i, (nm, lab, sz, wd) in enumerate(layers):
        hh = 2.6 * sz / 56
        add_shape(s, x, yc - hh / 2, wd, hh, fill="blue_t" if i == 0 else "blue",
                  line="blue_d" if i == 0 else None, lw=1.0, radius=0.04, name=f"layer {nm}")
        add_text(s, x - 0.25, 4.35, wd + 0.5, 0.55, [{"t": nm, "size": 12, "bold": True},
                                                     {"t": lab, "size": 12, "color": "ink2"}],
                 align="c")
        xs_.append((x, wd))
        x += wd + 0.36
    for i in range(len(xs_) - 1):
        a, b = xs_[i], xs_[i + 1]
        add_arrow(s, a[0] + a[1] + 0.05, yc, b[0] - 0.05, yc, color="ink2", lw=1.25)
    add_text(s, 0.6, 1.4, 6.2, 0.32, ["每层：3×3 卷积 + BN + ReLU；步长 1, 1, 2, 2, 1, 1"],
             size=12, color="ink2")
    hx = x + 0.05
    box_text(s, hx, 1.75, 2.5, 0.95, [
        {"t": "1×1 卷积", "size": 13, "bold": True, "after": 2},
        {"t": "14×14 → 196 个 patch logit", "size": 12, "color": "ink2"}],
        line="blue", lw=1.25, anchor="m", name="score head")
    box_text(s, hx, 3.2, 2.5, 0.95, [
        {"t": "全局最大池化 → 线性", "size": 13, "bold": True, "after": 2},
        {"t": "1 个“缺席” logit", "size": 12, "color": "ink2"}],
        line="blue", lw=1.25, anchor="m", name="absent head")
    lx = xs_[-1][0] + xs_[-1][1] + 0.05
    add_arrow(s, lx, yc, hx, 2.22, color="ink2", lw=1.25)
    add_arrow(s, lx, yc, hx, 3.67, color="ink2", lw=1.25)
    ox = hx + 2.85
    box_text(s, ox, 2.25, 12.83 - ox, 1.4, [
        {"t": "拼接 197 个 logit", "size": 13, "bold": True, "after": 2},
        {"t": "→ softmax ρ", "size": 13, "bold": True, "color": "blue_d", "after": 2},
        {"t": "196 个 patch + 1 个缺席类", "size": 12, "color": "ink2"}],
        fill="blue_t", line="blue", lw=1.5, anchor="m", name="softmax box")
    add_arrow(s, hx + 2.5, 2.22, ox, 2.7, color="ink2", lw=1.25)
    add_arrow(s, hx + 2.5, 3.67, ox, 3.2, color="ink2", lw=1.25)
    cards = [("35,666", "个参数"), ("18.5 MMAC", "每帧计算量，机器人上唯一的网络"),
             ("14 × 14", "输出图与 patch 网格一一对应，第 i 格的 logit 就是 patch i 的分数")]
    for i, (big, small) in enumerate(cards):
        cx = 0.5 + i * 4.18
        box_text(s, cx, 5.15, 3.97, 1.65, [
            {"t": big, "size": 30, "bold": True, "color": "blue_d", "after": 4},
            {"t": small, "size": 13, "color": "ink2"}], fill="panel", anchor="m",
            name=f"stat {i}")
    add_slide_number(s)


def s_softmax(prs, L, A):
    rest = 1.0 - sum(float(w2[i]) for i in obj2)
    eh = math.exp(float(E["H_sel"][K2]))
    s = content_slide(prs, L, "③ 选择器输出的 softmax 是什么", [3], (
        "softmax 有 197 类：196 个 patch 加一个缺席类。训练目标是物体像素在各 patch 里的占比，"
        "所以去掉缺席类再归一化后的 w_i，就是 patch i 里物体像素的期望占比。右边是 t = 2 的实际数值："
        "选择器给的 w 和真实像素占比 y 非常接近。熵 H(w) 衡量选择器有多不确定，e^H 相当于有效候选 patch 数。"))
    blocks = [
        ("197 类 softmax",
         "ρ_{c} = exp(z_{c}) / Σ_{c′} exp(z_{c′})：c = 1…196 对应 patch，第 197 类是“缺席”（画面里没有物体）"),
        ("训练目标 = 像素占比",
         "有物体时 y_{i} = n_{i} / Σ_{j} n_{j}（n_{i}：patch i 里的物体像素数），否则 y_{abs} = 1；"
         "损失 ℓ = −Σ_{c} y_{c} log ρ_{c}"),
        ("所以 softmax 是概率估计",
         "ρ_{abs} ≈ P(看不到物体)；w_{i} = ρ_{i} / (1 − ρ_{abs}) ≈ patch i 中物体像素的期望占比（命题 1）。"
         "一组 patch 的 Σ w_{i} 就是它们期望覆盖的物体比例"),
        ("熵 = 不确定度",
         "H(w) = −Σ_{i} w_{i} ln w_{i}，e^{H} = 有效候选 patch 数。H = 0：物体在一个格子里；"
         "H = ln 196 = 5.28：完全不知道在哪"),
    ]
    y = 1.42
    for i, (hd, tx) in enumerate(blocks):
        badge(s, 0.5, y + 0.02, 0.32, i + 1, "blue", size=12)
        add_text(s, 0.95, y - 0.02, 5.6, 1.28, [
            {"t": hd, "size": 15, "bold": True, "color": "blue_d", "after": 3},
            {"t": tx, "size": 13, "color": "ink"}], name=f"block {i + 1}")
        y += 1.37
    add_text(s, 6.95, 1.42, 5.88, 0.4,
             [f"t = 2：含物体的 {len(obj2)} 个 patch（共 {npix2} 个物体像素）"], size=14, bold=True)
    add_pic(s, A["zoom2"], 6.95, 1.92, 2.85, 2.85,
            "t=2 物体所在 2×2 个 patch 的放大图，绿框为发送的 patch，橙色虚线框为未发送的 patch")
    rs = sorted({i // N_SIDE for i in obj2})
    cs = sorted({i % N_SIDE for i in obj2})
    for idx in obj2:
        r, c = divmod(idx, N_SIDE)
        cx, cy = 9.97 + (c - cs[0]) * 1.44, 1.92 + (r - rs[0]) * 1.44
        sent = idx in tx2
        box_text(s, cx, cy, 1.38, 1.38, [
            {"t": f"#{idx} · 行{r} 列{c}", "size": 11, "color": "muted", "after": 2},
            {"t": f"w = {f3(w2[idx])}", "size": 17, "bold": True,
             "color": "blue_d" if sent else "orange_d", "after": 2},
            {"t": f"y = {f3(c2[idx] / npix2)}", "size": 12, "color": "ink2"},
            {"t": f"（{int(c2[idx])} 像素）", "size": 11, "color": "ink2"}],
            fill="white", line="green" if sent else "orange", lw=1.5, dash=not sent, anchor="m",
            pad=0.08, name=f"cell {idx}")
    add_text(s, 6.95, 4.95, 5.88, 1.9, [
        {"t": f"ρ_{{abs}} = {f3(float(S['p_abs'][K2]))}；其余 {196 - len(obj2)} 个 patch 的 w 合计 "
              + ("< 0.0001" if rest < 1e-4 else f"{rest:.4f}"), "size": 13, "bullet": True,
         "after": 4},
        {"t": f"H(w) = {float(E['H_sel'][K2]):.2f} → e^{{H}} = {eh:.1f} 个有效候选", "size": 13,
         "bullet": True, "after": 4},
        {"t": "按 w 从大到小累加：" + " + ".join(f3(w2[i]) for i in tx2) +
              f" = {f3(cum2[k2 - 1])} ≥ τ → 发 {k2} 个，覆盖 "
              f"{int(c2[tx2].sum())}/{npix2} 个物体像素", "size": 13, "bullet": True},
    ], name="t2 summary")
    caption(s, "y = 真实像素占比（仿真分割掩码），w = 选择器的输出；绿框 = 发送，橙色虚线 = 含物体但未发送")
    add_slide_number(s)


def s_budget(prs, L, A):
    s = content_slide(prs, L, "④ 预算规则：从 softmax 到 K", [4], (
        "把 w 从大到小排序，累加到第一次达到 τ = 0.95 为止，这时用掉的个数就是 K。"
        "t = 2 这一帧前三个累加到 0.952，刚好超过 0.95，所以 K = 3。缺席概率超过一半时直接 K = 0，只发状态。"
        "下面三个小例子分别是 K = 1、K = 4 和 K = 0。"))
    box_text(s, 0.5, 1.38, 12.33, 0.72, [[
        ("K_{t} = 0，若 ρ_{abs} > ½；否则 K_{t} = min{ K_{max}，min{ k : Σ_{j≤k} w_{(j)} ≥ τ } }",
         {"size": 16, "bold": True}),
        ("      τ = 0.95，K_{max} = 16（带宽受限时用 K_{max}(C)）", {"size": 12, "color": "ink2"})]],
        fill="blue_t", anchor="m", pad=0.2, name="rule")
    n = 6
    cats = [f"#{int(i)}" for i in o2[:n]]
    cd = CategoryChartData(number_format="0.000")
    cd.categories = cats
    cd.add_series("w_(k)", [round(float(w2[i]), 4) for i in o2[:n]])
    gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.5), Inches(2.3), Inches(6.0),
                            Inches(2.75), cd)
    set_name(gf, "sorted w chart")
    ch = gf.chart
    chart_fonts(ch)
    chart_title(ch, "t = 2：w 从大到小排序（横轴为 patch 编号）")
    ch.has_legend = False
    style_axes(ch, vmin=0, vmax=0.5, major=0.1, fmt="0.0")
    pl = ch.plots[0]
    pl.gap_width = 70
    pl.vary_by_categories = False
    ser = pl.series[0]
    ser.format.fill.solid()
    set_color(ser.format.fill.fore_color, "grid")
    for i in range(k2):
        pt = ser.points[i]
        pt.format.fill.solid()
        set_color(pt.format.fill.fore_color, "blue")
    pl.has_data_labels = True
    dl = pl.data_labels
    dl.number_format = "0.000"
    dl.number_format_is_linked = False
    dl.position = XL_LABEL_POSITION.OUTSIDE_END
    dl.font.size = Pt(11)
    cd2 = CategoryChartData(number_format="0.000")
    cd2.categories = [f"k = {j + 1}" for j in range(n)]
    cd2.add_series("累计质量", [round(float(v), 4) for v in cum2[:n]])
    cd2.add_series("τ = 0.95", [TAU] * n)
    gf2 = s.shapes.add_chart(XL_CHART_TYPE.LINE_MARKERS, Inches(6.83), Inches(2.3), Inches(6.0),
                             Inches(2.75), cd2)
    set_name(gf2, "cumulative mass chart")
    ch2 = gf2.chart
    chart_fonts(ch2)
    chart_title(ch2, "累计质量：前 k 个 w 之和")
    legend(ch2, XL_LEGEND_POSITION.BOTTOM)
    style_axes(ch2, vmin=0.4, vmax=1.05, major=0.1, fmt="0.0")
    style_line(ch2.plots[0].series[0], "blue", marker=XL_MARKER_STYLE.CIRCLE, msize=8)
    style_line(ch2.plots[0].series[1], "orange_d", width=1.5, dash=True)
    s0 = ch2.plots[0].series[0]
    for j in range(3):
        dlp = s0.points[j].data_label
        dlp.has_text_frame = True
        dlp.text_frame.text = f3(cum2[j])
        dlp.position = XL_LABEL_POSITION.BELOW if j == 2 else XL_LABEL_POSITION.ABOVE
        dlp.font.size = Pt(11)
    cases = [("case_k1", "K = 1（t = 10）",
              f"物体在一个格子里：w_{{(1)}} = {f3(np.sort(E['w_sel'][st(10)])[-1])}，"
              f"H = {float(E['H_sel'][st(10)]):.2f}"),
             ("case_k4", "K = 4（t = 4）",
              f"物体跨 4 格：前 3 个只有 {f3(np.cumsum(np.sort(E['w_sel'][st(4)])[::-1])[2])} < τ"),
             ("case_k0", "K = 0（t = 19）",
              f"手挡住物体：ρ_{{abs}} = {float(S['p_abs'][st(19)]):.2f} > ½，只发 108 B 状态")]
    for i, (img, hd, tx) in enumerate(cases):
        cx = 0.5 + i * 4.18
        add_shape(s, cx, 5.25, 3.97, 1.6, fill="panel", name=f"case card {i}")
        add_pic(s, A[img], cx + 0.1, 5.35, 1.4, 1.4, hd)
        add_text(s, cx + 1.65, 5.35, 2.22, 1.4, [
            {"t": hd, "size": 14, "bold": True, "color": "blue_d", "after": 3},
            {"t": tx, "size": 12, "color": "ink"}], name=f"case text {i}")
    add_slide_number(s)


def s_episode(prs, L, A):
    s = content_slide(prs, L, "④ 一个回合里 K 怎么变（图 5）", [3, 4], (
        "上面是图 5 的 8 帧，下面是整个回合每一帧的边端熵 H 和 ln K。持球和飞行时 K 在 1 到 4 之间，"
        "跟着熵走；t = 19 到 26 手挡住物体，熵升到接近 ln 196，缺席类概率超过一半，连续 8 帧不发送。"))
    labels = {"held": "持球", "t0": "t = 0 出手", "t2": "t = 2", "t4": "t = 4", "t10": "t = 10",
              "t17": "t = 17", "t19": "t = 19", "t27": "t = 27"}
    w_, g_ = 1.42, 0.13
    for i, (nm, k) in enumerate(PICKS):
        x = 0.53 + i * (w_ + g_)
        add_text(s, x - 0.05, 1.32, w_ + 0.1, 0.3, [labels[nm]], size=12, bold=True, align="c")
        add_pic(s, A[f"ep_{nm}"], x, 1.64, w_, w_, f"{labels[nm]}：选择器 softmax 与发送的 patch")
        add_text(s, x - 0.05, 3.1, w_ + 0.1, 0.3,
                 [f"K={int(E['K'][k])} · H={float(E['H_sel'][k]):.2f}"], size=12, color="ink2",
                 align="c")
    ch = xy_chart(s, 0.5, 3.5, 12.33, 3.0, [
        ("边端熵 H", list(E["H_sel"])),
        ("ln K（K ≤ 1 时为 0）", [math.log(max(int(k), 1)) for k in E["K"]]),
        ("K = 0（不发送）", [(-0.5 if int(k) == 0 else None) for k in E["K"]])],
        "entropy and K over the episode")
    legend(ch, XL_LEGEND_POSITION.TOP)
    style_xy_axes(ch, -1.0, 6.0, 1.0, "0;;0", xtitle="出手后的控制步（每步 40 ms）",
                  ytitle="nats")
    style_line(ch.plots[0].series[0], "orange", width=2.25)
    style_line(ch.plots[0].series[1], "blue", width=2.0, dash=True)
    style_line(ch.plots[0].series[2], "ink", marker=XL_MARKER_STYLE.SQUARE, msize=6, noline=True)
    caption(s, "t = 19–26：手挡住物体，熵接近 ln 196 = 5.28，缺席类概率 > ½，连续 8 帧 K = 0。"
               "全测试集上 K 与 e^H 的相关系数为 0.938（论文 VI-D）。", y=6.6)
    add_slide_number(s)


def s_packet(prs, L, A):
    s = content_slide(prs, L, "⑤ 上行消息里装了什么", [5], (
        f"t = 2 这一帧的包：108 B 状态头，后面跟 {k2} 个 patch，每个 patch 是 1 B 编号、768 B 的 RGB 和 512 B 的深度。"
        f"总共 {B2:,} B，全帧是 {FULL_B:,} B，大约是它的 {FULL_B / B2:.0f} 倍。"
        "K = 0 的帧只发 108 B 状态头。"))
    total_w, x = 12.33, 0.5
    s_ = (total_w - 3 * 0.1) / (STATE_B + 3 * 1280)
    y, h = 2.2, 0.6
    add_text(s, 0.5, 1.38, 9.0, 0.4,
             [f"t = 2 的数据包，按字节数等比例画（共 {B2:,} B）"], size=14, bold=True)
    box_text(s, x, y, STATE_B * s_, h, [""], fill="policy", radius=0.02, name="state header")
    add_text(s, 0.5, y + h + 0.05, 1.3, 0.3, ["状态 108 B"], size=11, color="ink2")
    x += STATE_B * s_
    for j, idx in enumerate(tx2):
        add_shape(s, x, y, 0.1, h, fill="purple", radius=0.0, shape=MSO_SHAPE.RECTANGLE,
                  name=f"index {idx}")
        box_text(s, x + 0.1, y, 768 * s_, h, ["RGB 768 B"], fill="blue", size=12, color="white",
                 align="c", anchor="m", radius=0.0, shape=MSO_SHAPE.RECTANGLE, name=f"rgb {idx}")
        box_text(s, x + 0.1 + 768 * s_, y, 512 * s_, h, ["深度 512 B"], fill="blue_t",
                 line="blue", lw=0.75, size=12, color="blue_d", align="c", anchor="m",
                 radius=0.0, shape=MSO_SHAPE.RECTANGLE, name=f"depth {idx}")
        add_text(s, x, y - 0.34, 1280 * s_, 0.3, [f"patch #{idx}（w = {f3(w2[idx])}）"], size=12,
                 bold=True, color="blue_d", align="c")
        x += 0.1 + 1280 * s_
    add_text(s, 5.2, y + h + 0.05, 7.63, 0.3, ["紫色细条：1 B 网格编号（0–195）"], size=11,
             color="ink2", align="r")
    box_text(s, 0.5, 3.35, 3.95, 3.5, [
        {"t": "状态头 108 B = 27 个 float32", "size": 14, "bold": True, "color": "policy",
         "after": 6},
        {"t": "本体感受 24 维：底盘速度、末端位置、末端姿态、末端速度、手指关节", "size": 13,
         "bullet": True, "after": 4},
        {"t": "底盘里程计 3 维", "size": 13, "bullet": True, "after": 4},
        {"t": "服务器据此用运动学算出拍摄时刻的相机位姿和腕部位姿", "size": 13, "bullet": True,
         "after": 10},
        {"t": "K = 0 的帧只发这 108 B", "size": 13, "bold": True, "color": "purple_d"},
    ], fill="panel", name="state card")
    add_shape(s, 4.69, 3.35, 3.95, 3.5, fill="panel", name="patch card")
    add_text(s, 4.81, 3.43, 3.7, 0.36, ["每个 patch 1,281 B"], size=14, bold=True,
             color="blue_d")
    for j, idx in enumerate(tx2):
        px = 4.86 + j * 1.22
        add_pic(s, A[f"patch{idx}"], px, 3.85, 1.0, 1.0, f"patch #{idx} 的 RGB 像素")
        add_text(s, px - 0.1, 4.87, 1.2, 0.28, [f"#{idx}"], size=11, color="ink2", align="c")
    add_text(s, 4.81, 5.2, 3.75, 1.6, [
        {"t": "编号 1 B（0–195）", "size": 13, "bullet": True, "after": 2},
        {"t": "RGB 16×16×3，uint8，768 B", "size": 13, "bullet": True, "after": 2},
        {"t": "深度 16×16，uint16 毫米，512 B", "size": 13, "bullet": True, "after": 2},
        {"t": "服务器端的计算与 patch 顺序无关", "size": 13, "bullet": True},
    ])
    stats = [(f"{B2:,} B", f"本帧，K = {k2}", "blue_d"),
             (f"{FULL_B:,} B", f"全帧（K = 196），约为本帧的 {FULL_B / B2:.0f} 倍", "orange_d"),
             ("2,459 B", "全测试集平均（K̄ = 1.84）；图像部分 2.35 KB，为全帧的 1/107", "ink")]
    for i, (big, small, col) in enumerate(stats):
        add_text(s, 8.93, 3.35 + i * 1.18, 3.9, 1.12, [
            {"t": big, "size": 26, "bold": True, "color": col, "after": 2},
            {"t": small, "size": 12, "color": "ink2"}], name=f"size stat {i}")
    caption(s, "字节数按未压缩的 8 bit RGB 和 16 bit 深度计算（论文式 (2)）。")
    add_slide_number(s)


def s_link(prs, L, A):
    seqK = [int(E["K"][st(t)]) for t in range(2, 8)]
    s = content_slide(prs, L, "⑥ 链路：延迟由数据量决定", [6], (
        "链路一次只能传一个包，包在链路上要 8B/C 秒；服务器从最后一位到达后的下一个控制步开始用它，"
        "所以延迟是 8B/(CΔ) 向上取整。链路忙的时候新采到的帧直接跳过。"
        f"第一行是本文规则在 1 Mb/s 下的实际 K 序列 {seqK}：K = 4 的帧要 41.9 ms，比一个周期长，"
        "下一帧被跳过；第二行加上 K_max(C) = 3 后每帧都能在一个周期内传完。全帧在 50 Mb/s 时隔帧发送，"
        "10 Mb/s 时 6 帧只能发 1 帧。"))
    box_text(s, 0.5, 1.38, 12.33, 0.72, [[
        ("d_{t} = ⌈ 8B_{t} / (CΔ) ⌉ ≥ 1", {"size": 18, "bold": True}),
        ("     Δ = 40 ms。链路一次只传一个包；链路忙时采到的新帧直接跳过，只发最新帧。包越大，延迟越长、帧率越低。",
         {"size": 13, "color": "ink2"})]], fill="purple_t", anchor="m", pad=0.2, name="formula")
    X0, Pd = 3.4, 1.565
    xt = lambda ms: X0 + ms / DT_MS * Pd  # noqa: E731
    for k in range(7):
        x = X0 + k * Pd
        add_line(s, x, 2.6, x, 5.45, color="grid", lw=0.75, dash=True)
        add_text(s, x - 0.35, 2.27, 0.7, 0.3, ["t" if k == 0 else f"t+{k}"], size=12,
                 color="ink2", align="c")

    rows = [("本文，K_{max} = 16", "1 Mb/s：有一帧被跳过", [PATCH_B * k + STATE_B for k in seqK], 1.0,
             "blue"),
            ("本文，K_{max}(C) = 3", "1 Mb/s：帧帧都发，d = 1",
             [PATCH_B * min(k, 3) + STATE_B for k in seqK], 1.0, "blue"),
            ("全帧", "50 Mb/s：40.2 ms，隔帧发送", [FULL_B] * 6, 50.0, "muted"),
            ("全帧", "10 Mb/s：200.9 ms，6 帧发 1 帧", [FULL_B] * 6, 10.0, "muted")]
    for r, (t1, t2, seq, capm, col) in enumerate(rows):
        y = 2.68 + r * 0.7
        add_text(s, 0.5, y, 2.8, 0.62, [{"t": t1, "size": 13, "bold": True, "after": 1},
                                        {"t": t2, "size": 12, "color": "ink2"}], anchor="m")
        free = 0.0
        for k, b in enumerate(seq):
            x = X0 + k * Pd
            if k + 1e-9 < free:
                box_text(s, x - 0.09, y + 0.02, 0.18, 0.18, ["×"], fill="white", line="orange_d",
                         lw=1.0, size=10, color="orange_d", align="c", anchor="m", pad=0.0,
                         radius=0.0, shape=MSO_SHAPE.RECTANGLE, name=f"skip r{r} k{k}")
                continue
            ms = 8.0 * b / (capm * 1e3)
            free = k + ms / DT_MS
            add_shape(s, x - 0.09, y + 0.02, 0.18, 0.18, fill=col, shape=MSO_SHAPE.RECTANGLE,
                      name=f"sent r{r} k{k}")
            w = min(xt(k * DT_MS + ms), 12.83) - x
            box_text(s, x, y + 0.27, w, 0.32, [f"{ms:.1f} ms"], fill=col, size=11, color="white",
                     align="c", anchor="m", pad=0.02, radius=0.03, name=f"bar r{r} k{k}")
    lg = 5.55
    add_shape(s, 3.4, lg + 0.06, 0.18, 0.18, fill="blue", shape=MSO_SHAPE.RECTANGLE)
    add_text(s, 3.65, lg, 1.6, 0.3, ["已发送的帧"], size=12, color="ink2")
    box_text(s, 5.3, lg + 0.06, 0.18, 0.18, ["×"], fill="white", line="orange_d", lw=1.0,
             size=10, color="orange_d", align="c", anchor="m", pad=0.0, radius=0.0,
             shape=MSO_SHAPE.RECTANGLE)
    add_text(s, 5.55, lg, 2.4, 0.3, ["链路忙，被跳过的帧"], size=12, color="ink2")
    add_shape(s, 8.0, lg + 0.06, 0.5, 0.18, fill="muted", radius=0.03)
    add_text(s, 8.6, lg, 2.6, 0.3, ["占用链路的时间"], size=12, color="ink2")
    box_text(s, 0.5, 6.0, 6.05, 0.88, [
        {"t": "K_{max}(C) = max{1, ⌊(CΔ/8 − 108) / 1281⌋}", "size": 14, "bold": True, "after": 2},
        {"t": "让每帧都在一个周期内传完：2 Mb/s → 7，1 Mb/s → 3，0.5 Mb/s → 1", "size": 12,
         "color": "ink2"}], fill="blue_t", anchor="m", name="kmax card")
    box_text(s, 6.78, 6.0, 6.05, 0.88, [
        {"t": "全帧要做到每帧都发，需要 50.2 Mb/s", "size": 14, "bold": True, "after": 2},
        {"t": "本文平均 2,459 B/帧，约 0.49 Mb/s；图中 K 序列取自本回合 t = 2…7", "size": 12,
         "color": "ink2"}], fill="panel", anchor="m", name="full card")
    add_slide_number(s)


def s_capacity(prs, L, A):
    order = ["100", "50", "20", "10", "5", "2", "1", "0.5", "0.25"]
    full = caps["full"]
    prop = caps["propfit"]

    def g(series, c):
        return round(series[c]["sr"], 3) if c in series else None

    age10 = full["10"]["age_flight_steps"] * DT_MS
    s = content_slide(prs, L, "⑥ 带宽下降：全帧失效，本文保持", [6], (
        "这是论文最后一个实验（表 VII、图 7）。全帧在 100 Mb/s 时和本文差不多，"
        "到 50 Mb/s 一帧已经超过一个周期，开始跳帧，成功率降到 0.59；10 Mb/s 时只有 0.12。"
        "本文加上 K_max(C) 后，2 Mb/s 以上都是 0.75，1 Mb/s 为 0.78，0.5 Mb/s 仍有 0.72。"))
    cd = CategoryChartData(number_format="0.00")
    cd.categories = order
    cd.add_series("全帧", [g(full, c) for c in order])
    cd.add_series("本文（K_max(C)）", [g(prop, c) for c in order])
    gf = s.shapes.add_chart(XL_CHART_TYPE.LINE_MARKERS, Inches(0.5), Inches(1.4), Inches(7.6),
                            Inches(5.2), cd)
    set_name(gf, "success vs capacity")
    ch = gf.chart
    chart_fonts(ch)
    legend(ch, XL_LEGEND_POSITION.TOP, size=12)
    style_axes(ch, vmin=0, vmax=1.0, major=0.2, fmt="0.0", vtitle="成功率",
               ctitle="上行带宽 C（Mb/s）")
    style_line(ch.plots[0].series[0], "orange", marker=XL_MARKER_STYLE.CIRCLE, msize=8)
    style_line(ch.plots[0].series[1], "blue", marker=XL_MARKER_STYLE.CIRCLE, msize=8)
    A_, B_ = XL_LABEL_POSITION.ABOVE, XL_LABEL_POSITION.BELOW
    where = {0: [A_, B_, B_, B_, A_, A_, None, None, None],
             1: [B_, None, None, None, None, A_, A_, A_, A_]}
    for si in (0, 1):
        ser = ch.plots[0].series[si]
        vals = [g(full if si == 0 else prop, c) for c in order]
        for j, v in enumerate(vals):
            if v is None or where[si][j] is None:
                continue
            dlp = ser.points[j].data_label
            dlp.has_text_frame = True
            dlp.text_frame.text = f"{v:.2f}"
            dlp.position = where[si][j]
            dlp.font.size = Pt(11)
    stats = [(f"{g(full, '100'):.3f} / {g(prop, '100'):.3f}", "100 Mb/s：全帧 / 本文，差异不显著（p = 0.11）"),
             (f"{g(full, '50'):.3f} / {g(prop, '50'):.3f}", "50 Mb/s：全帧一帧要 40.2 ms，超过一个周期，开始跳帧"),
             (f"{g(full, '10'):.3f} / {g(prop, '10'):.3f}",
              f"10 Mb/s：全帧飞行中最新帧平均已过去 {age10:.0f} ms"),
             (f"{g(prop, '0.5'):.3f}", "0.5 Mb/s：本文每帧最多 1 个 patch，仍能接住")]
    for i, (big, small) in enumerate(stats):
        add_text(s, 8.45, 1.45 + i * 1.3, 4.38, 1.2, [
            {"t": big, "size": 24, "bold": True, "color": "ink", "after": 2},
            {"t": small, "size": 12, "color": "ink2"}], name=f"cap stat {i}")
    caption(s, "每点 300 个配对测试回合；本文在 ≥ 2 Mb/s 时 5 次运行合并，全帧 100、50 Mb/s 各 2 次。"
               "全帧在 ≤ 1 Mb/s 时未运行。来源：论文表 VII、图 7。")
    add_slide_number(s)


def s_tokens(prs, L, A):
    s = content_slide(prs, L, "⑦ MeasureNet：patch → token", [7], (
        "服务器收到 K 个 patch。每个 patch 是 4 通道 16×16（RGB 和深度），展平成 1024 维，"
        "线性映射到 128 维，再加上按网格编号查表的位置嵌入。前面加一个可学习的 CLS token，"
        "一起送进 4 层 Transformer。因为位置只靠编号编码、注意力带掩码，输出和 patch 到达的顺序无关，K 是几都能算。"))
    add_text(s, 0.5, 1.38, 8.0, 0.36, [f"t = 2：收到 {k2} 个 patch"], size=14, bold=True)
    box_text(s, 0.5, 1.82, 7.7, 0.62, [[("[CLS] token（可学习）", {"size": 13, "bold": True}),
                                        ("：汇总整帧，供 found 和读出头使用", {"size": 12, "color": "ink2"})]],
             fill="orange_t", anchor="m", name="cls token")
    for j, idx in enumerate(tx2):
        y = 2.6 + j * 1.12
        add_pic(s, A[f"patch{idx}"], 0.52, y, 0.85, 0.85, f"patch #{idx}")
        add_text(s, 0.4, y + 0.86, 1.1, 0.24, [f"#{idx}"], size=11, color="ink2", align="c")
        box_text(s, 1.6, y + 0.08, 2.7, 0.75, [
            {"t": "4 × 16 × 16 → 1024 维", "size": 13, "bold": True, "after": 1},
            {"t": "RGB − 0.5；深度 (z − 2)/1.5", "size": 11, "color": "ink2"}],
            line="orange", lw=1.0, anchor="m", pad=0.1, name=f"flatten {idx}")
        box_text(s, 4.6, y + 0.08, 3.6, 0.75, [
            {"t": f"ξ = W_{{e}} x + e_{{pos}}[{idx}]", "size": 13, "bold": True, "after": 1},
            {"t": f"1024 → 128，位置嵌入取第 {idx} 项", "size": 11, "color": "ink2"}],
            line="orange", lw=1.0, anchor="m", pad=0.1, name=f"embed {idx}")
        add_arrow(s, 1.42, y + 0.45, 1.6, y + 0.45, color="ink2", lw=1.25)
        add_arrow(s, 4.3, y + 0.45, 4.6, y + 0.45, color="ink2", lw=1.25)
        add_arrow(s, 8.2, y + 0.45, 8.6, 3.6, color="ink2", lw=1.0)
    add_arrow(s, 8.2, 2.13, 8.6, 3.2, color="ink2", lw=1.0)
    box_text(s, 8.6, 1.82, 2.35, 3.25, [
        {"t": "Transformer 编码器", "size": 14, "bold": True, "after": 6},
        {"t": "4 层 pre-norm", "size": 12, "after": 3},
        {"t": "宽 128，4 头", "size": 12, "after": 3},
        {"t": "前馈层宽 256", "size": 12, "after": 3},
        {"t": "key-padding 掩码", "size": 12}],
        fill="orange_t", line="orange", lw=1.5, anchor="m", name="transformer")
    outs = ["h_{CLS}"] + [f"h_{{{i}}}" for i in tx2]
    for j, o in enumerate(outs):
        y = 1.95 + j * 0.78
        box_text(s, 11.35, y, 1.48, 0.55, [o], line="orange", lw=1.0, size=13, align="c",
                 anchor="m", pad=0.05, name=f"out {j}")
        add_arrow(s, 10.95, 3.45, 11.35, y + 0.27, color="ink2", lw=1.0)
    add_text(s, 0.5, 5.95, 12.33, 0.95, [
        {"t": "位置只靠网格编号编码，注意力带掩码：输出与到达顺序无关，任意 K ≥ 1 都能算；"
              "K = 0 时跳过网络，EKF 只做预测。", "size": 13, "bullet": True, "after": 4},
        {"t": "0.72 M 参数，约 4.0 MMAC / patch（大部分在掩码头）。", "size": 13, "bullet": True},
    ], color="ink2")
    add_slide_number(s)


def s_meas_out(prs, L, A):
    sh = {i: int(c2[i]) for i in tx2}
    tot = sum(sh.values())
    s = content_slide(prs, L, "⑦ MeasureNet 的输出", [7], (
        "Transformer 的输出分成几个头。评分头在收到的 patch 上做 softmax，训练目标同样是像素占比；"
        "掩码头给每个 patch 一个软掩码，算出质心偏移和表面深度；用 softmax 加权得到像素位置和深度；"
        "读出 MLP 做小修正并给出不确定度；found 判断物体在不在收到的 patch 里。右边是 t = 2 的实际输出。"))
    heads = [("a", "评分头 → 云端 softmax",
              "w^{c}_{i} = softmax(θ^{T} h_{i})，只在收到的 patch 上归一化；目标同样是像素占比"),
             ("b", "掩码头 → 每个 patch 的软掩码",
              "q_{i} ∈ [0,1]^{16×16}（3 层 3×3 卷积，宽 24）→ 质心偏移 δ_{i}、表面深度 ζ_{i}（中位数 ±6 cm 内的均值）"),
             ("c", "一阶矩 → 位置与深度",
              "û = Σ_{i} w^{c}_{i} (c(i) + δ_{i})，ζ̂ = Σ_{i} w^{c}_{i} ζ_{i}；c(i) 为格子中心"),
             ("d", "读出 MLP → 修正与不确定度",
              "û 修正 ≤ 2 px；ẑ = ζ̂ + 0.02 + 0.06·sigm(·) m；输出 log σ_{uv}、log σ_{z}"),
             ("e", "found 头", "found = sigmoid(线性(h_{CLS}))：物体是否在收到的 patch 里")]
    for i, (lt, hd, tx) in enumerate(heads):
        y = 1.42 + i * 1.08
        badge(s, 0.5, y + 0.04, 0.34, lt, "orange", size=12)
        add_text(s, 0.98, y, 7.1, 1.0, [{"t": hd, "size": 14, "bold": True, "color": "orange_d",
                                         "after": 2},
                                        {"t": tx, "size": 13}], name=f"head {lt}")
    x0 = 8.4
    add_shape(s, x0, 1.38, 4.43, 5.45, fill="panel", name="t2 output card")
    add_text(s, x0 + 0.2, 1.48, 4.0, 0.36, ["t = 2 这一帧的实际输出"], size=14, bold=True)
    rows = [("云端 softmax w^{c}", "  ".join(f"#{i} {wm2[i]:.3f}" for i in tx2)),
            (f"真实占比（收到的 {tot} 像素）", "  ".join(f"#{i} {sh[i] / tot:.3f}" for i in tx2)),
            ("found", f"{float(S['found_p'][K2]):.3f}（> 0.5，送入滤波）"),
            ("自报不确定度", f"σ_{{uv}} = {float(S['sig_uv'][K2]):.2f} px，σ_{{z}} = "
                        f"{mm(float(S['sig_z'][K2]))} mm"),
            ("实际误差", f"像素 {float(S['e_uv'][K2]):.2f} px，深度 {mm(float(S['e_z'][K2]))} mm，"
                     f"3D {mm(float(S['e_3d'][K2]))} mm"),
            ("云端熵", f"H(w^{{c}}) = {float(S['H_meas'][K2]):.2f}，含义与边端熵相同")]
    y = 1.95
    for hd, val in rows:
        add_text(s, x0 + 0.2, y, 4.05, 0.8, [{"t": hd, "size": 12, "color": "muted", "after": 1},
                                             {"t": val, "size": 13, "bold": True}],
                 name=f"out {hd}")
        y += 0.8
    caption(s, "误差为与仿真真值之差；σ 已按验证集校准。数据：与图 5 同一次运行的逐步日志（tau0.95_noprior_r2）。")
    add_slide_number(s)


def s_backproj(prs, L, A):
    s = content_slide(prs, L, "⑧ 反投影：像素 + 深度 → 世界坐标", [8], (
        "MeasureNet 给出的是图像坐标 (û, v̂) 和沿光轴的深度 ẑ。先用针孔模型换到相机坐标，"
        "再用拍摄时刻的相机位姿换到世界坐标，得到测量 m_t。横向不确定度由像素不确定度乘 ẑ/f 得到，"
        "和深度不确定度一起旋转到世界坐标，就是协方差 Σ_t。found 不到 0.5 的测量不进滤波器。"))
    O = (1.1, 4.3)
    xp, yp = 2.3, 3.75
    bx = 5.4
    by = O[1] + (yp - O[1]) / (xp - O[0]) * (bx - O[0])
    add_line(s, O[0], O[1], 6.25, O[1], color="muted", lw=1.0, dash=True, name="optical axis")
    add_text(s, 4.2, 4.33, 2.1, 0.3, ["光轴（相机 −z 方向）"], size=11, color="muted", align="r")
    add_line(s, xp, 2.9, xp, 5.65, color="blue", lw=3.0, name="image plane")
    add_text(s, 1.3, 2.5, 2.0, 0.35, ["像平面 224×224"], size=12, color="blue_d", align="c")
    add_line(s, O[0], O[1], bx, by, color="orange", lw=1.5, name="ray")
    add_shape(s, O[0] - 0.09, O[1] - 0.09, 0.18, 0.18, fill="ink", shape=MSO_SHAPE.OVAL,
              name="camera center")
    add_text(s, 0.5, 4.45, 1.6, 0.55, ["相机中心", "(R_{c}, o_{c})"], size=11, color="ink2")
    add_shape(s, xp - 0.07, yp - 0.07, 0.14, 0.14, fill="orange", shape=MSO_SHAPE.OVAL,
              name="pixel")
    add_text(s, 1.2, 3.25, 1.0, 0.34, ["(û, v̂)"], size=13, bold=True, color="orange_d",
             align="r")
    add_shape(s, bx - 0.42, by - 0.26, 0.84, 0.52, fill=None, line="green", lw=1.5, dash=True,
              shape=MSO_SHAPE.OVAL, name="covariance ellipse")
    add_shape(s, bx - 0.17, by - 0.17, 0.34, 0.34, fill="orange", shape=MSO_SHAPE.OVAL,
              name="object")
    add_text(s, bx + 0.45, by - 0.45, 0.8, 0.35, ["Σ_{t}"], size=14, bold=True, color="green_d")
    add_text(s, 3.0, 1.55, 3.3, 0.6, ["m_{t} = o_{c} + R_{c} p_{c}（世界坐标）"], size=13,
             color="ink")
    add_line(s, bx, by + 0.2, bx, 6.45, color="muted", lw=0.75, dash=True)
    add_arrow(s, O[0], 5.95, xp, 5.95, color="ink2", lw=1.0, tail=True)
    add_text(s, 1.0, 5.6, 1.4, 0.3, ["f = 202.1 px"], size=11, color="ink2", align="c")
    add_arrow(s, O[0], 6.45, bx, 6.45, color="ink2", lw=1.0, tail=True)
    add_text(s, 2.2, 6.5, 2.6, 0.3, ["ẑ：沿光轴的深度"], size=12, color="ink2", align="c")
    steps = [
        "焦距：f = 112 / tan(29°) = 202.1 px（fov_{y} = 58°，图像宽 224 px）",
        "相机坐标：p_{c} = ( (û − 112)·ẑ / f，−(v̂ − 112)·ẑ / f，−ẑ )",
        "世界坐标：m_{t} = o_{c} + R_{c} p_{c}，(R_{c}, o_{c}) 是拍摄时刻的相机位姿（里程计 + 运动学）",
        "协方差：Σ_{t} = R_{c} diag(σ_{ℓ}^{2}, σ_{ℓ}^{2}, σ_{z}^{2}) R_{c}^{T}，σ_{ℓ} = ẑ σ_{uv} / f",
        "门限：found > 0.5 且 ẑ > 0.1 m 才送入 EKF（实现中 σ_{ℓ} ≥ 1 mm，σ_{z} ≥ 2 mm）",
    ]
    y = 1.42
    for i, tx in enumerate(steps):
        badge(s, 6.75, y + 0.03, 0.32, i + 1, "orange", size=12)
        add_text(s, 7.2, y, 5.63, 0.85, [tx], size=13, name=f"bp step {i + 1}")
        y += 0.9
    box_text(s, 6.75, 6.0, 6.08, 0.85, [
        {"t": "举例：ẑ = 2 m、σ_{uv} = 0.15 px 时，横向 σ_{ℓ} ≈ 1.5 mm", "size": 13}],
        fill="orange_t", anchor="m", name="example")
    add_slide_number(s)


def s_ekf_model(prs, L, A):
    s = content_slide(prs, L, "⑨ 物理 EKF：状态与三种模式", [9], (
        "单帧图像只有位置，没有速度，而策略对速度很敏感，所以服务器用带阻尼的抛体模型做 EKF，"
        "阻尼 k 和重力 g 也作为状态在线估计。滤波器有三种模式：持球时静止，检测到出手后进入飞行，"
        "物体靠近手腕且测量不再符合弹道时吸附到手上，之后跟着手腕走。"))
    cards = [
        ("状态", "x = [p; v; k; g] ∈ ℝ^{8}：位置 3、速度 3、阻尼 k、重力 g（后两项在线估计）"),
        ("运动模型（闭式积分）", "v(t+δ) = v_{∞} + (v − v_{∞}) e^{−kδ}\n"
                         "p(t+δ) = p + v_{∞}δ + (v − v_{∞})(1 − e^{−kδ}) / k，v_{∞} = −(g/k) e_{z}"),
        ("更新", "测量 m_{t} = p_{t} + ν_{t}，ν_{t} ~ N(0, Σ_{t})，Joseph 形式；"
               "没有测量（K_{t} = 0 或 found ≤ 0.5）时只预测"),
        ("为什么要滤波", "单帧不含速度；把给策略的速度乘 0.9 或 1.1，成功率分别下降 13 和 32 个百分点"),
    ]
    y = 1.4
    for hd, tx in cards:
        lines = tx.split("\n")
        paras = [{"t": hd, "size": 14, "bold": True, "color": "green_d", "after": 3}] + \
            [{"t": ln, "size": 13, "after": 2} for ln in lines]
        box_text(s, 0.5, y, 5.9, 1.25, paras, fill="green_t", anchor="m", pad=0.15,
                 name=f"ekf card {hd}")
        y += 1.37
    xs3 = [6.75, 8.865, 10.98]
    names = ["静止（持球）", "飞行", "吸附（在手上）"]
    for x, nm in zip(xs3, names):
        box_text(s, x, 1.45, 1.85, 0.8, [nm], fill="white", line="green", lw=2.0, size=14,
                 bold=True, align="c", anchor="m", radius=0.15, pad=0.08, name=f"state {nm}")
    add_arrow(s, 8.6, 1.85, 8.865, 1.85, color="green_d", lw=2.0)
    add_arrow(s, 10.715, 1.85, 10.98, 1.85, color="green_d", lw=2.0)
    box_text(s, 6.75, 2.45, 3.0, 1.2, [
        {"t": "出手检测", "size": 13, "bold": True, "after": 2},
        {"t": "NIS > 16.27（χ^{2}_{3} 的 99.9%），且新息向上超过 2σ", "size": 12, "color": "ink2"}],
        fill="panel", anchor="m", name="throw rule")
    box_text(s, 9.9, 2.45, 2.93, 1.2, [
        {"t": "吸附条件", "size": 13, "bold": True, "after": 2},
        {"t": "离手腕 < 0.15 m，且没有测量或测量偏离弹道（> 21.11）", "size": 12, "color": "ink2"}],
        fill="panel", anchor="m", name="attach rule")
    add_text(s, 6.75, 3.85, 6.08, 3.0, [
        {"t": "静止：持球时对测量取平均。", "size": 13, "bullet": True, "after": 5},
        {"t": "飞行初始化：出手时刻未知，每个周期取 10 个假设，覆盖最近 n+1 个周期；"
              "每个假设结合手持位置的位移和抛掷速度先验，混合后取前两阶矩。", "size": 13, "bullet": True,
         "after": 5},
        {"t": "吸附：物体跟随腕部位姿（本体感受，实时）加固定偏移。", "size": 13, "bullet": True,
         "after": 5},
        {"t": "防手指误检：最大标准差 < 2 cm 才算“精确”。飞行中不精确的离弧测量直接丢弃；吸附后只有精确且不一致的测量才会重新吸附或脱离。",
         "size": 13, "bullet": True},
    ], name="mode notes")
    add_slide_number(s)


def s_ekf_run(prs, L, A):
    mode = S["mode"].astype(int)
    epos, evel = S["e_pos"] * 1000, S["e_vel"]
    t27 = st(27)

    def split(v):
        return [[v[k] if mode[k] == md else None for k in range(NSTEP)] for md in (1, 2, 3)]

    s = content_slide(prs, L, "⑨ 本回合中的 EKF", [9, 10], (
        "上图是位置误差，下图是速度误差，颜色表示 EKF 所处的模式。出手时刻检测到抛出后，速度误差很快降到 4 cm/s 以下；"
        "飞行中位置误差 3 到 8 mm。t = 19 起物体在手里被挡住，K = 0，EKF 已经吸附，跟着手腕走。"
        "t = 27 的测量深度偏了 33 cm，但网络自己报的深度不确定度也有 18 cm，滤波器忽略了它。"))
    names = ["静止（持球）", "飞行", "吸附（在手上）"]
    cols = ["muted", "green", "purple"]
    for ci, (vals, ttl, vmax, major, fmt, top) in enumerate((
            (split(epos), "位置误差（mm）", 30, 10, "0", 1.38),
            (split(evel), "速度误差（m/s）", 1.0, 0.25, "0.00", 4.12))):
        ch = xy_chart(s, 0.5, top, 8.0, 2.7, list(zip(names, vals)), ttl)
        chart_title(ch, ttl, size=12)
        if ci == 0:
            legend(ch, XL_LEGEND_POSITION.TOP)
        else:
            ch.has_legend = False
        style_xy_axes(ch, 0, vmax, major, fmt, xtitle="出手后的控制步" if ci == 1 else None)
        for j, col in enumerate(cols):
            style_line(ch.plots[0].series[j], col, width=2.0, marker=XL_MARKER_STYLE.CIRCLE,
                       msize=4)
    fl = (mode == 2) & (np.arange(NSTEP) < st(18))
    fl_v = (mode == 2) & (np.arange(NSTEP) > st(0)) & (np.arange(NSTEP) < st(18))
    occl = (E["K"] == 0)
    calls = [
        ("t = 0 出手", f"检测到抛出，转入飞行；速度误差 {evel[st(0)]:.3f} m/s，t = 1 起 "
                     f"< {math.ceil(evel[fl_v].max() * 100) / 100:.2f} m/s"),
        ("飞行中", f"位置误差 {epos[fl].min():.0f}–{epos[fl].max():.0f} mm，速度误差 "
                f"{evel[fl_v].min():.2f}–{evel[fl_v].max():.2f} m/s"),
        (f"t = 19–26 被手挡住", f"K = 0，不发送；EKF 已吸附到手上，位置误差 "
                             f"{epos[occl].min():.0f}–{epos[occl].max():.0f} mm；"
                             f"接触瞬间速度误差短暂升到 {evel[st(18)]:.1f}–{evel[st(19)]:.1f} m/s"),
        ("t = 27 测量出错", f"深度偏了 {abs(float(S['e_z'][t27])) * 100:.1f} cm，但自报 σ_{{z}} = "
                        f"{float(S['sig_z'][t27]) * 100:.1f} cm（不精确）→ 被忽略，误差仍为 "
                        f"{epos[t27]:.0f} mm"),
    ]
    y = 1.4
    for hd, tx in calls:
        add_text(s, 8.8, y, 4.03, 1.3, [{"t": hd, "size": 14, "bold": True, "color": "green_d",
                                         "after": 2},
                                        {"t": tx, "size": 12}], name=f"callout {hd}")
        y += 1.37
    caption(s, "误差 = 估计与仿真真值之差，在策略坐标系中计算。数据：与图 5 同一次运行的逐步日志（tau0.95_noprior_r2）。")
    add_slide_number(s)


def s_delay(prs, L, A):
    s = content_slide(prs, L, "⑩ 延迟补偿：把估计推到当前时刻", [10], (
        "服务器手里最新的包是在 c_t 步拍的，现在已经是 t 步。包到达时，先对中间被跳过的帧补做预测，"
        "再用拍摄时刻的腕部位姿处理这个包，最后把状态往前预测 n = t − c_t 步。吸附在手上时直接用当前腕部位姿。"
        "出手后的头几步服务器还没收到出手后的帧，这是任何接收端都消除不了的盲区。图 5 的回合 d = 0，n = 0。"))
    xs6 = [1.3 + 2.15 * k for k in range(6)]
    labs = ["c′", "c′+1", "c′+2", "c_{t}", "c_{t}+1", "t（当前）"]
    ya = 3.05
    add_arrow(s, 0.8, ya, 12.75, ya, color="ink2", lw=1.5, name="time axis")
    for x, lb in zip(xs6, labs):
        add_line(s, x, ya - 0.08, x, ya + 0.08, color="ink2", lw=1.5)
        add_text(s, x - 0.7, ya + 0.12, 1.4, 0.32, [lb], size=13, align="c", bold=True)
    kinds = [("更新", "green", True), ("只预测（跳过）", "green", False),
             ("只预测（跳过）", "green", False), ("更新（拍摄时刻腕部位姿）", "green", True)]
    for x, (lb, col, filled) in zip(xs6, kinds):
        add_shape(s, x - 0.13, ya - 0.55, 0.26, 0.26, fill=col if filled else "white", line=col,
                  lw=1.5, shape=MSO_SHAPE.OVAL)
        add_text(s, x - 1.05, ya - 0.95, 2.1, 0.32, [lb], size=12, color="green_d", align="c")
    add_arrow(s, xs6[3] + 0.2, 1.75, xs6[5], 1.75, color="green_d", lw=2.0, name="prediction")
    add_text(s, xs6[3] + 0.2, 1.33, xs6[5] - xs6[3], 0.4,
             ["预测 n = t − c_{t} 步：x̂(t | c_{t}) = Φ^{n}( x̂(c_{t} | c_{t}) )"], size=14, bold=True,
             color="green_d", align="c")
    add_arrow(s, xs6[3], 3.75, xs6[5] - 0.1, 3.75, color="purple", lw=2.0, name="packet transit")
    add_text(s, xs6[3], 3.82, xs6[5] - xs6[3], 0.32, ["包 c_{t} 在链路上（本例 d_{t} = 2）"],
             size=12, color="purple_d", align="c")
    add_arrow(s, xs6[0], 3.75, xs6[1] + 0.6, 3.75, color="purple", lw=1.25, dash=True)
    add_text(s, xs6[0] - 0.4, 3.82, 3.0, 0.32, ["包 c′ 占用链路，c′+1、c′+2 被跳过"], size=12,
             color="purple_d")
    box_text(s, 0.5, 4.45, 6.0, 2.0, [
        {"t": "飞行中", "size": 14, "bold": True, "color": "green_d", "after": 4},
        {"t": "包到达时：先给被跳过的帧补做预测步，再用拍摄时刻的腕部位姿处理这个包", "size": 13,
         "bullet": True, "after": 3},
        {"t": "输出 Φ^{n}：n 次闭式弹道传播，n = t − c_{t}", "size": 13, "bullet": True,
         "after": 3},
        {"t": "不需要额外带宽；图 5 的回合 d = 0，所以 n = 0", "size": 13, "bullet": True},
    ], fill="green_t", name="flight card")
    box_text(s, 6.83, 4.45, 6.0, 2.0, [
        {"t": "吸附与盲区", "size": 14, "bold": True, "color": "green_d", "after": 4},
        {"t": "吸附时：直接用当前腕部位姿（本体感受，实时）加存储的偏移", "size": 13, "bullet": True,
         "after": 3},
        {"t": "盲区（注释 1）：出手后的前 d 步，收到的帧仍显示持球，任何接收端都看不到出手；"
              "出手速度 2–3 m/s 时每步误差约增 8–12 cm", "size": 13, "bullet": True, "after": 3},
        {"t": "最后换到策略坐标：以机械臂基座为原点，按底盘朝向旋转；速度 = (p̂_{t} − p̂_{t−1}) × 25 Hz",
         "size": 13, "bullet": True},
    ], fill="panel", name="attach card")
    add_slide_number(s)


def s_policy(prs, L, A):
    s = content_slide(prs, L, "⑪⑫ 策略的输入、输出与下行", [11, 12], (
        "策略的输入是 30 维：24 维本体感受来自 108 B 状态头，不延迟；6 维物体位置和速度来自云端 EKF。"
        "策略是用真实物体状态训练好的，本文不改动它。输出 18 维动作：底盘 2、机械臂 4、手 12，"
        "按 float32 下发就是 72 B。机器人把动作截断到 [−1, 1] 后乘以各自的系数交给执行器。"))
    add_text(s, 0.5, 1.38, 6.0, 0.36, [[("输入 s_{t} ∈ ℝ^{30}", {"size": 15, "bold": True})]])
    segs = [("底盘速度", 2, False), ("末端位置", 3, False), ("末端姿态", 4, False), ("末端速度", 3, False),
            ("物体位置", 3, True), ("物体速度", 3, True), ("手指关节", 12, False)]
    x, unit = 0.5, 12.33 / 30
    for nm, n, obj in segs:
        box_text(s, x, 1.8, n * unit, 0.72, [{"t": nm, "size": 12, "bold": True, "after": 0},
                                              {"t": str(n), "size": 11}],
                 fill="green_t" if obj else "policy_t", line="green" if obj else "white", lw=1.5,
                 align="c", anchor="m", pad=0.03, radius=0.03, name=f"s {nm}")
        x += n * unit
    add_shape(s, 0.5, 2.67, 0.22, 0.22, fill="policy_t", shape=MSO_SHAPE.RECTANGLE)
    add_text(s, 0.8, 2.62, 5.4, 0.32, ["本体感受 24 维：来自 108 B 状态头，不延迟"], size=12,
             color="ink2")
    add_shape(s, 6.5, 2.67, 0.22, 0.22, fill="green_t", line="green", lw=1.0,
              shape=MSO_SHAPE.RECTANGLE)
    add_text(s, 6.8, 2.62, 6.0, 0.32, ["物体状态 ŝ^{o}_{t}：云端 EKF 的估计（策略坐标系）"], size=12,
             color="ink2")
    box_text(s, 4.17, 3.15, 5.0, 0.85, [
        {"t": "冻结策略 π_{T}", "size": 15, "bold": True, "color": "white", "after": 1},
        {"t": "用真实物体状态强化学习训练，本文不改动", "size": 12, "color": "white"}],
        fill="policy", align="c", anchor="m", name="policy box")
    add_arrow(s, 6.67, 2.98, 6.67, 3.15, color="ink2", lw=1.5)
    add_arrow(s, 6.67, 4.0, 6.67, 4.45, color="ink2", lw=1.5)
    add_text(s, 0.5, 4.1, 6.0, 0.36, [[("输出 a_{t} ∈ ℝ^{18}", {"size": 15, "bold": True})]])
    x, unit = 0.5, 12.33 / 18
    for nm, n, k in (("底盘", 2, "×1.5"), ("机械臂", 4, "×0.025"), ("手", 12, "×0.15")):
        box_text(s, x, 4.5, n * unit, 0.72, [{"t": f"{nm} {n}", "size": 13, "bold": True,
                                              "color": "white", "after": 0},
                                             {"t": f"缩放 {k}", "size": 11, "color": "white"}],
                 fill="policy", line="white", lw=1.5, align="c", anchor="m", pad=0.03,
                 radius=0.03, name=f"a {nm}")
        x += n * unit
    box_text(s, 0.5, 5.5, 12.33, 1.35, [
        {"t": "⑫ 下行消息：a_{t}，18 个 float32 = 72 B / 步（25 Hz 时约 14.4 kb/s）", "size": 15,
         "bold": True, "color": "purple_d", "after": 4},
        {"t": "机器人把 a_{t} 截断到 [−1, 1]，乘以上面的系数交给执行器。下行只有动作，机器人不接收服务器的其他信息（约束 C1）。",
         "size": 13}], fill="purple_t", anchor="m", pad=0.2, name="downlink card")
    add_slide_number(s)


def s_table(prs, L, A):
    s = content_slide(prs, L, "汇总：每一步的输入与输出", ALL, (
        "把 12 步的输入、输出和规模放在一张表里，方便对照。蓝色是机器人上的步骤，紫色是链路，橙色是服务器。"))
    rows = [
        ("① 采集", "端", "场景", "RGB-D 224×224", f"整帧 {FULL_B:,} B"),
        ("② 缩略图", "端", "RGB-D 224×224", "5×56×56", "4×4 池化"),
        ("③ 选择器", "端", "5×56×56", "197 个 logit → softmax ρ", "35,666 参数，18.5 MMAC"),
        ("④ 预算规则", "端", "w（196 维）、ρ_{abs}", "K_{t} 与 patch 编号", f"t = 2：K = {k2}"),
        ("⑤ 打包", "端", "K_{t} 个 patch + 27 个 float", "B_{t} = 1281·K_{t} + 108 B",
         f"t = 2：{B2:,} B"),
        ("⑥ 上行", "链路", "数据包", "在 t + d_{t} 步可用", "d_{t} = ⌈8B_{t}/(CΔ)⌉"),
        ("⑦ MeasureNet", "云", "K_{t} 个 4×16×16 patch + 编号", "(û, v̂, ẑ, σ_{uv}, σ_{z}, found)",
         "0.72 M 参数，≈4 MMAC/patch"),
        ("⑧ 反投影", "云", "(û, v̂, ẑ)、相机位姿", "m_{t} ∈ ℝ^{3}、Σ_{t}", "f = 202.1 px"),
        ("⑨ EKF", "云", "m_{t}、Σ_{t}、腕部位姿", "x = [p, v, k, g] 与模式", "8 维状态"),
        ("⑩ 延迟补偿", "云", "x̂(c_{t} | c_{t})、n = t − c_{t}", "p̂_{t} 与差分速度", "不占带宽"),
        ("⑪ 策略 π_{T}", "云", "s_{t} ∈ ℝ^{30}", "a_{t} ∈ ℝ^{18}", "冻结，不改动"),
        ("⑫ 下行", "链路", "a_{t}", "执行器指令", "72 B / 步"),
    ]
    side_fill = {"端": "blue_t", "链路": "purple_t", "云": "orange_t"}
    add_table(s, 0.5, 1.38, [1.85, 0.75, 3.35, 3.4, 2.98], ["步骤", "位置", "输入", "输出", "规模 / 本例"],
              rows, row_h=0.42, size=12, name="summary table",
              fills=lambda r, c: side_fill[rows[r][1]] if c == 1 else None,
              aligns=["l", "c", "l", "l", "l"])
    add_slide_number(s)


def s_takeaways(prs, L, A):
    s = prs.slides.add_slide(L)
    dark(s)
    s.shapes.title.text = ""
    fill_tf(s.shapes.title.text_frame, ["要点"], size=36, bold=True, color="white", anchor="m")
    items = [("1", "机器人只负责选块",
              "18.5 MMAC 的 CNN 加一个阈值规则。平均每帧 1.84 个 patch，图像部分 2.35 KB，是全帧的 1/107。"),
             ("2", "softmax 就是像素占比",
              "训练目标让 w_{i} 等于物体像素的期望占比：τ 是期望覆盖率，e^{H} 决定需要几块，缺席类决定什么都不发。"),
             ("3", "云端把位置变成状态",
              "MeasureNet 给出位置和不确定度，物理 EKF 恢复速度并补偿延迟。零延迟时成功率 0.781（全帧 0.813，差异不显著）；"
              "带宽降到 0.5 Mb/s 仍有 0.72。")]
    for i, (n, hd, tx) in enumerate(items):
        x = 0.5 + i * 4.18
        add_shape(s, x, 1.85, 3.97, 3.75, fill=HEX["navy2"], radius=0.12, name=f"takeaway {n}")
        add_text(s, x + 0.3, 2.05, 3.4, 0.85, [n], size=40, bold=True, color=HEX["navy_kicker"])
        add_text(s, x + 0.3, 2.95, 3.4, 0.6, [hd], size=22, bold=True, color="white")
        add_text(s, x + 0.3, 3.7, 3.4, 1.8, [tx], size=16, color="E6EBF2", spacing=1.1)
    s.notes_slide.notes_text_frame.text = (
        "三句话总结：机器人只做轻量的选块；选择器的 softmax 有明确的概率含义，阈值就是覆盖率；"
        "云端用测量网络加物理滤波把位置变成可用的状态，所以传得很少也能接住，带宽低时优势更明显。")


# --------------------------------------------------------------------------- #
# sections + theme (post-processing)
# --------------------------------------------------------------------------- #
def add_sections(prs, sections):
    P14 = "http://schemas.microsoft.com/office/powerpoint/2010/main"
    pres = prs.part._element
    ids = [e.get("id") for e in pres.find(qn("p:sldIdLst")).findall(qn("p:sldId"))]
    ext_lst = pres.find(qn("p:extLst"))
    if ext_lst is None:
        ext_lst = etree.SubElement(pres, qn("p:extLst"))
    ext = etree.SubElement(ext_lst, qn("p:ext"))
    ext.set("uri", "{521415D9-36F7-43E2-AB2F-B90AF26B5E84}")
    lst = etree.SubElement(ext, f"{{{P14}}}sectionLst", nsmap={"p14": P14})
    for name, idxs in sections:
        sec = etree.SubElement(lst, f"{{{P14}}}section")
        sec.set("name", name)
        sec.set("id", "{" + str(uuid.uuid4()).upper() + "}")
        sl = etree.SubElement(sec, f"{{{P14}}}sldIdLst")
        for i in idxs:
            etree.SubElement(sl, f"{{{P14}}}sldId").set("id", ids[i])


def patch_theme(path):
    A_NS = "http://schemas.openxmlformats.org/drawingml/2006/main"
    ns = {"a": A_NS}
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        data = {n: z.read(n) for n in names}
        infos = {n: z.getinfo(n) for n in names}
    for n in names:
        if re.match(r"ppt/theme/theme\d+\.xml$", n):
            root = etree.fromstring(data[n])
            cs = root.find(".//a:clrScheme", ns)
            cs.set("name", "Pipeline")
            for slot, hx in THEME_COLORS.items():
                el = cs.find(f"a:{slot}", ns)
                for c in list(el):
                    el.remove(c)
                etree.SubElement(el, f"{{{A_NS}}}srgbClr").set("val", hx)
            fs = root.find(".//a:fontScheme", ns)
            fs.set("name", "Pipeline")
            for which in ("a:majorFont", "a:minorFont"):
                f = fs.find(which, ns)
                f.find("a:latin", ns).set("typeface", "Arial")
                f.find("a:ea", ns).set("typeface", "Microsoft YaHei")
                for fe in f.findall("a:font", ns):
                    if fe.get("script") in ("Hans", "Hant"):
                        fe.set("typeface", "Microsoft YaHei")
            data[n] = etree.tostring(root, xml_declaration=True, encoding="UTF-8", standalone=True)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for n in names:
            z.writestr(infos[n], data[n])
    with open(path, "wb") as f:
        f.write(buf.getvalue())


def main():
    A = make_assets()
    prs, L_title, L = setup()
    builders = [s_title, s_overview, s_sequence, s_frame, s_selector_net, s_softmax, s_budget,
                s_episode, s_packet, s_link, s_capacity, s_tokens, s_meas_out, s_backproj,
                s_ekf_model, s_ekf_run, s_delay, s_policy, s_table, s_takeaways]
    for b in builders:
        b(prs, L_title if b is s_title else L, A)
    add_sections(prs, [("总览", [0, 1, 2]), ("端侧", [3, 4, 5, 6, 7]), ("消息与链路", [8, 9, 10]),
                       ("云端", [11, 12, 13, 14, 15, 16, 17]), ("汇总", [18, 19])])
    prs.save(OUT)
    patch_theme(OUT)
    print("wrote", OUT, "slides:", len(prs.slides))


if __name__ == "__main__":
    main()
