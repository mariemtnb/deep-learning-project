"""Briques pour les diapositives : un négatoscope (fond clair) où l'on accroche des films radio."""
from __future__ import annotations

from pathlib import Path

from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import (
    XL_CHART_TYPE,
    XL_LABEL_POSITION,
    XL_LEGEND_POSITION,
    XL_TICK_LABEL_POSITION,
)
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR
from pptx.util import Emu, Inches, Pt

# encre, film, film clair, gris du film, os ; puis les couleurs de nos cartes de chaleur
INK, FILM, FILM2, MUTED, BONE = "10212B", "142833", "21404F", "A9C3CD", "F4FAFC"
BLUE, YELLOW, HOT, SLATE = "7CC7DB", "FFC94A", "FF7A59", "4B5F69"
TITLE = "Trebuchet MS"
MASCOTTE = Path(__file__).resolve().parent / "img" / "mascotte"
W, H, M = 13.333, 7.5, .65
A = "http://schemas.openxmlformats.org/drawingml/2006/main"


def rgb(h):
    return RGBColor.from_string(h)


class Deck:
    def __init__(self):
        self.p = Presentation()
        self.p.slide_width, self.p.slide_height = Inches(W), Inches(H)
        self.n = 0

    def slide(self, title, notes, dark=False):
        s = self.p.slides.add_slide(self.p.slide_layouts[5])          # « titre seul »
        self.n += 1
        self.light(s, *(("24485A", "0B171E") if dark else ("FFFFFF", "CFE2E9")))
        t = s.shapes.title
        t.left, t.top, t.width, t.height = Inches(M), Inches(.42), Inches(W - 2 * M), Inches(1.15)
        self.fill(t.text_frame, title, 30, "FFFFFF" if dark else INK, True, TITLE)
        t.text_frame.vertical_anchor = MSO_ANCHOR.TOP
        s.notes_slide.notes_text_frame.text = notes
        if not dark:
            self.text(s, str(self.n), M, H - .45, .5, .3, 12, SLATE)
        return s

    @staticmethod
    def light(s, centre, bord):
        """Fond en dégradé rond, comme une vitre éclairée par derrière."""
        f = s.background.fill
        f.gradient()
        for stop, q in zip(f.gradient_stops, (centre, bord), strict=True):
            stop.color.rgb = rgb(q)
        g = f._fill._gradFill
        for q in g.findall(f"{{{A}}}lin"):
            g.remove(q)
        path = g.makeelement(f"{{{A}}}path", {"path": "circle"})
        path.append(g.makeelement(f"{{{A}}}fillToRect", {"l": "50000", "t": "45000", "r": "50000", "b": "55000"}))
        g.append(path)

    def film(self, s, x, y, w, h, fill=FILM, clips=1):
        """Film radio accroché : rectangle arrondi et pince(s) en haut."""
        r = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
        r.adjustments[0] = .12 / min(w, h)
        r.name = "Film"
        self.paint(r, fill)
        for k in range(clips):
            cx = x + w * (k + 1) / (clips + 1) if clips == 1 else x + (.9 if k == 0 else w - .9)
            c = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(cx - .3), Inches(y - .13), Inches(.6), Inches(.24))
            c.adjustments[0] = .35
            c.name = "Pince"
            self.paint(c, "8AA0AA")
        return r

    @staticmethod
    def paint(r, fill):
        r.fill.solid()
        r.fill.fore_color.rgb = rgb(fill)
        r.line.fill.background()
        r.shadow.inherit = False

    def mascot(self, s, pose, x, h=2.7, say=None, bx=0, by=0, bw=2.4, tail=(.62, .3), bh=.8):
        """Mascotte posée sur le bord bas (x = centre), avec une bulle si besoin."""
        p = s.shapes.add_picture(str(MASCOTTE / f"{pose}.png"), 0, 0, height=Inches(h))
        p.left, p.top = Inches(x) - p.width // 2, Inches(H - h + .12)
        p.name = "Mascotte"
        p._element.nvPicPr.cNvPr.set("descr", "Mascotte : un petit squelette avec un stéthoscope")
        if say:
            b = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGULAR_CALLOUT, Inches(bx), Inches(by), Inches(bw), Inches(bh))
            b.adjustments[0], b.adjustments[1] = tail
            self.paint(b, YELLOW)
            self.fill(b.text_frame, say, 17, INK, True, TITLE, 0)
            b.text_frame.paragraphs[0].alignment = 2
            b.text_frame.vertical_anchor = MSO_ANCHOR.MIDDLE

    @staticmethod
    def fill(tf, text, size, color, bold=False, font="Calibri", gap=6):
        tf.word_wrap = True
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
        for i, line in enumerate(text if isinstance(text, list) else [text]):
            q = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            q.alignment, q.space_after = 1, Pt(gap)
            for j, part in enumerate(line.split("**")):
                if part:
                    r = q.add_run()
                    r.text = part
                    r.font.size, r.font.name, r.font.bold = Pt(size), font, bold or j % 2 == 1
                    r.font.color.rgb = rgb(color)

    def text(self, s, text, x, y, w, h, size=16, color=INK, bold=False, font="Calibri", gap=6):
        b = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
        self.fill(b.text_frame, text, size, color, bold, font, gap)
        return b

    def card(self, s, x, y, w, h, big, small, color=YELLOW):
        self.film(s, x, y, w, h)
        self.text(s, big, x + .25, y + .25, w - .5, .8, 34, color, True, TITLE)
        self.text(s, small, x + .25, y + 1.02, w - .5, h - 1.1, 16, BONE)

    def image(self, s, path, x, y, w, h):
        """Image entière, centrée dans le cadre."""
        pic = s.shapes.add_picture(str(path), 0, 0)
        k = min(Inches(w) / pic.width, Inches(h) / pic.height)
        pic.width, pic.height = Emu(int(pic.width * k)), Emu(int(pic.height * k))
        pic.left = Inches(x) + (Inches(w) - pic.width) // 2
        pic.top = Inches(y) + (Inches(h) - pic.height) // 2
        return pic

    def table(self, s, rows, x, y, w, widths, size=14, hl=()):
        t = s.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w),
                               Inches(.42 * len(rows))).table
        for j, q in enumerate(widths):
            t.columns[j].width = Inches(w * q / sum(widths))
        for i, r in enumerate(rows):
            for j, v in enumerate(r):
                c = t.cell(i, j)
                c.fill.solid()
                c.fill.fore_color.rgb = rgb(INK if i == 0 else FILM2 if i in hl else FILM)
                self.fill(c.text_frame, str(v), size, BLUE if i == 0 else YELLOW if i in hl else BONE, i == 0 or i in hl, gap=0)
                c.margin_left = c.margin_right = Inches(.15)
                c.margin_top = c.margin_bottom = Inches(.08)
                c.vertical_anchor = MSO_ANCHOR.MIDDLE

    def chart(self, s, cats, series, x, y, w, h, kind="bar", colors=(BLUE, YELLOW, HOT),
              fmt="0.000", lo=None, hi=None, labels=True, title=None):
        self.film(s, x, y, w, h, clips=2)
        x, y, w, h = x + .15, y + .15, w - .3, h - .25
        d = CategoryChartData()
        d.categories = cats
        for n, v in series.items():
            d.add_series(n, v)
        ty = {"bar": XL_CHART_TYPE.BAR_CLUSTERED, "col": XL_CHART_TYPE.COLUMN_CLUSTERED,
              "line": XL_CHART_TYPE.LINE_MARKERS}[kind]
        c = s.shapes.add_chart(ty, Inches(x), Inches(y), Inches(w), Inches(h), d).chart
        c.font.size, c.font.name, c.font.color.rgb = Pt(13), "Calibri", rgb(BONE)
        c.has_title = bool(title)
        if title:
            self.fill(c.chart_title.text_frame, title, 14, MUTED)
        c.has_legend = len(series) > 1
        if c.has_legend:
            c.legend.position, c.legend.include_in_layout = XL_LEGEND_POSITION.BOTTOM, False
        va, ca = c.value_axis, c.category_axis
        va.minimum_scale, va.maximum_scale = lo, hi
        va.major_gridlines.format.line.color.rgb = rgb("2C4C5B")
        va.format.line.fill.background()
        va.tick_labels.number_format, va.tick_labels.number_format_is_linked = fmt, False
        ca.format.line.color.rgb = rgb("6F8A95")
        if kind == "bar":
            ca.reverse_order = True
            ca.tick_label_position = XL_TICK_LABEL_POSITION.LOW
            va.visible = False
            va.has_major_gridlines = False
        for i, q in enumerate(c.plots[0].series):
            f = q.format.line if kind == "line" else q.format.fill
            if kind == "line":
                q.smooth = False
                q.marker.format.fill.solid()
                q.marker.format.fill.fore_color.rgb = rgb(colors[i % len(colors)])
                f.width = Pt(2.25)
                f.color.rgb = rgb(colors[i % len(colors)])
            else:
                f.solid()
                f.fore_color.rgb = rgb(colors[i % len(colors)])
        if kind != "line":
            c.plots[0].gap_width = 55
        if labels:
            c.plots[0].has_data_labels = True
            dl = c.plots[0].data_labels
            dl.number_format, dl.number_format_is_linked, dl.show_value = fmt, False, True
            dl.font.size = Pt(13)
            dl.position = XL_LABEL_POSITION.ABOVE if kind == "line" else XL_LABEL_POSITION.OUTSIDE_END
        return c

    def save(self, path):
        self.p.save(str(path))
