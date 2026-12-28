"""Briques pour les diapositives : une mise en page, une palette, des graphiques natifs."""
from __future__ import annotations

from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION, XL_TICK_LABEL_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR
from pptx.util import Emu, Inches, Pt

INK, FILM, GREY, SOFT, WARM = "10212B", "1F5F73", "5E6E77", "E9F0F2", "C4622D"   # film radio
W, H, M = 13.333, 7.5, .65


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
        s.background.fill.solid()
        s.background.fill.fore_color.rgb = rgb(INK if dark else "FFFFFF")
        t = s.shapes.title
        t.left, t.top, t.width, t.height = Inches(M), Inches(.42), Inches(W - 2 * M), Inches(1.15)
        self.fill(t.text_frame, title, 30, "FFFFFF" if dark else INK, True, "Cambria")
        t.text_frame.vertical_anchor = MSO_ANCHOR.TOP
        s.notes_slide.notes_text_frame.text = notes
        if not dark:
            self.text(s, str(self.n), W - 1.1, H - .5, .5, .3, 11, GREY)
        return s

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

    def card(self, s, x, y, w, h, big, small, color=FILM, fill=SOFT):
        r = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
        r.fill.solid()
        r.fill.fore_color.rgb = rgb(fill)
        r.line.fill.background()
        r.shadow.inherit = False
        self.text(s, big, x + .25, y + .2, w - .5, .8, 34, color, True, "Cambria")
        self.text(s, small, x + .25, y + 1.0, w - .5, h - 1.1, 15, INK)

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
                c.fill.fore_color.rgb = rgb(FILM if i == 0 else SOFT if i in hl else "FFFFFF")
                self.fill(c.text_frame, str(v), size, "FFFFFF" if i == 0 else INK, i == 0 or i in hl, gap=0)
                c.margin_left = c.margin_right = Inches(.1)
                c.margin_top = c.margin_bottom = Inches(.06)
                c.vertical_anchor = MSO_ANCHOR.MIDDLE

    def chart(self, s, cats, series, x, y, w, h, kind="bar", colors=(FILM, WARM, "8FA3AD"),
              fmt="0.000", lo=None, hi=None, labels=True, title=None):
        d = CategoryChartData()
        d.categories = cats
        for n, v in series.items():
            d.add_series(n, v)
        ty = {"bar": XL_CHART_TYPE.BAR_CLUSTERED, "col": XL_CHART_TYPE.COLUMN_CLUSTERED,
              "line": XL_CHART_TYPE.LINE_MARKERS}[kind]
        c = s.shapes.add_chart(ty, Inches(x), Inches(y), Inches(w), Inches(h), d).chart
        c.font.size, c.font.name, c.font.color.rgb = Pt(13), "Calibri", rgb(INK)
        c.has_title = bool(title)
        if title:
            self.fill(c.chart_title.text_frame, title, 14, GREY)
        c.has_legend = len(series) > 1
        if c.has_legend:
            c.legend.position, c.legend.include_in_layout = XL_LEGEND_POSITION.BOTTOM, False
        va, ca = c.value_axis, c.category_axis
        va.minimum_scale, va.maximum_scale = lo, hi
        va.major_gridlines.format.line.color.rgb = rgb("DDE4E7")
        va.format.line.fill.background()
        va.tick_labels.number_format, va.tick_labels.number_format_is_linked = fmt, False
        ca.format.line.color.rgb = rgb("B9C5CA")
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
