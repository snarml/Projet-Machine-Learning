"""Utilitaires python-pptx pour la présentation de soutenance (16:9)."""
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt, Emu

NAVY = RGBColor(0x14, 0x2B, 0x47)
BLUE = RGBColor(0x2E, 0x6F, 0xB7)
RED = RGBColor(0xD9, 0x53, 0x4F)
GREEN = RGBColor(0x3C, 0x9D, 0x5D)
ORANGE = RGBColor(0xF0, 0xAD, 0x4E)
GREY = RGBColor(0x5F, 0x6B, 0x7A)
LIGHT = RGBColor(0xF2, 0xF5, 0xF9)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
W, H = Inches(13.333), Inches(7.5)


class Deck:
    def __init__(self):
        self.prs = Presentation()
        self.prs.slide_width, self.prs.slide_height = W, H
        self.blank = self.prs.slide_layouts[6]
        self.n = 0

    # ------------------------------------------------------------------ base
    def _text(self, slide, x, y, w, h, text, size=18, bold=False, color=NAVY, align=PP_ALIGN.LEFT,
              anchor=MSO_ANCHOR.TOP, font="Calibri"):
        tb = slide.shapes.add_textbox(x, y, w, h)
        tf = tb.text_frame; tf.word_wrap = True; tf.vertical_anchor = anchor
        tf.margin_left = tf.margin_right = Inches(0.05)
        lines = text if isinstance(text, list) else [text]
        for i, line in enumerate(lines):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.alignment = align
            self._runs(p, line, size, bold, color, font)
        return tb

    @staticmethod
    def _runs(p, line, size, bold, color, font="Calibri"):
        for j, part in enumerate(line.split("**")):
            if not part: continue
            for k, seg in enumerate(part.split("`")):
                if not seg: continue
                r = p.add_run(); r.text = seg
                r.font.size = Pt(size); r.font.bold = bold or (j % 2 == 1)
                r.font.color.rgb = RGBColor(0x8B, 0x1E, 0x3F) if k % 2 else color
                r.font.name = "Consolas" if k % 2 else font

    def _rect(self, slide, x, y, w, h, fill, line=None, shape=MSO_SHAPE.RECTANGLE):
        s = slide.shapes.add_shape(shape, x, y, w, h)
        s.fill.solid(); s.fill.fore_color.rgb = fill
        if line is None: s.line.fill.background()
        else: s.line.color.rgb = line
        s.shadow.inherit = False
        return s

    def _footer(self, slide):
        self.n += 1
        self._text(slide, Inches(0.5), H - Inches(0.45), Inches(9), Inches(0.3),
                   "Détection d'intrusions réseau par ML — UNSW-NB15", size=10, color=GREY)
        self._text(slide, W - Inches(1.2), H - Inches(0.45), Inches(0.8), Inches(0.3), str(self.n), size=10,
                   color=GREY, align=PP_ALIGN.RIGHT)

    # ------------------------------------------------------------------ gabarits
    def title_slide(self, title, subtitle, info):
        s = self.prs.slides.add_slide(self.blank)
        self._rect(s, 0, 0, W, H, NAVY)
        self._rect(s, Inches(0.8), Inches(2.2), Inches(0.12), Inches(2.2), BLUE)
        self._text(s, Inches(1.2), Inches(2.0), Inches(11), Inches(1.6), title, size=40, bold=True, color=WHITE)
        self._text(s, Inches(1.2), Inches(3.5), Inches(11), Inches(1), subtitle, size=20, color=RGBColor(0xC9, 0xD6, 0xE8))
        self._text(s, Inches(1.2), Inches(5.6), Inches(11), Inches(1.2), info, size=14, color=RGBColor(0xC9, 0xD6, 0xE8))
        self.n += 1
        return s

    def section(self, number, title, subtitle=""):
        s = self.prs.slides.add_slide(self.blank)
        self._rect(s, 0, 0, W, H, NAVY)
        self._text(s, Inches(1), Inches(2.4), Inches(3), Inches(1.5), number, size=72, bold=True, color=BLUE)
        self._text(s, Inches(3.3), Inches(2.7), Inches(9), Inches(1), title, size=36, bold=True, color=WHITE)
        if subtitle:
            self._text(s, Inches(3.3), Inches(3.6), Inches(9), Inches(1), subtitle, size=18, color=RGBColor(0xC9, 0xD6, 0xE8))
        self.n += 1
        return s

    def slide(self, title, kicker=None):
        s = self.prs.slides.add_slide(self.blank)
        self._rect(s, 0, 0, W, Inches(0.12), BLUE)
        if kicker:
            self._text(s, Inches(0.5), Inches(0.3), Inches(12), Inches(0.35), kicker.upper(), size=12, bold=True, color=BLUE)
        self._text(s, Inches(0.5), Inches(0.55 if kicker else 0.35), Inches(12.3), Inches(0.8), title, size=28, bold=True)
        self._footer(s)
        return s

    def bullets(self, s, x, y, w, h, items, size=16, color=NAVY, gap=6):
        tb = s.shapes.add_textbox(x, y, w, h); tf = tb.text_frame; tf.word_wrap = True
        for i, it in enumerate(items):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.space_after = Pt(gap)
            sub = it.startswith("  ")
            self._runs(p, ("– " if sub else "• ") + it.strip(), size - (2 if sub else 0), False, color)
            if sub: p.level = 1
        return tb

    def card(self, s, x, y, w, h, title, body, color=BLUE, title_size=16, body_size=13):
        self._rect(s, x, y, w, h, LIGHT)
        self._rect(s, x, y, Inches(0.08), h, color)
        self._text(s, x + Inches(0.2), y + Inches(0.1), w - Inches(0.3), Inches(0.5), title, size=title_size, bold=True, color=color)
        self._text(s, x + Inches(0.2), y + Inches(0.55), w - Inches(0.3), h - Inches(0.6), body, size=body_size, color=NAVY)

    def kpi(self, s, x, y, w, value, label, color=BLUE):
        self._text(s, x, y, w, Inches(0.9), value, size=36, bold=True, color=color, align=PP_ALIGN.CENTER)
        self._text(s, x, y + Inches(0.85), w, Inches(0.6), label, size=12, color=GREY, align=PP_ALIGN.CENTER)

    def image(self, s, path, x, y, w=None, h=None):
        return s.shapes.add_picture(str(path), x, y, width=w, height=h)

    def table(self, s, x, y, w, header, rows, col_w=None, size=12, highlight_row=None):
        t = s.shapes.add_table(len(rows) + 1, len(header), x, y, w, Inches(0.4) * (len(rows) + 1)).table
        if col_w:
            for j, cw in enumerate(col_w): t.columns[j].width = Inches(cw)
        for j, hd in enumerate(header):
            c = t.cell(0, j); c.text = ""; c.fill.solid(); c.fill.fore_color.rgb = NAVY
            self._runs(c.text_frame.paragraphs[0], str(hd), size, True, WHITE)
        for i, row in enumerate(rows, start=1):
            for j, v in enumerate(row):
                c = t.cell(i, j); c.text = ""; c.fill.solid()
                c.fill.fore_color.rgb = RGBColor(0xFF, 0xF4, 0xE5) if highlight_row == i - 1 else (LIGHT if i % 2 else WHITE)
                self._runs(c.text_frame.paragraphs[0], str(v), size, False, NAVY)
        return t

    def notes(self, s, text):
        s.notes_slide.notes_text_frame.text = text

    def save(self, path):
        self.prs.save(str(path))
