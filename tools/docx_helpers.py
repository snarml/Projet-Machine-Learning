"""Petits utilitaires python-docx pour générer le rapport."""
from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt, Cm, RGBColor

PRIMARY = RGBColor(0x1F, 0x3A, 0x5F)
ACCENT = "1F3A5F"
LIGHT = "E8EEF5"


class Report:
    def __init__(self):
        self.doc = Document()
        self.fig_n = 0
        self.tab_n = 0
        s = self.doc.sections[0]
        s.page_height, s.page_width = Cm(29.7), Cm(21.0)
        s.left_margin = s.right_margin = Cm(2.2)
        s.top_margin = s.bottom_margin = Cm(2.0)
        st = self.doc.styles
        st["Normal"].font.name = "Calibri"
        st["Normal"].font.size = Pt(11)
        st["Normal"]._element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
        st["Normal"].paragraph_format.space_after = Pt(6)
        st["Normal"].paragraph_format.line_spacing = 1.15
        for name, size in [("Title", 26), ("Heading 1", 18), ("Heading 2", 14), ("Heading 3", 12)]:
            f = st[name].font
            f.name, f.size, f.bold, f.color.rgb = "Calibri", Pt(size), True, PRIMARY
            st[name].paragraph_format.space_before = Pt(14 if name == "Heading 1" else 10)
            st[name].paragraph_format.space_after = Pt(6)
            st[name].paragraph_format.keep_with_next = True
        self._footer_page_numbers()

    # ------------------------------------------------------------------ structure
    def _footer_page_numbers(self):
        p = self.doc.sections[0].footer.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run()
        for t, txt in [("begin", None), (None, "PAGE"), ("end", None)]:
            if t:
                el = OxmlElement("w:fldChar"); el.set(qn("w:fldCharType"), t); run._r.append(el)
            else:
                el = OxmlElement("w:instrText"); el.set(qn("xml:space"), "preserve"); el.text = txt; run._r.append(el)

    def toc(self):
        p = self.doc.add_paragraph()
        run = p.add_run()
        for t, txt in [("begin", None), (None, 'TOC \\o "1-2" \\h \\z \\u'), ("separate", None)]:
            if t:
                el = OxmlElement("w:fldChar"); el.set(qn("w:fldCharType"), t); run._r.append(el)
            else:
                el = OxmlElement("w:instrText"); el.set(qn("xml:space"), "preserve"); el.text = txt; run._r.append(el)
        r2 = p.add_run("(Table des matières — clic droit > Mettre à jour les champs dans Word)")
        r2.italic = True
        el = OxmlElement("w:fldChar"); el.set(qn("w:fldCharType"), "end"); p.add_run()._r.append(el)

    def page_break(self):
        self.doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)

    def h1(self, t): self.doc.add_heading(t, level=1)
    def h2(self, t): self.doc.add_heading(t, level=2)
    def h3(self, t): self.doc.add_heading(t, level=3)

    # ------------------------------------------------------------------ texte
    def p(self, text, italic=False, align=None, size=None, bold=False, color=None):
        """Paragraphe ; **gras** pris en charge."""
        par = self.doc.add_paragraph()
        if align == "center": par.alignment = WD_ALIGN_PARAGRAPH.CENTER
        if align == "justify": par.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        self._runs(par, text, italic=italic, size=size, bold=bold, color=color)
        return par

    def _runs(self, par, text, italic=False, size=None, bold=False, color=None):
        parts = text.split("**")
        for i, part in enumerate(parts):
            if not part: continue
            for k, seg in enumerate(part.split("`")):
                if not seg: continue
                r = par.add_run(seg)
                r.bold = bold or (i % 2 == 1)
                r.italic = italic
                if k % 2 == 1:                       # `code` → police à chasse fixe
                    r.font.name = "Consolas"; r.font.color.rgb = RGBColor(0x8B, 0x1E, 0x3F)
                    r.font.size = Pt((size or 11) - 1)
                elif size: r.font.size = Pt(size)
                if color and k % 2 == 0: r.font.color.rgb = color

    def bullets(self, items, style="List Bullet"):
        for it in items:
            par = self.doc.add_paragraph(style=style)
            par.paragraph_format.space_after = Pt(2)
            self._runs(par, it)

    def numbered(self, items):
        self.bullets(items, style="List Number")

    def callout(self, text, fill="FFF4E5", border="F0AD4E"):
        t = self.doc.add_table(rows=1, cols=1)
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        c = t.cell(0, 0)
        self._shade(c, fill)
        tcPr = c._tc.get_or_add_tcPr()
        borders = OxmlElement("w:tcBorders")
        for side in ["top", "left", "bottom", "right"]:
            b = OxmlElement(f"w:{side}"); b.set(qn("w:val"), "single"); b.set(qn("w:sz"), "8"); b.set(qn("w:color"), border)
            borders.append(b)
        tcPr.append(borders)
        c.paragraphs[0].text = ""
        self._runs(c.paragraphs[0], text)
        self.doc.add_paragraph().paragraph_format.space_after = Pt(0)

    # ------------------------------------------------------------------ tableaux / figures
    @staticmethod
    def _shade(cell, hexcolor):
        tcPr = cell._tc.get_or_add_tcPr()
        shd = OxmlElement("w:shd"); shd.set(qn("w:val"), "clear"); shd.set(qn("w:color"), "auto"); shd.set(qn("w:fill"), hexcolor)
        tcPr.append(shd)

    def table(self, header, rows, caption=None, widths=None, font=9):
        if caption:
            self.tab_n += 1
            cp = self.doc.add_paragraph()
            r = cp.add_run(f"Tableau {self.tab_n} — {caption}"); r.bold = True; r.font.size = Pt(9.5); r.font.color.rgb = PRIMARY
            cp.paragraph_format.keep_with_next = True
            cp.paragraph_format.space_after = Pt(2)
        t = self.doc.add_table(rows=1, cols=len(header))
        t.style = "Table Grid"
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        for j, h in enumerate(header):
            c = t.rows[0].cells[j]; c.text = ""
            run = c.paragraphs[0].add_run(str(h)); run.bold = True; run.font.size = Pt(font); run.font.color.rgb = RGBColor(255, 255, 255)
            self._shade(c, ACCENT)
        for i, row in enumerate(rows):
            cells = t.add_row().cells
            for j, v in enumerate(row):
                cells[j].text = ""
                self._runs(cells[j].paragraphs[0], str(v), size=font)
                if i % 2 == 1: self._shade(cells[j], LIGHT)
        if widths:
            for row in t.rows:
                for j, w in enumerate(widths):
                    row.cells[j].width = Cm(w)
        self.doc.add_paragraph().paragraph_format.space_after = Pt(0)
        return t

    def df_table(self, df, caption=None, index=True, fmt="{:.3f}", widths=None, font=9):
        header = ([df.index.name or ""] if index else []) + [str(c) for c in df.columns]
        rows = []
        for idx, r in df.iterrows():
            vals = [fmt.format(v) if isinstance(v, float) else v for v in r.values]
            rows.append(([idx] if index else []) + vals)
        return self.table(header, rows, caption, widths, font)

    def figure(self, path, caption, width_cm=16):
        self.fig_n += 1
        par = self.doc.add_paragraph(); par.alignment = WD_ALIGN_PARAGRAPH.CENTER
        par.add_run().add_picture(str(path), width=Cm(width_cm))
        par.paragraph_format.keep_with_next = True
        cp = self.doc.add_paragraph(); cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = cp.add_run(f"Figure {self.fig_n} — {caption}"); r.italic = True; r.font.size = Pt(9)

    def save(self, path):
        self.doc.save(str(path))
