"""Helper for the final-year project report (.docx): A4, Times New Roman 12 pt, 1.5 spacing,
numbered chapters, Word TOC / list-of-figures fields, page numbers, native equations."""
from __future__ import annotations

import re
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Mm, Pt, RGBColor

from ieee_docx import M_NS

FONT = "Times New Roman"


def _field(paragraph, instr: str, placeholder: str = ""):
    """Insert a Word field (TOC, PAGE, ...)."""
    r = paragraph.add_run()
    b = OxmlElement("w:fldChar"); b.set(qn("w:fldCharType"), "begin"); r._r.append(b)
    r2 = paragraph.add_run()
    it = OxmlElement("w:instrText"); it.set(qn("xml:space"), "preserve"); it.text = instr; r2._r.append(it)
    r3 = paragraph.add_run()
    s = OxmlElement("w:fldChar"); s.set(qn("w:fldCharType"), "separate"); r3._r.append(s)
    paragraph.add_run(placeholder)
    r4 = paragraph.add_run()
    e = OxmlElement("w:fldChar"); e.set(qn("w:fldCharType"), "end"); r4._r.append(e)


class ReportDoc:
    def __init__(self):
        self.doc = Document()
        self.ch = 0
        self.sec = 0
        self.fig = 0
        self.tab = 0
        self.eq = 0
        s = self.doc.sections[0]
        s.page_width, s.page_height = Mm(210), Mm(297)
        s.left_margin = Mm(38)          # 1.5 in binding margin
        s.right_margin = s.top_margin = s.bottom_margin = Mm(25)
        self.text_width = Mm(210 - 38 - 25)
        st = self.doc.styles["Normal"]
        st.font.name, st.font.size = FONT, Pt(12)
        st.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
        pf = st.paragraph_format
        pf.line_spacing, pf.space_after, pf.space_before = 1.5, Pt(6), Pt(0)
        for name, size, before, after, center in [("Heading 1", 16, 0, 18, True), ("Heading 2", 14, 12, 6, False),
                                                  ("Heading 3", 12, 8, 4, False)]:
            h = self.doc.styles[name]
            h.font.name, h.font.size, h.font.bold = FONT, Pt(size), True
            h.font.color.rgb = RGBColor(0, 0, 0)
            h.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
            rf = h.element.rPr.rFonts
            for a in ("w:ascii", "w:hAnsi", "w:cs"):
                rf.set(qn(a), FONT)
            h.paragraph_format.space_before, h.paragraph_format.space_after = Pt(before), Pt(after)
            h.paragraph_format.keep_with_next = True
            if center:
                h.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cap = self.doc.styles["Caption"]
        cap.font.name, cap.font.size, cap.font.italic, cap.font.bold = FONT, Pt(11), False, False
        cap.font.color.rgb = RGBColor(0, 0, 0)

    # ---------------------------------------------------------------- basics
    def run(self, p, text, bold=False, italic=False, size=None, sub=False, sup=False):
        r = p.add_run(text)
        r.font.name = FONT
        if size:
            r.font.size = Pt(size)
        r.bold, r.italic = bold, italic
        r.font.subscript, r.font.superscript = sub, sup
        return r

    def rich(self, p, text, size=None):
        for tok in re.split(r"(\*\*[^*]+\*\*|\*[^*]+\*|\^[^^]+\^|~[^~]+~|`[^`]+`)", text):
            if not tok:
                continue
            if tok.startswith("**"):
                self.run(p, tok[2:-2], bold=True, size=size)
            elif tok.startswith("*"):
                self.run(p, tok[1:-1], italic=True, size=size)
            elif tok.startswith("^"):
                self.run(p, tok[1:-1], sup=True, size=size)
            elif tok.startswith("~"):
                self.run(p, tok[1:-1], sub=True, size=size)
            elif tok.startswith("`"):
                r = self.run(p, tok[1:-1], size=size or 11)
                r.font.name = "Courier New"
            else:
                self.run(p, tok, size=size)

    def para(self, text, align=WD_ALIGN_PARAGRAPH.JUSTIFY, size=None, bold=False, indent=True):
        p = self.doc.add_paragraph()
        p.alignment = align
        if indent:
            p.paragraph_format.first_line_indent = Mm(10)
        if bold:
            self.run(p, text, bold=True, size=size)
        else:
            self.rich(p, text, size=size)
        return p

    def centered(self, text, size=12, bold=False, italic=False, after=6):
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(after)
        self.run(p, text, bold=bold, italic=italic, size=size)
        return p

    def page_break(self):
        self.doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)

    def bullets(self, items):
        for it in items:
            p = self.doc.add_paragraph(style="List Bullet")
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            self.rich(p, it)

    def numbered(self, items):
        for i, it in enumerate(items, 1):
            p = self.doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.left_indent = Mm(10)
            p.paragraph_format.first_line_indent = Mm(-7)
            self.run(p, f"{i}.  ")
            self.rich(p, it)

    def code(self, text):
        for line in text.strip("\n").split("\n"):
            p = self.doc.add_paragraph()
            p.paragraph_format.line_spacing = 1.0
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.left_indent = Mm(6)
            r = self.run(p, line if line else " ", size=9.5)
            r.font.name = "Courier New"
        self.doc.add_paragraph().paragraph_format.space_after = Pt(2)

    # ---------------------------------------------------------------- structure
    def front_heading(self, text):
        """Unnumbered heading for certificate, abstract etc. (appears in TOC)."""
        self.doc.add_heading(text, level=1)

    def _new_page(self):
        if getattr(self, "_fresh_section", False):
            self._fresh_section = False
        else:
            self.page_break()

    def chapter(self, title):
        self.ch += 1
        self.sec = 0
        self.fig = self.tab = self.eq = 0
        self._new_page()
        h = self.doc.add_heading(f"CHAPTER {self.ch}\n{title.upper()}", level=1)
        return h

    def appendix(self, letter, title):
        self.ch = letter
        self.sec = 0
        self.fig = self.tab = self.eq = 0
        self.page_break()
        self.doc.add_heading(f"APPENDIX {letter}\n{title.upper()}", level=1)

    def section(self, title):
        self.sec += 1
        self.sub = 0
        self.doc.add_heading(f"{self.ch}.{self.sec}  {title}", level=2)

    def subsection(self, title):
        self.sub += 1
        self.doc.add_heading(f"{self.ch}.{self.sec}.{self.sub}  {title}", level=3)

    def toc(self, title="TABLE OF CONTENTS", instr='TOC \\o "1-3" \\h \\z \\u'):
        self.page_break()
        self.centered(title, 16, bold=True, after=12)
        p = self.doc.add_paragraph()
        _field(p, instr, "Right-click and choose Update Field.")

    def list_of(self, title, caption_label):
        self.page_break()
        self.centered(title, 16, bold=True, after=12)
        p = self.doc.add_paragraph()
        _field(p, f'TOC \\h \\z \\t "{caption_label} Caption,1"', "Right-click and choose Update Field.")

    def page_numbers(self, start_new_section=True, fmt="decimal"):
        sec = self.doc.add_section(WD_SECTION.NEW_PAGE) if start_new_section else self.doc.sections[-1]
        pg = OxmlElement("w:pgNumType"); pg.set(qn("w:start"), "1"); pg.set(qn("w:fmt"), fmt)
        sec._sectPr.append(pg)
        sec.footer.is_linked_to_previous = False
        fp = sec.footer.paragraphs[0]
        fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        _field(fp, "PAGE", "1")
        self._fresh_section = start_new_section
        return sec

    def front_page_numbers(self):
        """Lower-case roman page numbers on the front matter (first section)."""
        sec = self.doc.sections[0]
        pg = OxmlElement("w:pgNumType"); pg.set(qn("w:start"), "1"); pg.set(qn("w:fmt"), "lowerRoman")
        sec._sectPr.append(pg)
        sec.different_first_page_header_footer = True      # no number on the cover
        fp = sec.footer.paragraphs[0]
        fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        _field(fp, "PAGE", "i")

    # ---------------------------------------------------------------- floats
    def _caption_style(self, name):
        styles = self.doc.styles
        if name not in [st.name for st in styles]:
            from docx.enum.style import WD_STYLE_TYPE
            st = styles.add_style(name, WD_STYLE_TYPE.PARAGRAPH)
            st.base_style = styles["Normal"]
            st.font.name, st.font.size = FONT, Pt(11)
            st.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
            st.paragraph_format.line_spacing = 1.15
        return styles[name]

    def _caption(self, label, num, text, above=False):
        p = self.doc.add_paragraph(style=self._caption_style(f"{label} Caption"))
        p.paragraph_format.space_after = Pt(10 if not above else 4)
        if above:
            p.paragraph_format.keep_with_next = True
        self.run(p, f"{label} {self.ch}.{num}: ", bold=True, size=11)
        self.rich(p, text, size=11)

    def figure(self, path, caption, width_mm=None):
        self.fig += 1
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.keep_with_next = True
        p.add_run().add_picture(str(path), width=Mm(width_mm) if width_mm else self.text_width)
        self._caption("Figure", self.fig, caption)
        return f"{self.ch}.{self.fig}"

    def table(self, header, rows, caption, widths_mm=None, size=10.5):
        if caption:
            self.tab += 1
            self._caption("Table", self.tab, caption, above=True)
        t = self.doc.add_table(rows=1 + len(rows), cols=len(header))
        t.style = "Table Grid"
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        for j, h in enumerate(header):
            c = t.rows[0].cells[j]
            c.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
            c.paragraphs[0].paragraph_format.line_spacing = 1.0
            self.run(c.paragraphs[0], h, bold=True, size=size)
            sh = OxmlElement("w:shd"); sh.set(qn("w:val"), "clear"); sh.set(qn("w:fill"), "D9E2F3")
            c._tc.get_or_add_tcPr().append(sh)
        for i, row in enumerate(rows, 1):
            for j, v in enumerate(row):
                c = t.rows[i].cells[j]
                c.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
                c.paragraphs[0].paragraph_format.line_spacing = 1.0
                c.paragraphs[0].paragraph_format.space_after = Pt(1)
                self.rich(c.paragraphs[0], str(v), size=size)
        keep = len(rows) <= 25
        for i, row in enumerate(t.rows):
            trPr = row._tr.get_or_add_trPr()
            trPr.append(OxmlElement("w:cantSplit"))
            if i == 0:
                trPr.append(OxmlElement("w:tblHeader"))
            if keep and i < len(t.rows) - 1:
                for c in row.cells:
                    for p in c.paragraphs:
                        p.paragraph_format.keep_with_next = True
        if widths_mm:
            t.autofit = False
            for row in t.rows:
                for j, w in enumerate(widths_mm):
                    row.cells[j].width = Mm(w)
            for j, gc in enumerate(t._tbl.tblGrid.findall(qn("w:gridCol"))):
                gc.set(qn("w:w"), str(int(Mm(widths_mm[j]) / 635)))
        self.doc.add_paragraph().paragraph_format.space_after = Pt(2)
        return f"{self.ch}.{self.tab}"

    def equation(self, omml):
        self.eq += 1
        p = self.doc.add_paragraph()
        ts = p.paragraph_format.tab_stops
        ts.add_tab_stop(int(self.text_width / 2), WD_TAB_ALIGNMENT.CENTER)
        ts.add_tab_stop(int(self.text_width), WD_TAB_ALIGNMENT.RIGHT)
        self.run(p, "\t")
        p._p.append(parse_xml(f'<m:oMath {M_NS} {nsdecls("w")}>{omml}</m:oMath>'))
        self.run(p, f"\t({self.ch}.{self.eq})")
        return f"{self.ch}.{self.eq}"

    def references(self, refs):
        self.page_break()
        self.doc.add_heading("REFERENCES", level=1)
        for i, ref in enumerate(refs, 1):
            p = self.doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.left_indent = Mm(10)
            p.paragraph_format.first_line_indent = Mm(-10)
            p.paragraph_format.line_spacing = 1.15
            self.run(p, f"[{i}]\t", size=11)
            self.rich(p, ref, size=11)

    def save(self, path):
        self.doc.save(str(path))
