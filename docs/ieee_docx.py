"""Small helper library that writes IEEE-conference-style .docx files with python-docx.

Layout follows the IEEE A4 conference template: Times New Roman, 24 pt title,
10 pt body, two columns (4.22 mm gap), 19 mm top / 43 mm bottom / 14.3 mm side margins,
Roman-numeral small-caps section headings, 8 pt captions and references.
Equations are written as native Word math (OMML) so they stay editable.
"""
from __future__ import annotations

import copy
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT, WD_BREAK
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Mm, Pt, RGBColor

ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII"]
FONT = "Times New Roman"
M_NS = 'xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math"'


# ======================================================================= math (OMML)
def _esc(t: str) -> str:
    return t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def m(*parts) -> str:
    """Concatenate OMML fragments; plain strings become italic math runs."""
    return "".join(p if p.startswith("<m:") else r(p) for p in parts)


def r(text: str, italic: bool = True) -> str:
    sty = "" if italic else '<m:rPr><m:sty m:val="p"/></m:rPr>'
    return f'<m:r>{sty}<w:rPr><w:rFonts w:ascii="Cambria Math" w:hAnsi="Cambria Math"/></w:rPr><m:t xml:space="preserve">{_esc(text)}</m:t></m:r>'


def t(text: str) -> str:            # upright text (function names, words)
    return r(text, italic=False)


def sub(base: str, s: str) -> str:
    return f"<m:sSub><m:e>{m(base)}</m:e><m:sub>{m(s)}</m:sub></m:sSub>"


def sup(base: str, s: str) -> str:
    return f"<m:sSup><m:e>{m(base)}</m:e><m:sup>{m(s)}</m:sup></m:sSup>"


def subsup(base: str, s: str, p: str) -> str:
    return f"<m:sSubSup><m:e>{m(base)}</m:e><m:sub>{m(s)}</m:sub><m:sup>{m(p)}</m:sup></m:sSubSup>"


def frac(num: str, den: str) -> str:
    return f"<m:f><m:num>{m(num)}</m:num><m:den>{m(den)}</m:den></m:f>"


def sqrt(x: str) -> str:
    return f'<m:rad><m:radPr><m:degHide m:val="1"/></m:radPr><m:deg/><m:e>{m(x)}</m:e></m:rad>'


def nary(op: str, lo: str, hi: str, body: str) -> str:
    hide = ""
    if not lo:
        hide += '<m:subHide m:val="1"/>'
    if not hi:
        hide += '<m:supHide m:val="1"/>'
    return (f'<m:nary><m:naryPr><m:chr m:val="{op}"/><m:limLoc m:val="undOvr"/>{hide}</m:naryPr>'
            f"<m:sub>{m(lo) if lo else ''}</m:sub><m:sup>{m(hi) if hi else ''}</m:sup><m:e>{m(body)}</m:e></m:nary>")


def paren(x: str, left="(", right=")") -> str:
    if (left, right) == ("(", ")"):
        return f"<m:d><m:e>{m(x)}</m:e></m:d>"
    return f'<m:d><m:dPr><m:begChr m:val="{left}"/><m:endChr m:val="{right}"/></m:dPr><m:e>{m(x)}</m:e></m:d>'


def under(op: str, lo: str) -> str:   # e.g. arg max under-script
    return f"<m:limLow><m:e>{m(t(op))}</m:e><m:lim>{m(lo)}</m:lim></m:limLow>"


def bar(x: str) -> str:
    return f'<m:acc><m:accPr><m:chr m:val="̄"/></m:accPr><m:e>{m(x)}</m:e></m:acc>'


# ======================================================================= document
class IEEEDoc:
    def __init__(self):
        self.doc = Document()
        self.fig_n = 0
        self.tab_n = 0
        self.eq_n = 0
        self.sec_n = 0
        self.sub_n = 0
        s = self.doc.sections[0]
        s.page_width, s.page_height = Mm(210), Mm(297)
        s.top_margin, s.bottom_margin = Mm(19), Mm(43)
        s.left_margin = s.right_margin = Mm(14.32)
        st = self.doc.styles["Normal"]
        st.font.name = FONT
        st.font.size = Pt(10)
        st.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
        pf = st.paragraph_format
        pf.space_before = pf.space_after = Pt(0)
        pf.line_spacing = 1.0
        self.col_width = Mm((210 - 2 * 14.32 - 4.22) / 2)

    # ---------------------------------------------------------------- helpers
    def _p(self, align=WD_ALIGN_PARAGRAPH.JUSTIFY, size=10, before=0, after=0, indent=None):
        p = self.doc.add_paragraph()
        p.alignment = align
        f = p.paragraph_format
        f.space_before, f.space_after = Pt(before), Pt(after)
        if indent is not None:
            f.first_line_indent = indent
        p._size = size
        return p

    @staticmethod
    def _run(p, text, bold=False, italic=False, size=None, smallcaps=False, color=None, superscript=False,
             subscript=False):
        run = p.add_run(text)
        run.font.name = FONT
        run.font.size = Pt(size or getattr(p, "_size", 10))
        run.bold, run.italic = bold, italic
        run.font.small_caps = smallcaps
        run.font.superscript = superscript
        run.font.subscript = subscript
        if color:
            run.font.color.rgb = RGBColor.from_string(color)
        return run

    def rich(self, p, text: str, size=None):
        """Very small markup: *italic*, **bold**, ^sup^, ~sub~ ([n] citations pass through)."""
        import re
        for tok in re.split(r"(\*\*[^*]+\*\*|\*[^*]+\*|\^[^^]+\^|~[^~]+~)", text):
            if not tok:
                continue
            if tok.startswith("**"):
                self._run(p, tok[2:-2], bold=True, size=size)
            elif tok.startswith("*"):
                self._run(p, tok[1:-1], italic=True, size=size)
            elif tok.startswith("^"):
                self._run(p, tok[1:-1], superscript=True, size=size)
            elif tok.startswith("~"):
                self._run(p, tok[1:-1], subscript=True, size=size)
            else:
                self._run(p, tok, size=size)

    # ---------------------------------------------------------------- front matter
    def title(self, text):
        p = self._p(WD_ALIGN_PARAGRAPH.CENTER, 24, after=6)
        self._run(p, text, size=24)

    def authors(self, people: list[dict]):
        """people: [{name, dept, org, city, email}] laid out side by side (max 3 per row)."""
        for i in range(0, len(people), 3):
            row = people[i:i + 3]
            tbl = self.doc.add_table(rows=1, cols=len(row))
            tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
            for cell, a in zip(tbl.rows[0].cells, row):
                cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
                self._run(cell.paragraphs[0], a["name"], size=11)
                for key, it in (("dept", True), ("org", True), ("city", False), ("email", False)):
                    q = cell.add_paragraph()
                    q.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    self._run(q, a[key], italic=it, size=10)
        self._p(after=6)

    def start_two_columns(self):
        sec = self.doc.add_section(WD_SECTION.CONTINUOUS)
        cols = sec._sectPr.xpath("./w:cols")
        el = cols[0] if cols else OxmlElement("w:cols")
        el.set(qn("w:num"), "2")
        el.set(qn("w:space"), str(int(4.22 / 25.4 * 1440)))
        if not cols:
            sec._sectPr.append(el)

    def abstract(self, text):
        p = self._p(size=9, after=6)
        self._run(p, "Abstract", bold=True, italic=True, size=9)
        self._run(p, "—" + text, bold=True, size=9)

    def keywords(self, words: list[str]):
        p = self._p(size=9, after=6)
        self._run(p, "Index Terms", bold=True, italic=True, size=9)
        self._run(p, "—" + ", ".join(words), bold=True, size=9)

    # ---------------------------------------------------------------- body
    def h1(self, text):
        self.sec_n += 1
        self.sub_n = 0
        p = self._p(WD_ALIGN_PARAGRAPH.CENTER, before=8, after=4)
        p.paragraph_format.keep_with_next = True
        self._run(p, f"{ROMAN[self.sec_n - 1]}. ", smallcaps=True)
        self._run(p, text, smallcaps=True)

    def h1_unnumbered(self, text):
        p = self._p(WD_ALIGN_PARAGRAPH.CENTER, before=8, after=4)
        p.paragraph_format.keep_with_next = True
        self._run(p, text, smallcaps=True)

    def h2(self, text):
        self.sub_n += 1
        p = self._p(WD_ALIGN_PARAGRAPH.LEFT, before=4, after=2)
        p.paragraph_format.keep_with_next = True
        self._run(p, f"{chr(64 + self.sub_n)}. {text}", italic=True)

    def para(self, text):
        p = self._p(indent=Mm(3.6))
        self.rich(p, text)
        return p

    def bullets(self, items: list[str]):
        for it in items:
            p = self._p(indent=Mm(-3.6))
            p.paragraph_format.left_indent = Mm(7)
            self._run(p, "•  ")
            self.rich(p, it)

    def numbered(self, items: list[str]):
        for i, it in enumerate(items, 1):
            p = self._p(indent=Mm(-4.5))
            p.paragraph_format.left_indent = Mm(7.5)
            self._run(p, f"{i})  ")
            self.rich(p, it)

    def equation(self, omml: str) -> int:
        """Centered native equation with right-aligned number. Returns the equation number."""
        self.eq_n += 1
        p = self._p(WD_ALIGN_PARAGRAPH.LEFT, before=3, after=3)
        ts = p.paragraph_format.tab_stops
        ts.add_tab_stop(int(self.col_width / 2), WD_TAB_ALIGNMENT.CENTER)
        ts.add_tab_stop(int(self.col_width), WD_TAB_ALIGNMENT.RIGHT)
        self._run(p, "\t")
        p._p.append(parse_xml(f'<m:oMath {M_NS} {nsdecls("w")}>{omml}</m:oMath>'))
        self._run(p, f"\t({self.eq_n})")
        return self.eq_n

    def figure(self, path: str | Path, caption: str, full_width=False) -> int:
        self.fig_n += 1
        p = self._p(WD_ALIGN_PARAGRAPH.CENTER, before=4)
        p.paragraph_format.keep_with_next = True
        width = self.col_width if not full_width else Mm(210 - 2 * 14.32)
        p.add_run().add_picture(str(path), width=width)
        c = self._p(WD_ALIGN_PARAGRAPH.JUSTIFY, 8, before=2, after=6)
        self._run(c, f"Fig. {self.fig_n}.  ", size=8)
        self.rich(c, caption, size=8)
        return self.fig_n

    def table(self, header: list[str], rows: list[list[str]], caption: str, widths_mm: list[float] | None = None,
              bold_rows: set[int] = frozenset()) -> int:
        self.tab_n += 1
        c = self._p(WD_ALIGN_PARAGRAPH.CENTER, 8, before=4)
        c.paragraph_format.keep_with_next = True
        self._run(c, f"TABLE {ROMAN[self.tab_n - 1]}", size=8)
        c2 = self._p(WD_ALIGN_PARAGRAPH.CENTER, 8, after=2)
        c2.paragraph_format.keep_with_next = True
        self._run(c2, caption, smallcaps=True, size=8)
        tbl = self.doc.add_table(rows=1 + len(rows), cols=len(header))
        tbl.style = "Table Grid"
        tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        for j, h in enumerate(header):
            cell = tbl.rows[0].cells[j]
            cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
            self._run(cell.paragraphs[0], h, bold=True, size=8)
        for i, row in enumerate(rows, 1):
            for j, v in enumerate(row):
                cell = tbl.rows[i].cells[j]
                cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER if j else WD_ALIGN_PARAGRAPH.LEFT
                self._run(cell.paragraphs[0], str(v), size=8, bold=(i - 1) in bold_rows)
        total = self.col_width / 1e0
        widths = [Mm(w) for w in widths_mm] if widths_mm else [int(total / len(header))] * len(header)
        tbl.autofit = False
        tblPr = tbl._tbl.tblPr
        tw = OxmlElement("w:tblW"); tw.set(qn("w:w"), str(int(sum(widths) / 635))); tw.set(qn("w:type"), "dxa")
        for old in tblPr.findall(qn("w:tblW")):
            tblPr.remove(old)
        tblPr.append(tw)
        layout = OxmlElement("w:tblLayout"); layout.set(qn("w:type"), "fixed"); tblPr.append(layout)
        for j, gc in enumerate(tbl._tbl.tblGrid.findall(qn("w:gridCol"))):
            gc.set(qn("w:w"), str(int(widths[j] / 635)))
        for row in tbl.rows:
            for j, w in enumerate(widths):
                row.cells[j].width = w
        self._p(after=4)
        return self.tab_n

    def references(self, refs: list[str]):
        self.h1_unnumbered("References")
        for i, ref in enumerate(refs, 1):
            p = self._p(WD_ALIGN_PARAGRAPH.JUSTIFY, 8, indent=Mm(-6))
            p.paragraph_format.left_indent = Mm(6)
            self._run(p, f"[{i}]\t", size=8)
            p.paragraph_format.tab_stops.add_tab_stop(Mm(6))
            self.rich(p, ref, size=8)

    def save(self, path):
        self.doc.save(str(path))
