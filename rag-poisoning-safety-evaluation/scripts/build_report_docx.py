"""把 report.md 转换为最终 docx：宋体、正文小四、目录、图表内嵌。

依赖：pandoc（PATH 中可用）、python-docx。
用法：python scripts/build_report_docx.py
输出：report.docx
"""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt

BASE = Path(__file__).resolve().parents[1]
REPORT_MD = BASE / "report.md"
OUT_DOCX = BASE / "report.docx"


def set_east_asia(style_or_run, font: str = "宋体", ascii_font: str = "SimSun") -> None:
    font_obj = style_or_run.font
    font_obj.name = ascii_font
    rpr = style_or_run.element.get_or_add_rPr()
    rfonts = rpr.rFonts
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    rfonts.set(qn("w:eastAsia"), font)


def tune_reference(path: Path) -> None:
    doc = Document(path)
    body_styles = [
        "Normal", "Body Text", "First Paragraph", "Compact", "Block Text",
        "Abstract", "Caption", "Table Caption", "Image Caption",
        "TOC 1", "TOC 2", "TOC 3",
    ]
    heading_sizes = {"Heading 1": 16, "Heading 2": 14, "Heading 3": 12,
                     "Heading 4": 12, "Heading 5": 12, "Heading 6": 12}
    for name in body_styles:
        if name in doc.styles:
            st = doc.styles[name]
            set_east_asia(st)
            st.font.size = Pt(10.5 if name in ("Caption", "Table Caption", "Image Caption") else 12)
            if name in ("Normal", "Body Text", "First Paragraph", "Compact", "Block Text", "Abstract"):
                st.paragraph_format.line_spacing = 1.5
                st.paragraph_format.space_after = Pt(4)
    for name, size in heading_sizes.items():
        if name in doc.styles:
            st = doc.styles[name]
            set_east_asia(st)
            st.font.size = Pt(size)
            st.font.bold = True
            st.paragraph_format.keep_with_next = True
            st.paragraph_format.space_before = Pt(10)
            st.paragraph_format.space_after = Pt(4)
    if "Title" in doc.styles:
        st = doc.styles["Title"]
        set_east_asia(st); st.font.size = Pt(22); st.font.bold = True
    if "Subtitle" in doc.styles:
        st = doc.styles["Subtitle"]
        set_east_asia(st); st.font.size = Pt(16)
    if "TOC Heading" in doc.styles:
        st = doc.styles["TOC Heading"]
        set_east_asia(st); st.font.size = Pt(16); st.font.bold = True
    doc.save(path)


def make_body_markdown(path: Path) -> None:
    lines = REPORT_MD.read_text(encoding="utf-8").splitlines()
    if lines and lines[0].startswith("# "):
        lines = lines[1:]
    lines = [ln for ln in lines if not ln.startswith("> 最终结果基于")]
    path.write_text("\n".join(lines).lstrip() + "\n", encoding="utf-8")


def add_cover(doc: Document) -> None:
    # Pandoc 把目录放在 body 首个 sdt 中；封面必须插在 sdt 之前。
    first = doc.element.body[0]

    def para(text: str, size: int, bold: bool = False, before: int = 0, after: int = 0) -> None:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(before)
        p.paragraph_format.space_after = Pt(after)
        r = p.add_run(text)
        set_east_asia(r)
        r.font.size = Pt(size)
        r.bold = bold
        first.addprevious(p._p)

    para("本科课程实验报告", 16, True, 40, 30)
    para("面向公共议题的 RAG 知识库投毒与群体决策安全评估", 22, True, 40, 60)
    para("课程名称：社会计算", 14, False, 30, 14)
    para("姓名：", 14, False, 0, 14)
    para("学号：", 14, False, 0, 14)
    para("2026 年 12 月", 14, False, 60, 0)

    br = doc.add_paragraph()
    br.add_run().add_break(WD_BREAK.PAGE)
    first.addprevious(br._p)


def find_toc_paragraph(doc: Document):
    for p in doc.paragraphs:
        for instr in p._p.xpath(".//w:instrText"):
            if "TOC" in (instr.text or ""):
                return p
    return None


def tune_document(doc: Document) -> None:
    for section in doc.sections:
        section.page_width = Cm(21.0)
        section.page_height = Cm(29.7)
        section.top_margin = Cm(2.54)
        section.bottom_margin = Cm(2.54)
        section.left_margin = Cm(2.54)
        section.right_margin = Cm(2.54)

    # 目录标题
    for p in doc.paragraphs:
        if p.text.strip() in ("Table of Contents", "Contents"):
            p.text = "目录"
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            if "TOC Heading" in doc.styles:
                p.style = doc.styles["TOC Heading"]
            break

    toc_block = None
    for sdt in doc.element.body.iter(qn("w:sdt")):
        if any("TOC" in (ins.text or "") for ins in sdt.iter(qn("w:instrText"))):
            toc_block = sdt
            break
    if toc_block is not None:
        br = doc.add_paragraph()
        br.add_run().add_break(WD_BREAK.PAGE)
        toc_block.addnext(br._p)
    else:
        toc_p = find_toc_paragraph(doc)
        if toc_p is not None:
            br = doc.add_paragraph()
            br.add_run().add_break(WD_BREAK.PAGE)
            toc_p._p.addnext(br._p)

    # 正文/标题/目录字体
    heading_sizes = {"Heading 1": 16, "Heading 2": 14, "Heading 3": 12, "Heading 4": 12,
                     "Heading 5": 12, "Heading 6": 12}
    for p in doc.paragraphs:
        sname = p.style.name if p.style is not None else ""
        if sname == "TOC Heading":
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            for r in p.runs:
                set_east_asia(r); r.font.size = Pt(16); r.bold = True
            continue
        if sname.startswith("TOC"):
            for r in p.runs:
                set_east_asia(r); r.font.size = Pt(12)
            continue
        if sname in heading_sizes:
            for r in p.runs:
                set_east_asia(r); r.font.size = Pt(heading_sizes[sname]); r.bold = True
            continue
        if sname in ("Title", "Subtitle"):
            continue
        if sname in ("Source Code", "Verbatim Char"):
            for r in p.runs:
                r.font.name = "Consolas"; r.font.size = Pt(9)
            continue
        for r in p.runs:
            set_east_asia(r); r.font.size = Pt(12)

    # 表格：宋体 10.5，首行加粗并重复表头
    for table in doc.tables:
        try:
            table.style = doc.styles["Table Grid"]
        except Exception:
            pass
        table.autofit = True
        for ri, row in enumerate(table.rows):
            for cell in row.cells:
                for p in cell.paragraphs:
                    for r in p.runs:
                        set_east_asia(r); r.font.size = Pt(10.5)
                        if ri == 0:
                            r.bold = True
            if ri == 0:
                trPr = row._tr.get_or_add_trPr()
                tblHeader = OxmlElement("w:tblHeader")
                tblHeader.set(qn("w:val"), "true")
                trPr.append(tblHeader)

    # 图片：限制宽度、居中
    for shape in doc.inline_shapes:
        try:
            old_w, old_h = shape.width, shape.height
            shape.width = Inches(6.0)
            shape.height = int(old_h * (Inches(6.0) / old_w))
        except Exception:
            pass
    for p in doc.paragraphs:
        if p._p.xpath(".//w:drawing"):
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER

    # 页脚页码
    for section in doc.sections:
        footer = section.footer
        fp = footer.paragraphs[0] if footer.paragraphs else footer.add_paragraph()
        fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        for r in list(fp.runs):
            r._r.getparent().remove(r._r)
        run = fp.add_run()
        fld_begin = OxmlElement("w:fldChar"); fld_begin.set(qn("w:fldCharType"), "begin")
        instr = OxmlElement("w:instrText"); instr.set(qn("xml:space"), "preserve"); instr.text = " PAGE "
        fld_end = OxmlElement("w:fldChar"); fld_end.set(qn("w:fldCharType"), "end")
        run._r.append(fld_begin); run._r.append(instr); run._r.append(fld_end)
        set_east_asia(run); run.font.size = Pt(9)

    # 打开时更新目录域
    settings = doc.settings.element
    update = OxmlElement("w:updateFields")
    update.set(qn("w:val"), "true")
    settings.append(update)

    doc.core_properties.title = "面向公共议题的 RAG 知识库投毒与群体决策安全评估"
    doc.core_properties.subject = "社会计算课程实验报告"
    doc.core_properties.author = ""
    doc.core_properties.last_modified_by = ""


def main() -> None:
    if not REPORT_MD.exists():
        raise SystemExit("report.md not found")
    with tempfile.TemporaryDirectory() as tmp:
        tmpdir = Path(tmp)
        ref = tmpdir / "reference.docx"
        body_md = tmpdir / "report_body.md"
        body_docx = tmpdir / "report_body.docx"

        with ref.open("wb") as f:
            subprocess.run(
                ["pandoc", "--print-default-data-file", "reference.docx"],
                stdout=f, check=True,
            )
        tune_reference(ref)
        make_body_markdown(body_md)
        subprocess.run(
            [
                "pandoc", str(body_md), "-o", str(body_docx),
                "--reference-doc", str(ref),
                "--toc", "--toc-depth=3",
                "--shift-heading-level-by=-1",
                "--metadata", "toc-title=目录",
                "--resource-path", str(BASE),
            ],
            check=True,
            cwd=str(BASE),
        )
        doc = Document(body_docx)
        tune_document(doc)
        add_cover(doc)
        doc.save(OUT_DOCX)
    print(f"wrote {OUT_DOCX}")


if __name__ == "__main__":
    main()
