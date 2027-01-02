"""Builds the survey workbooks from the two templates in the project folder.

- Hourly Data: one workbook, one sheet per hour. Each sheet holds the form twice: forward, and reverse below it.
- Daily Data:  one workbook, one sheet per day ("Day 1", "Day 2" ...), filled from the same hours.

The sheets are copied inside the .xlsx file itself, so pictures, borders and print settings stay exactly as in
the template and every picture is stored once. The templates are only read, never changed.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import date, datetime, timedelta
import io
from pathlib import Path
import posixpath
import re
from typing import Any, Dict, List, Optional, Tuple
from xml.sax.saxutils import escape, quoteattr
import zipfile

from openpyxl import load_workbook
from openpyxl.utils import get_column_letter
from openpyxl.utils.cell import coordinate_from_string, column_index_from_string, range_boundaries

from backend.exporter import SURVEY_COL_ORDER, TOLL_EXEMPT_COLS

ROW = re.compile(r"<row\b([^>]*?)(?:/>|>(.*?)</row>)", re.S)
CELL = re.compile(r"<c\b([^>]*?)(?:/>|>(.*?)</c>)", re.S)
REL = re.compile(r"<Relationship\b[^>]*?/>")
NS_R = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
NS_P = "http://schemas.openxmlformats.org/package/2006/relationships"
NS_S = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
HEAD = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
OTHERS = "Others (Pl. Specify)"


class TemplateError(ValueError):
    """The template does not look as expected. The message is shown to the user."""


@dataclass
class Slot:
    """Counts of one 15-minute part. covered=False: no footage, so the cells stay empty instead of 0."""
    covered: bool = False
    forward: Dict[str, int] = field(default_factory=dict)
    reverse: Dict[str, int] = field(default_factory=dict)


@dataclass
class HourSheet:
    start: datetime
    slots: List[Slot]
    title: str = ""
    note: str = ""
    weather: str = ""
    watched: float = 0.0  # seconds of video in this hour


@dataclass
class DaySheet:
    day_no: int
    hours: List[HourSheet]
    note: str = ""
    date: Optional[date] = None


@dataclass
class Header:
    project: str = ""
    location: str = ""
    chainage: str = ""
    forward: str = ""
    reverse: str = ""
    weather: str = ""


def _attr(tag: str, name: str) -> Optional[str]:
    m = re.search(rf'(?<![\w:]){re.escape(name)}="([^"]*)"', tag)
    return m[1] if m else None


class _Cells:
    """The rows and cells of one sheet, editable."""

    def __init__(self, xml: str, last_col: int = 60) -> None:
        """Cells right of `last_col` are left out: the hourly template has thousands of empty ones there."""
        self.rows: Dict[int, Tuple[str, Dict[int, Tuple[str, str]]]] = {}
        for attrs, inner in ROW.findall(xml):
            r, cells = int(_attr(attrs, "r")), {}
            for c_attrs, c_inner in CELL.findall(inner or ""):
                col = column_index_from_string(coordinate_from_string(_attr(c_attrs, "r"))[0])
                if col > last_col:
                    continue
                cells[col] = (re.sub(r'\s*(?<![\w:])r="[^"]*"', "", c_attrs).strip(), c_inner)
            attrs = re.sub(r'\s*(?<![\w:])(?:r|spans)="[^"]*"', "", attrs).strip()
            self.rows[r] = (attrs, cells)

    def put(self, r: int, c: int, value: Any, cached: Any = None) -> None:
        """None empties the cell, "=..." is a formula (`cached` = its result). The cell style stays."""
        attrs, cells = self.rows.setdefault(r, ("", {}))
        style = _attr(cells[c][0], "s") if c in cells else None
        a = f's="{style}"' if style else ""
        if value is None or value == "":
            cells[c] = (a, "")
        elif isinstance(value, str) and value.startswith("="):
            cells[c] = (a, f"<f>{escape(value[1:])}</f>" + (f"<v>{cached}</v>" if cached is not None else ""))
        elif isinstance(value, str):
            clean = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", value)
            cells[c] = (f'{a} t="inlineStr"'.strip(), f'<is><t xml:space="preserve">{escape(clean)}</t></is>')
        else:
            cells[c] = (a, f"<v>{value}</v>")

    def copy_rows(self, first: int, last: int, offset: int) -> None:
        for r in range(first, last + 1):
            if r in self.rows:
                attrs, cells = self.rows[r]
                self.rows[r + offset] = (attrs, dict(cells))

    def drop_after(self, last: int) -> None:
        self.rows = {r: v for r, v in self.rows.items() if r <= last}

    def xml(self) -> str:
        out = []
        for r in sorted(self.rows):
            attrs, cells = self.rows[r]
            body = "".join(
                f'<c r="{get_column_letter(c)}{r}"{" " + a if a else ""}' + (f">{inner}</c>" if inner else "/>")
                for c, (a, inner) in sorted(cells.items()))
            out.append(f'<row r="{r}"{" " + attrs if attrs else ""}>{body}</row>')
        return "<sheetData>" + "".join(out) + "</sheetData>"


class _Template:
    """First sheet of a template workbook: where its fields are, and its raw parts for copying."""

    def __init__(self, path: Path) -> None:
        if not path.exists():
            raise TemplateError(f"The template '{path.name}' is missing from the project folder.")
        self.name = path.name
        try:
            with zipfile.ZipFile(path) as z:
                self.parts = {n: z.read(n) for n in z.namelist() if not n.endswith("/")}
            wb = load_workbook(path)
        except (OSError, zipfile.BadZipFile, KeyError, ValueError) as exc:
            raise TemplateError(f"The template '{path.name}' could not be opened. Close it in Excel and try again. ({exc})") from exc
        ws = wb.worksheets[0]
        wb_rels = self._rels("xl/workbook.xml")
        rid = _attr(re.search(r"<sheet\b[^>]*>", self.text("xl/workbook.xml"))[0], "r:id")
        self.sheet_path = wb_rels[rid]
        self.xml = self.text(self.sheet_path)
        self.values = {(c.row, c.column): c.value for row in ws.iter_rows(max_row=200, max_col=60) for c in row if c.value is not None}
        self.merged = [m.bounds for m in ws.merged_cells.ranges if m.min_col <= 60]
        # The rows numbered 1..21 show where the vehicle columns are
        self.number_rows = [(r, c) for (r, c), v in sorted(self.values.items())
                            if str(v).strip() == "1" and all(str(self.values.get((r, c + i), "")).strip() == str(i + 1) for i in range(21))]
        if not self.number_rows:
            raise TemplateError(f"'{path.name}' has no row with the column numbers 1 to 21, so the vehicle columns cannot be found.")
        self.c0 = self.number_rows[0][1]

    def text(self, part: str) -> str:
        return self.parts[part].decode("utf-8")

    def _rels(self, part: str) -> Dict[str, str]:
        folder, base = posixpath.split(part)
        rel = f"{folder}/_rels/{base}.rels"
        if rel not in self.parts:
            return {}
        out = {}
        for tag in REL.findall(self.text(rel)):
            if _attr(tag, "TargetMode") != "External":
                out[_attr(tag, "Id")] = posixpath.normpath(posixpath.join("/" + folder, _attr(tag, "Target"))).lstrip("/")
        return out

    def value_cell(self, label: str, first: int, last: int) -> Optional[Tuple[int, int]]:
        """Where to write the value that belongs to a label such as "Location:" in these rows."""
        for (r, c), v in sorted(self.values.items()):
            if first <= r <= last and str(v).strip().lower().startswith(label.lower()):
                end = next((m[2] for m in self.merged if m[0] == c and m[1] == r), c)
                if end >= self.c0 + 20:
                    return None  # the label fills the whole row
                near = [m[0] for m in self.merged if m[1] == r and end < m[0] <= end + 2]
                return r, (min(near) if near else end + 1)
        return None

    def label_cell(self, label: str, first: int, last: int) -> Optional[Tuple[int, int]]:
        return next(((r, c) for (r, c), v in sorted(self.values.items())
                     if first <= r <= last and str(v).strip().lower().startswith(label.lower())), None)

    def drawing(self) -> Optional[str]:
        m = re.search(r"<drawing\b[^>]*>", self.xml)
        return self._rels(self.sheet_path).get(_attr(m[0], "r:id")) if m else None


def _count(counts: Dict[str, int]) -> List[Optional[int]]:
    """The 21 columns. A type without a column goes to Others, so no counted vehicle can get lost."""
    row: List[Optional[int]] = [int(counts.get(c, 0)) for c in SURVEY_COL_ORDER]
    lost = sum(n for c, n in counts.items() if c not in SURVEY_COL_ORDER)
    row[SURVEY_COL_ORDER.index(OTHERS)] += lost
    return [None if not n and c in TOLL_EXEMPT_COLS else n for c, n in zip(SURVEY_COL_ORDER, row)]


def _fill_head(t: _Template, cells: _Cells, h: Header, direction: str, day: str, rows: Tuple[int, int], offset: int = 0) -> None:
    first, last = rows
    for label, value in (("Location", h.location), ("Chainage", h.chainage), ("Direction", direction), ("Date", day), ("Weather", h.weather)):
        at = t.value_cell(label, first, last)
        if at and (value or label != "Weather"):
            cells.put(at[0] + offset, at[1], value or None)
    at = t.label_cell("Project Name", first, last)
    if at and h.project:
        inside = t.value_cell("Project Name", first, last)
        if inside:
            cells.put(inside[0] + offset, inside[1], h.project)
        else:
            cells.put(at[0] + offset, at[1], f"Project Name: {h.project}")


def _shift_drawing(xml: str, offset: int) -> str:
    """The same pictures again, `offset` rows lower."""
    i, j = xml.index(">", re.search(r"<(?:\w+:)?wsDr\b", xml).start()) + 1, xml.rindex("</")
    body = xml[i:j]
    low = re.sub(r"(<(?:\w+:)?row>)(\d+)(</(?:\w+:)?row>)", lambda m: f"{m[1]}{int(m[2]) + offset}{m[3]}", body)
    low = re.sub(r'(<(?:\w+:)?cNvPr\b[^>]*?\bid=")(\d+)"', lambda m: f'{m[1]}{int(m[2]) + 5000}"', low)
    low = re.sub(r"<(\w+:)?creationId\b[^>]*/>", "", low)
    low = re.sub(r'<a:ext uri="\{FF2B5EF4-FFF2-40B4-BE49-F238E27FC236\}">\s*</a:ext>', "", low)
    low = re.sub(r"<a:extLst>\s*</a:extLst>", "", low)
    return xml[:j] + low + xml[j:]


@dataclass
class _Out:
    title: str
    xml: str
    drawing: Optional[str] = None
    print_area: str = ""


def _sheet_xml(t: _Template, cells: _Cells, merges: List[str], first: bool, breaks: List[int], has_drawing: bool) -> str:
    """Put changed rows and merged cells back between the template's own sheet settings."""
    xml = re.sub(r'\sxr:uid="[^"]*"', "", t.xml, count=1)
    i, j = xml.index("<sheetData"), xml.index("</sheetData>") + len("</sheetData>")
    head, tail = xml[:i], xml[j:]
    head = re.sub(r'<dimension\b[^>]*/>', "", head)
    if not first:
        head = head.replace(' tabSelected="1"', "")
    tail = re.sub(r"<mergeCells\b.*?</mergeCells>", "", tail, flags=re.S)
    tail = re.sub(r"<rowBreaks\b.*?</rowBreaks>", "", tail, flags=re.S)
    tail = re.sub(r"<(drawing|legacyDrawing)\b[^>]*/>", "", tail)
    tail = re.sub(r'(<pageSetup\b[^>]*?)\s+r:id="[^"]*"', r"\1", tail)
    extra = ""
    if breaks:
        extra += f'<rowBreaks count="{len(breaks)}" manualBreakCount="{len(breaks)}">' + "".join(
            f'<brk id="{b}" max="16383" man="1"/>' for b in breaks) + "</rowBreaks>"
    if has_drawing:
        extra += f'<drawing xmlns:r="{NS_R}" r:id="rId1"/>'
    merged = f'<mergeCells count="{len(merges)}">' + "".join(f'<mergeCell ref="{m}"/>' for m in merges) + "</mergeCells>" if merges else ""
    return head + cells.xml() + merged + tail.replace("</worksheet>", extra + "</worksheet>")


def _merge_refs(t: _Template, last_row: int, offsets: Tuple[int, ...] = (0,)) -> List[str]:
    """Merged cells of the form. The template also has hundreds far outside it, which are left out."""
    out = []
    for c1, r1, c2, r2 in t.merged:
        if r2 <= last_row and c2 <= t.c0 + 25:
            out += [f"{get_column_letter(c1)}{r1 + o}:{get_column_letter(c2)}{r2 + o}" for o in offsets]
    return sorted(out)


def _pack(t: _Template, sheets: List[_Out]) -> bytes:
    """Write a workbook with these sheets. Styles, texts and pictures are shared by all of them."""
    keep = {n: b for n, b in t.parts.items() if n in ("xl/styles.xml", "xl/sharedStrings.xml", "_rels/.rels", "docProps/core.xml")
            or n.startswith("xl/theme/")}
    types, media = {}, set()
    drw = t.drawing()
    drw_rels = t._rels(drw) if drw else {}
    rel_xml = lambda rows: HEAD + f'<Relationships xmlns="{NS_P}">' + "".join(  # noqa: E731
        f'<Relationship Id="{i}" Type="{NS_R}/{k}" Target="{g}"/>' for i, k, g in rows) + "</Relationships>"
    wb_rels = [("rIdStyles", "styles", "styles.xml")]
    if "xl/sharedStrings.xml" in keep:
        wb_rels.append(("rIdText", "sharedStrings", "sharedStrings.xml"))
        types["/xl/sharedStrings.xml"] = "application/vnd.openxmlformats-officedocument.spreadsheetml.sharedStrings+xml"
    types["/xl/styles.xml"] = "application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"
    types["/docProps/core.xml"] = "application/vnd.openxmlformats-package.core-properties+xml"
    for n in [n for n in keep if n.startswith("xl/theme/")]:
        if n.endswith(".xml"):
            wb_rels.append(("rIdTheme", "theme", n[3:]))
            types["/" + n] = "application/vnd.openxmlformats-officedocument.theme+xml"
    tags, names = [], []
    for k, s in enumerate(sheets, start=1):
        keep[f"xl/worksheets/sheet{k}.xml"] = s.xml.encode("utf-8")
        types[f"/xl/worksheets/sheet{k}.xml"] = "application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"
        wb_rels.append((f"rId{k}", "worksheet", f"worksheets/sheet{k}.xml"))
        tags.append(f'<sheet name={quoteattr(s.title)} sheetId="{k}" r:id="rId{k}"/>')
        if s.print_area:
            quoted = s.title.replace("'", "''")
            names.append(f'<definedName name="_xlnm.Print_Area" localSheetId="{k - 1}">{escape(chr(39) + quoted + chr(39) + "!" + s.print_area)}</definedName>')
        if s.drawing:
            keep[f"xl/drawings/drawing{k}.xml"] = s.drawing.encode("utf-8")
            types[f"/xl/drawings/drawing{k}.xml"] = "application/vnd.openxmlformats-officedocument.drawing+xml"
            keep[f"xl/worksheets/_rels/sheet{k}.xml.rels"] = rel_xml([("rId1", "drawing", f"../drawings/drawing{k}.xml")]).encode()
            used = {i: p for i, p in drw_rels.items() if f'"{i}"' in s.drawing}
            media |= set(used.values())
            keep[f"xl/drawings/_rels/drawing{k}.xml.rels"] = rel_xml([(i, "image", "../" + p[3:]) for i, p in sorted(used.items())]).encode()
    keep.update({p: t.parts[p] for p in media})
    keep["xl/workbook.xml"] = (HEAD + f'<workbook xmlns="{NS_S}" xmlns:r="{NS_R}"><workbookPr/><bookViews><workbookView tabRatio="850"/></bookViews>'
                               f'<sheets>{"".join(tags)}</sheets>' + (f'<definedNames>{"".join(names)}</definedNames>' if names else "")
                               + '<calcPr calcId="191029" fullCalcOnLoad="1"/></workbook>').encode("utf-8")
    types["/xl/workbook.xml"] = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"
    keep["xl/_rels/workbook.xml.rels"] = rel_xml(wb_rels).encode()
    keep["_rels/.rels"] = (HEAD + f'<Relationships xmlns="{NS_P}"><Relationship Id="rId1" Type="{NS_R}/officeDocument" Target="xl/workbook.xml"/>'
                           '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties" Target="docProps/core.xml"/>'
                           "</Relationships>").encode()
    if "docProps/core.xml" not in keep:
        keep["docProps/core.xml"] = (HEAD + '<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties"/>').encode()
    exts = {"rels": "application/vnd.openxmlformats-package.relationships+xml", "xml": "application/xml"}
    kinds = {"jpg": "image/jpeg", "jpeg": "image/jpeg", "png": "image/png", "gif": "image/gif", "emf": "image/x-emf", "wmf": "image/x-wmf", "bmp": "image/bmp"}
    for p in media:
        e = p.rsplit(".", 1)[-1]
        exts[e] = kinds.get(e.lower(), "application/octet-stream")
    keep["[Content_Types].xml"] = (HEAD + '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
                                   + "".join(f'<Default Extension="{e}" ContentType="{c}"/>' for e, c in sorted(exts.items()))
                                   + "".join(f'<Override PartName="{p}" ContentType="{c}"/>' for p, c in sorted(types.items())) + "</Types>").encode()
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for n in ["[Content_Types].xml", *sorted(k for k in keep if k != "[Content_Types].xml")]:
            z.writestr(n, keep[n])
    return buf.getvalue()


def build_hourly(template: Path, hours: List[HourSheet], head: Header) -> bytes:
    """One sheet per hour. Forward form on top, reverse form below (each prints on its own page)."""
    t = _Template(Path(template))
    num_row, c0 = t.number_rows[0]
    tcol = c0 - 1
    below = sorted((r, str(v).strip()) for (r, c), v in t.values.items() if c == tcol and r > num_row)
    total = next((r for r, v in below if v.lower().startswith("total")), None)
    first = next((r for r, v in below if re.match(r"^\d{0,2}:\d\d$", v)), None)
    if not total or not first or (total - first) % 4:
        raise TemplateError(f"'{t.name}' should have four 15-minute parts and then a Total row in its first column.")
    step = (total - first) // 4
    last = max(r for (r, _c) in t.values)
    used: Dict[str, int] = {}
    drw = t.drawing()
    drawing = _shift_drawing(t.text(drw), last) if drw else None
    out = []
    for k, h in enumerate(hours):
        cells = _Cells(t.xml, t.c0 + 25)
        cells.drop_after(last)
        cells.copy_rows(1, last, last)
        for key, direction, off in (("forward", head.forward, 0), ("reverse", head.reverse, last)):
            _fill_head(t, cells, replace(head, weather=h.weather or head.weather), direction, h.start.strftime("%d-%m-%Y"), (1, num_row), off)
            sums = [0] * 21
            for q in range(4):
                r, a = first + q * step + off, h.start + timedelta(minutes=15 * q)
                for i, text in zip(range(step), (a.strftime("%H:%M"), "to", (a + timedelta(minutes=15)).strftime("%H:%M"))):
                    cells.put(r + i, tcol, text)
                slot = h.slots[q]
                row = _count(getattr(slot, key)) if slot.covered else [None] * 21
                for i, n in enumerate(row):
                    cells.put(r, c0 + i, n)
                    sums[i] += n or 0
            for i in range(21):
                let = get_column_letter(c0 + i)
                cells.put(total + off, c0 + i, f"=SUM({let}{first + off}:{let}{total - 1 + off})", sums[i])
        if h.note:  # under the forms, outside the printed page
            cells.put(2 * last + 2, tcol, h.note)
        title = h.title or f"{h.start:%H}-{h.start + timedelta(hours=1):%H}"
        used[title] = used.get(title, 0) + 1
        title = title if used[title] == 1 else f"{title} ({used[title]})"
        xml = _sheet_xml(t, cells, _merge_refs(t, last, (0, last)), k == 0, [last], bool(drawing))
        area = f"${get_column_letter(tcol)}$2:${get_column_letter(c0 + 20)}${2 * last}"
        out.append(_Out(title[:31], xml, drawing, area))
    return _pack(t, out)


def build_daily(template: Path, days: List[DaySheet], head: Header) -> bytes:
    """One sheet per day: 24 hour rows forward, 24 hour rows reverse."""
    t = _Template(Path(template))
    if len(t.number_rows) < 2:
        raise TemplateError(f"'{t.name}' should have two tables on its sheet: one for each direction.")
    tcol = t.c0 - 1
    (n1, _), (n2, _) = t.number_rows[:2]
    gap = n2 - n1
    labels = {}
    for r in range(n1 + 1, n2):
        m = re.match(r"^(\d\d):\d\d\s*-\s*\d\d:\d\d$", str(t.values.get((r, tcol), "")).strip())
        if m:
            labels[int(m[1])] = r
    total = next((r for r in range(n1 + 1, n2) if str(t.values.get((r, tcol), "")).strip().lower().startswith("total")), None)
    if sorted(labels) != list(range(24)) or not total:
        raise TemplateError(f"'{t.name}' should have 24 hour rows such as 08:00-09:00 and then a Total row.")
    first, last = min(labels.values()), max(labels.values())
    head_rows = (1, n1)
    serial = lambda d: (d - date(1899, 12, 30)).days  # noqa: E731
    at_day = t.value_cell("Day", 1, n1)
    at_date = t.value_cell("Date", 1, n1)
    # The head of the lower table, relative to the upper one ("Location:" stands in both)
    low = t.label_cell("Location", n1 + 1, n2)
    up = t.label_cell("Location", 1, n1)
    shift = low[0] - up[0] if low and up else gap
    date2 = None
    if at_date:  # right of the date stands the same date again, shown as the weekday
        end = next((m[2] for m in t.merged if m[0] == at_date[1] and m[1] == at_date[0]), at_date[1])
        if str(t.values.get((at_date[0], end + 1), "")).upper().startswith("=DATE"):
            date2 = (at_date[0], end + 1)
    out = []
    for k, day in enumerate(sorted(days, key=lambda d: d.day_no)):
        cells = _Cells(t.xml, t.c0 + 25)
        dates = [day.date] if day.date else sorted({h.start.date() for h in day.hours})
        for off, direction in ((0, head.forward), (shift, head.reverse)):
            _fill_head(t, cells, head, direction, "", head_rows, off)
            if at_date:
                cells.put(at_date[0] + off, at_date[1], serial(dates[0]) if dates else None)
            if date2:
                cells.put(date2[0] + off, date2[1], serial(dates[0]) if dates else None)
            if at_day:
                cells.put(at_day[0] + off, at_day[1], day.day_no)
        by_hour: Dict[int, List[HourSheet]] = {}
        for h in day.hours:
            by_hour.setdefault(h.start.hour, []).append(h)
        for key, off in (("forward", 0), ("reverse", gap)):
            sums = [0] * 21
            for hr, r in labels.items():
                slots = [s for h in by_hour.get(hr, []) for s in h.slots if s.covered]
                counts: Dict[str, int] = {}
                for s in slots:
                    for c, n in getattr(s, key).items():
                        counts[c] = counts.get(c, 0) + n
                row = _count(counts) if slots else [None] * 21
                for i, n in enumerate(row):
                    cells.put(r + off, t.c0 + i, n)
                    sums[i] += n or 0
                a, b = get_column_letter(t.c0), get_column_letter(t.c0 + 20)
                cells.put(r + off, t.c0 + 21, f"=SUM({a}{r + off}:{b}{r + off})" if slots else None, sum(n or 0 for n in row))
                cells.put(r + off, tcol, f"{hr:02d}:00-{(hr + 1) % 24:02d}:00")
            for i, n in enumerate([*sums, sum(sums)]):
                let = get_column_letter(t.c0 + i)
                cells.put(total + off, t.c0 + i, f"=SUM({let}{first + off}:{let}{last + off})", n)
        end_row = total + gap
        if day.note:
            cells.put(end_row + 2, tcol, day.note)
        cells.drop_after(end_row + 2)
        xml = _sheet_xml(t, cells, _merge_refs(t, end_row), k == 0, [total], False)
        xml = re.sub(r'(<pageSetup\b[^>]*\bscale=")(\d+)"', lambda m: f'{m[1]}{min(int(m[2]), 49)}"', xml)  # one table per page
        out.append(_Out(f"Day {day.day_no}", xml, None, f"${get_column_letter(tcol)}$1:${get_column_letter(t.c0 + 21)}${end_row}"))
    return _pack(t, out)
