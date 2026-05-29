import os
import re

import fitz  # PyMuPDF — prose text + TOC/section mapping
import pdfplumber  # table extraction (recovers row/column structure)
from langchain_core.documents import Document
from langsmith import traceable

from utils.logger import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Chrome / portal-nav detection
# These PDFs are HTML-to-PDF exports from a web portal, so every page carries
# browser chrome (URL, timestamp, login state, nav menu) that must be stripped
# from prose before embedding.
# ---------------------------------------------------------------------------
_CHROME_MARKERS = (
    "policy-details.php",
    "Page ",
    "Logged in as",
    "Logout",
    "Change Password",
    "Welcome",
    "http://",
    "https://",
)
_TIMESTAMP_RE = re.compile(r"^\d{1,2}/\d{1,2}/\d{2,4},?\s+\d+:\d+\s*[AP]M\s*$")
_BULLET_NAV_RE = re.compile(r"^[•·▪▸►]\s*\S")  # e.g. "• Policy", "• Annexure"

# Inline datetime pattern — catches chrome cells like "30/04/26, 1:55 A" that
# leak into pdfplumber-extracted tables (the prose path uses _TIMESTAMP_RE
# anchored to the full line, but table cells need a substring match).
_DATETIME_INLINE_RE = re.compile(
    r"\d{1,2}/\d{1,2}/\d{2,4}\s*,?\s*\d{1,2}:\d{2}",
)


def _is_chrome_line(line: str) -> bool:
    s = line.strip()
    if not s:
        return False
    if any(m in s for m in _CHROME_MARKERS):
        return True
    if _TIMESTAMP_RE.match(s):
        return True
    if _BULLET_NAV_RE.match(s):
        return True
    return False


def _clean_prose(text: str) -> str:
    """Remove browser/portal chrome lines from HTML-to-PDF prose text."""
    lines = [ln for ln in text.splitlines() if not _is_chrome_line(ln)]
    return "\n".join(lines).strip()


# ---------------------------------------------------------------------------
# Table extraction (pdfplumber)
# ---------------------------------------------------------------------------

def _clean_cell(value: str | None) -> str:
    if not value:
        return ""
    return " ".join(value.split())


def _looks_like_chrome(cells: list[str]) -> bool:
    """A row is chrome if any marker appears in its cells, or if any cell
    contains an inline timestamp (catches the "elcome" / "30/04/26, 1:55 A"
    rows that pdfplumber sometimes lifts out of the page header into a table).
    """
    joined = " ".join(cells)
    joined_lower = joined.lower()
    if any(m.lower() in joined_lower for m in _CHROME_MARKERS):
        return True
    if _DATETIME_INLINE_RE.search(joined):
        return True
    return False


def _clean_table_rows(rows: list[list[str | None]]) -> list[list[str]] | None:
    """Normalize a raw pdfplumber table into a clean rectangular row list.

    Drops empty rows and chrome rows. Pads short rows to the table's width.
    Returns None for tables that are too sparse to be meaningful (< 2 rows
    or < 2 non-empty columns), so the loader can skip them entirely.
    """
    cleaned: list[list[str]] = []
    for raw in rows:
        cells = [_clean_cell(c) for c in raw]
        if not any(cells) or _looks_like_chrome(cells):
            continue
        cleaned.append(cells)

    if len(cleaned) < 2:
        return None

    width = max(len(r) for r in cleaned)
    cleaned = [r + [""] * (width - len(r)) for r in cleaned]

    non_empty_cols = sum(1 for c in range(width) if any(r[c] for r in cleaned))
    if non_empty_cols < 2:
        return None

    return cleaned


def _rows_to_markdown(rows: list[list[str]]) -> str:
    """Render a cleaned row list as a markdown grid. First row becomes the
    header; if it's entirely blank a synthetic Col1/Col2/... header is used.
    """
    width = max(len(r) for r in rows)
    header = rows[0]
    if not any(header):
        header = [f"Col{i+1}" for i in range(width)]
    sep = ["---"] * width
    body = rows[1:]

    def fmt(r: list[str]) -> str:
        return "| " + " | ".join(c or "" for c in r) + " |"

    return "\n".join([fmt(header), fmt(sep), *[fmt(r) for r in body]])


def _row_is_header_like(row: list[str]) -> bool:
    """True when a row looks like a header (mostly word labels), false when it
    looks like a body row (clause IDs, numeric cells). Used by the
    continuation-merge to decide whether to drop the leading row of a
    continuation table or keep it as data.
    """
    non_empty = [c for c in row if c.strip()]
    if not non_empty:
        return False
    numeric_cells = sum(
        1 for c in non_empty if any(ch.isdigit() for ch in c)
    )
    # If half or more of the non-empty cells contain digits, it's a body row.
    return numeric_cells * 2 < len(non_empty)


def _merge_continuation_tables(
    tables_by_page: dict[int, list[list[list[str]]]],
    bboxes_by_page: dict[int, list[tuple]],
) -> tuple[dict[int, list[list[list[str]]]], dict[int, list[tuple]]]:
    """Merge tables that continue from the previous page into a single chunk.

    Heuristic: the first table on page N+1 is treated as a continuation of the
    last table on the previous owner page when they have the same column count.
    Body rows of the continuation are appended to the prior table; a header-
    like leading row on the continuation is dropped, a body-like leading row
    (clause IDs, numeric cells — typical when a row was orphaned mid-table
    across a page break) is preserved.

    The "previous owner page" walks forward but only updates to a page that
    actually has at least one table left after merges, so a table that spans
    three or more pages still chains into the original.
    """
    pages = sorted(tables_by_page.keys())
    if len(pages) < 2:
        return tables_by_page, bboxes_by_page

    prev_owner = pages[0]
    for this_page in pages[1:]:
        prev_tables = tables_by_page.get(prev_owner, [])
        this_tables = tables_by_page.get(this_page, [])
        if not prev_tables or not this_tables:
            if this_tables:
                prev_owner = this_page
            continue

        last_of_prev = prev_tables[-1]
        first_of_this = this_tables[0]
        prev_width = len(last_of_prev[0]) if last_of_prev else 0
        this_width = len(first_of_this[0]) if first_of_this else 0

        if prev_width and prev_width == this_width:
            body = (
                first_of_this[1:]
                if _row_is_header_like(first_of_this[0])
                else first_of_this
            )
            last_of_prev.extend(body)
            tables_by_page[this_page] = this_tables[1:]
            bboxes_by_page[this_page] = bboxes_by_page[this_page][1:]
            logger.info(
                "Merged continuation table from page %d into page %d "
                "(now %d rows, %d cols)",
                this_page, prev_owner, len(last_of_prev), prev_width,
            )
            # If this_page still has more tables, they "own" the next chain.
            if tables_by_page[this_page]:
                prev_owner = this_page
        else:
            prev_owner = this_page

    tables_by_page = {p: ts for p, ts in tables_by_page.items() if ts}
    bboxes_by_page = {p: bs for p, bs in bboxes_by_page.items() if bs}
    return tables_by_page, bboxes_by_page


def _extract_tables(
    path: str,
) -> tuple[dict[int, list[list[list[str]]]], dict[int, list[tuple]]]:
    """Extract tables from every page as raw cleaned row lists.

    Returns
    -------
    tables_by_page  : {1-based page: [rows_of_table1, rows_of_table2, ...]}
                      where each table is a list of rows and each row is a
                      list of cleaned cell strings.
    bboxes_by_page  : {1-based page: [(x0, top, x1, bottom), ...]}
                      Bounding boxes in pdfplumber coordinates (origin =
                      top-left, y increases downward) — directly comparable
                      to PyMuPDF block bboxes so the prose path can subtract
                      table regions.
    """
    tables_by_page: dict[int, list[list[list[str]]]] = {}
    bboxes_by_page: dict[int, list[tuple]] = {}
    try:
        with pdfplumber.open(path) as pdf:
            for i, page in enumerate(pdf.pages, start=1):
                page_tables: list[list[list[str]]] = []
                bboxes: list[tuple] = []
                for table in page.find_tables():
                    rows = _clean_table_rows(table.extract())
                    if rows is not None:
                        page_tables.append(rows)
                        bboxes.append(table.bbox)
                if page_tables:
                    tables_by_page[i] = page_tables
                    bboxes_by_page[i] = bboxes
    except Exception as e:
        logger.warning(f"Table extraction failed for '{path}': {e!r}")
    return tables_by_page, bboxes_by_page


# ---------------------------------------------------------------------------
# Prose extraction (PyMuPDF) — table regions excluded
# ---------------------------------------------------------------------------

def _block_overlaps_table(
    bx0: float, by0: float, bx1: float, by1: float,
    table_bboxes: list[tuple],
    threshold: float = 0.4,
) -> bool:
    """
    True if more than `threshold` (40 %) of this text block's area
    falls inside any table bounding box.  Threshold < 1.0 tolerates
    slight bbox differences between pdfplumber and PyMuPDF.
    """
    b_area = max((bx1 - bx0) * (by1 - by0), 1.0)
    for tx0, ty0, tx1, ty1 in table_bboxes:
        ox = max(0.0, min(bx1, tx1) - max(bx0, tx0))
        oy = max(0.0, min(by1, ty1) - max(by0, ty0))
        if ox * oy / b_area >= threshold:
            return True
    return False


def _prose_without_tables(fitz_page, table_bboxes: list[tuple]) -> str:
    """
    Extract text from a PyMuPDF page, skipping any text blocks that sit
    inside a pdfplumber-detected table region.  This prevents the same
    table data appearing twice: once as a clean TABLE chunk (pdfplumber)
    and once as linearized garbage inside a prose chunk (PyMuPDF).
    """
    if not table_bboxes:
        return fitz_page.get_text("text").strip()

    parts: list[str] = []
    for block in fitz_page.get_text("blocks"):
        bx0, by0, bx1, by1, text, _, block_type = block
        if block_type != 0:          # skip image blocks
            continue
        if _block_overlaps_table(bx0, by0, bx1, by1, table_bboxes):
            continue
        parts.append(text)
    return "\n".join(parts).strip()


# ---------------------------------------------------------------------------
# Per-file loader
# ---------------------------------------------------------------------------

def _load_one(path: str) -> list[Document]:
    """
    Emit Documents for one PDF:
      • one prose Document per non-empty page  (table regions excluded)
      • one extra Document per detected table   (clean markdown grid, kept
        whole so chunking never splits a table apart; tables that span page
        boundaries are merged before rendering so the LLM sees the whole
        table in one chunk)
    """
    try:
        doc = fitz.open(path)
    except Exception as e:
        logger.warning(f"Skipping '{path}': {e!r}")
        return []

    source = os.path.basename(path)
    toc = [(p, t) for _l, t, p in doc.get_toc() if p > 0]
    tables_by_page, bboxes_by_page = _extract_tables(path)
    # Merge page-spanning continuations so a single logical rate table
    # (e.g. domestic travel.pdf's band-x-city-category grid) lands in one
    # chunk instead of two halves with the second half headerless.
    tables_by_page, bboxes_by_page = _merge_continuation_tables(
        tables_by_page, bboxes_by_page
    )

    out: list[Document] = []
    for i, page in enumerate(doc, start=1):
        section = next((t for p, t in reversed(toc) if p <= i), None)
        table_bboxes = bboxes_by_page.get(i, [])

        # Prose: PyMuPDF text with table blocks removed, then chrome stripped.
        raw_text = _prose_without_tables(page, table_bboxes)
        text = _clean_prose(raw_text)
        if text:
            out.append(Document(
                page_content=text,
                metadata={"source": source, "page": i, "section": section},
            ))

        # Tables as their own units so they embed as a clean grid rather than
        # a linearized number soup, and are never split mid-row by the chunker.
        for rows in tables_by_page.get(i, []):
            md = _rows_to_markdown(rows)
            header = f"Table from {source}, page {i}"
            if section:
                header += f" (section: {section})"
            out.append(Document(
                page_content=f"{header}:\n{md}",
                metadata={
                    "source": source,
                    "page": i,
                    "section": section,
                    "is_table": True,
                },
            ))

    doc.close()
    return out


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

@traceable(name="load_documents")
def load_documents(path: str) -> list[Document]:
    """Load a single PDF or every PDF in a directory."""
    if os.path.isdir(path):
        paths = sorted(
            os.path.join(path, f) for f in os.listdir(path)
            if f.lower().endswith(".pdf")
        )
    else:
        paths = [path]

    docs: list[Document] = []
    for p in paths:
        docs.extend(_load_one(p))

    n_tables = sum(1 for d in docs if d.metadata.get("is_table"))
    logger.info(
        f"Loaded {len(docs)} document(s) from '{path}' "
        f"({n_tables} table block(s))"
    )
    return docs
