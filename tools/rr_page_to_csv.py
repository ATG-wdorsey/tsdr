#!/usr/bin/env python3
"""Turn a RadioReference trunked-system page, saved as PDF, into the CSV files tsdr imports (`p25 import`).

Usage: python3 tools/rr_page_to_csv.py <page.pdf or page.tsv> <out dir> [<prefix>]

The page is read through `pdftotext -tsv` (poppler-utils), from the words' positions; a .tsv made that way is read as
it is. It writes, as `<prefix>_<name>`:

- `sites.csv`: one row per site, the columns tsdr's sites import reads (`wacn, sysid, system_name, rfss, site, nac,
  name, county, control_channels_mhz, voice_channels_mhz`) and a capture plan per site that tsdr ignores (its bands, the
  span, a center and the least sample rate holding every channel when the site uses one band);
- `talkgroups.csv`: RadioReference's talkgroup columns (Decimal, Hex, Alpha Tag, Mode, Description, Tag, Category);
- `system.csv`, `site_frequencies.csv` (every frequency, control or not), `capture_plans.csv` (a plan per site and
  band), and `notes.txt` (the talkgroup categories' notes).

It is a helper outside tsdr: RadioReference's layout changes on its schedule, not tsdr's. A page it doesn't recognize is
refused, saying so (exit status 2); what it finds odd (a site's frequency count that doesn't match the page's) is
printed, the files written all the same, and the exit status is 1 (the owner, 2026-10-23: check the page first).

How the page is read: columns are found by their headers' x positions, the sites table's once (it is one HTML table),
each talkgroup group's at its own header (each group is a table of its own, with its own widths). A table cell can wrap
onto several lines, centered on its row, so each line goes to the row whose anchor (its DEC, or its site number) is
nearest. A row cut by a page break shows on both pages: its numbers again, with its cells whole or holding only the
lines not yet printed (the two copies joined cell by cell), or, without the numbers, a cell's line printed again on the
other side of the break (the cut row's last line at the next page's top, or the next page's first row's first line at
this page's bottom: left out) or its further lines carried over (added to that row). What the browser prints on every
page (its header and footer) and a table's header repeated at a page break (Chrome) are left out.
"""

from __future__ import annotations

import argparse
import csv
import re
import shutil
import subprocess
import sys
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

# Where the page's content starts, found from the sites table's header (R106): on a wide print (A3) RadioReference's
# left menu ends at x 252, the content starts at 265.5 and the RFSS header is at 274.5, its COUNTY header 272.49
# further right; in Firefox's system print dialog and in Chrome the menu is gone and everything is 220 points further
# left, the same size; another print scale shrinks or grows it all. So the scale is the headers' distance against
# 272.49, and the edge 14.5 points (at that scale) left of the RFSS header.
RFSS_TO_COUNTY, RFSS_MARGIN = 272.49, 14.5
USABLE = 0.45  # tsdr's usable share of the capture on either side of its center
HALF_CHANNEL_MHZ = 0.00625
LINE_TOL = 4.5  # words within this many points of a line's word are on it (a heading's "Copy" button sits 3.5 lower)
CELL_GAP = 18.0  # a cell's next line is this near (its lines 14.6 apart; the system's fields 23.4)
PAGE_SPAN = 10000.0  # pages laid end to end: y = page * PAGE_SPAN + top

# P25's bands as tsdr places them (src/tsdr/radio/decoders/p25/placement.py BANDS), MHz, [low, high)
BANDS = (
    ("VHF", 136.0, 174.000001),
    ("UHF", 380.0, 520.000001),
    ("700", 763.0, 806.0),
    ("800", 806.0, 870.000001),
    ("900", 896.0, 941.000001),
)


class NotRecognized(Exception):
    """The page isn't a RadioReference trunked-system page in a layout this helper knows."""


def band(mhz: float) -> str:
    return next((name for name, lo, hi in BANDS if lo <= mhz < hi), "other")


def plan(values: list[float]) -> tuple[float, float, float, float, float]:
    """low, high, span, the capture center and the minimum sample rate (MS/s) whose usable band holds them all."""
    low, high = min(values), max(values)
    return (
        low,
        high,
        high - low,
        (low + high) / 2,
        (high - low + 2 * HALF_CHANNEL_MHZ) / (2 * USABLE),
    )


class Word:
    __slots__ = ("text", "w", "x", "y")

    def __init__(self, x: float, y: float, w: float, text: str):
        self.x, self.y, self.w, self.text = x, y, w, text


def read_words(lines: Iterable[str]) -> list[Word]:
    """The page's words from `pdftotext -tsv` output (level 5 rows), pages laid end to end, without what the browser
    prints on every page (its header and footer: the page's title and address, the date): on a print of two pages or
    more, a word at the same place on every page marks its line, which is left out with every word on it (a page
    number too). The header can sit over a table cut by the page break (Firefox's defaults)."""
    rows = []
    it = iter(lines)
    next(it, None)  # the header
    for line in it:
        p = line.rstrip("\n").split("\t")
        if len(p) < 12 or p[0] != "5":
            continue
        rows.append(p)
    pages = {p[1] for p in rows}
    if len(pages) > 1:
        seen: dict[tuple[str, ...], set[str]] = {}
        for p in rows:
            seen.setdefault((p[6], p[7], p[9], p[11]), set()).add(p[1])
        furniture = {(k[1], k[2]) for k, on in seen.items() if len(on) == len(pages)}
        rows = [p for p in rows if (p[7], p[9]) not in furniture]
    words = [
        Word(float(p[6]), int(p[1]) * PAGE_SPAN + float(p[7]), float(p[8]), p[11]) for p in rows
    ]
    words.sort(key=lambda wd: (wd.y, wd.x))
    return words


def lines_of(words: list[Word], tol: float = LINE_TOL) -> list[list[Word]]:
    """The words (sorted by y, then x) in lines: a word within `tol` of the line's nearest word joins it, so a line's
    words chain (a CTRL mark sits 1.4 lower than its frequency, which a wrapped cell may put 3 lower than the line's
    first word: R106-2)."""
    lines: list[list[Word]] = []
    for wd in words:
        if lines and abs(lines[-1][-1].y - wd.y) <= tol:
            lines[-1].append(wd)
        else:
            lines.append([wd])
    for ln in lines:
        ln.sort(key=lambda wd: wd.x)
    return lines


def text(ws: list[Word]) -> str:
    return " ".join(w.text for w in ws)


def column(x: float, starts: list[float], slack: float = 4.0) -> int:
    """The index of the column whose header starts at or left of x (a few points of slack)."""
    k = 0
    for i, s in enumerate(starts):
        if x >= s - slack:
            k = i
    return k


def page_of(ln: list[Word]) -> int:
    return int(ln[0].y // PAGE_SPAN)


def within(part: list[str], whole: list[str]) -> bool:
    return any(whole[i : i + len(part)] == part for i in range(len(whole) - len(part) + 1))


def joined(first: list[Any], second: list[Any], word: Callable[[Any], str] = str) -> list[Any]:
    """A cell of a row cut by a page break, from its copies on the two pages: one copy when the other is within it (the
    cell whole on both), else the first page's then the rest of the second's (the words the first ends with left out
    once: R107-1)."""
    a, b = [word(x) for x in first], [word(x) for x in second]
    if within(b, a):
        return first
    if within(a, b):
        return second
    k = max((n for n in range(1, min(len(a), len(b)) + 1) if a[-n:] == b[:n]), default=0)
    return first + second[k:]


def printed_again(cols: dict[int, list[Word]], cells: dict[int, list[Word]], tol: float) -> bool:
    """Whether a line's words are, column by column, a whole line its row's cell already holds: a row cut by a page
    break, its cell's last line(s) printed again at the top of the next page (Firefox's prints), not a
    carried line that repeats some of the cell's words (R107-3)."""

    def lines(ws: list[Word]) -> list[list[str]]:
        return [[w.text for w in ln] for ln in lines_of(sorted(ws, key=lambda w: (w.y, w.x)), tol)]

    return bool(cols) and all(
        [w.text for w in ws] in lines(cells.get(k, [])) for k, ws in cols.items()
    )


def page_lines(src: Path) -> list[str]:
    """The page's `pdftotext -tsv` lines: run on a PDF, read from a .tsv."""
    if src.suffix.lower() != ".pdf":
        try:
            return src.read_text(encoding="utf-8").splitlines()
        except UnicodeDecodeError:
            raise NotRecognized("neither a PDF nor pdftotext -tsv's output") from None
    if shutil.which("pdftotext") is None:
        raise NotRecognized("pdftotext isn't installed (it comes with poppler-utils)")
    done = subprocess.run(
        ["pdftotext", "-tsv", str(src), "-"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    if done.returncode != 0:
        raise NotRecognized(f"pdftotext couldn't read {src.name}: {done.stderr.strip()}")
    return done.stdout.splitlines()


def convert(words: list[Word], label: str) -> dict[str, Any]:
    """The system, its sites and its talkgroups from the page's words; what was merged and what looked wrong."""
    problems: list[str] = []
    merged: list[str] = []

    # --- The page's scale: from the sites table's header (RFSS ... COUNTY on one line) -------------------------------
    rfss = next(
        (
            w
            for w in words
            if w.text == "RFSS"
            and any(o.text == "COUNTY" and abs(o.y - w.y) <= LINE_TOL for o in words)
        ),
        None,
    )
    if rfss is None:
        raise NotRecognized("no sites table (RFSS, SITE, NAC, NAME, COUNTY, FREQUENCIES) found")
    county = min(
        (o for o in words if o.text == "COUNTY" and abs(o.y - rfss.y) <= LINE_TOL),
        key=lambda o: o.x,
    )
    scale = (county.x - rfss.x) / RFSS_TO_COUNTY
    if not 0.2 <= scale <= 5.0:
        raise NotRecognized("the sites table's header isn't laid out as RadioReference's")
    lines = lines_of([w for w in words if w.x >= rfss.x - RFSS_MARGIN * scale], LINE_TOL * scale)
    slack = 4.0 * scale

    # --- The system ---------------------------------------------------------------------------------------------
    flat = [text(ln) for ln in lines]

    def after(label_: str) -> str:
        """A field's value, with the lines its cell wraps onto (they start where the value starts: R106-8)."""
        for i, t in enumerate(flat):
            if not t.startswith(label_):
                continue
            value = t[len(label_) :].strip()
            n = len(label_.split())
            start = lines[i][n].x if len(lines[i]) > n else None
            j = i + 1
            while (
                start is not None
                and j < len(lines)
                and lines[j][0].y - lines[j - 1][0].y <= CELL_GAP * scale
                and abs(lines[j][0].x - start) <= slack
            ):
                value += " " + flat[j]
                j += 1
            return value
        return ""

    updated = ""
    for i, t in enumerate(flat):
        if t.startswith("Last Updated:"):
            updated = t[len("Last Updated:") :].strip()
            j = i + 1
            while "[" in updated and "]" not in updated and j < len(flat):
                updated += " " + flat[j]
                j += 1
            break
    sysid_m = re.search(r"Sysid:\s*([0-9A-F]+)\s+WACN:\s*([0-9A-F]+)", "\n".join(flat))
    if sysid_m is None:
        raise NotRecognized("no Sysid and WACN found: not a RadioReference trunked-system page")
    sysid, wacn = sysid_m.group(1), sysid_m.group(2)
    system = {
        "system_name": after("System Name:"),
        "location": after("Location:"),
        "county": after("County:"),
        "system_type": after("System Type:"),
        "system_voice": after("System Voice:"),
        "wacn": wacn,
        "sysid": sysid,
        "last_updated": updated,
        "source": label,
    }

    # --- Sites ---------------------------------------------------------------------------------------------------
    head = next(i for i, ln in enumerate(lines) if rfss in ln)
    names = ["RFSS", "SITE", "NAC", "NAME", "COUNTY", "FREQUENCIES"]
    try:
        starts = [next(w.x for w in lines[head] if w.text == n) for n in names]
    except StopIteration:
        raise NotRecognized(f"the sites table's header isn't {', '.join(names)}") from None
    # The talkgroups' tab bar ("Talkgroups  Sites  Navigate ..."), its words a few points apart in height.
    end = next((i for i in range(head, len(lines)) if lines[i][0].text == "Talkgroups"), len(lines))
    sites: list[dict[str, Any]] = []
    cur: dict[str, Any] | None = None

    def new_site() -> dict[str, Any]:
        return {"cells": {k: [] for k in range(6)}, "freqs": []}

    freq_re = re.compile(r"^\d{2,3}\.\d{2,5}$")
    # The table's header printed again at the top of a page (Chrome repeats it, its sort marks with it): left out, so
    # the line after it is the page's first.
    body = []
    for ln in lines[head + 1 : end]:
        if [w.text for w in ln if len(w.text) > 1 or w.text.isalnum()] == names:
            merged.append("the sites table's header repeated at a page break, left out")
        else:
            body.append(ln)
    for i, ln in enumerate(body):
        cols: dict[int, list[Word]] = {}
        for w in ln:
            cols.setdefault(column(w.x, starts, slack), []).append(w)
        freq_words = [w for w in cols.get(5, []) if freq_re.match(w.text)]
        other = [w for k, ws in cols.items() for w in ws if k < 5] + [
            w for w in cols.get(5, []) if not freq_re.match(w.text) and w.text != "CTRL"
        ]
        if (
            cur is not None
            and not freq_words
            and not cols.get(1)
            and page_of(body[i - 1] if i else lines[head]) < page_of(ln)
            and printed_again(cols, cur["cells"], LINE_TOL * scale)
        ):
            merged.append(f"site text {text(ln)!r} printed again after a page break, left out")
            continue
        if other and (cur is None or cur["freqs"]):
            cur = new_site()
            sites.append(cur)
        if cur is None:
            continue
        if cols.get(1) and cur["cells"][1]:
            # Numbers before any frequency of the site: its header row repeated at a page break, each cell whole or
            # holding the rest of a wrapped one (R107-1), joined into the site's; another site's numbers (after a site
            # listed without frequencies: Q205) are left out, its count's problem listed.
            if all(
                within([w.text for w in cols[k]], [w.text for w in cur["cells"][k]])
                for k in (0, 1)
                if cols.get(k)
            ):
                merged.append(f"site header {text(cols[1])} repeated at a page break, merged")
                for k, ws in cols.items():
                    part = [
                        w for w in ws if k < 5 or (not freq_re.match(w.text) and w.text != "CTRL")
                    ]
                    cur["cells"][k] = joined(cur["cells"][k], part, lambda w: w.text)
            else:
                merged.append(
                    f"site header {text(cols[1])} after a site without frequencies, dropped"
                )
        else:
            for k, ws in cols.items():
                if k < 5:
                    cur["cells"][k].extend(ws)
                else:
                    cur["cells"][5].extend(
                        w for w in ws if not freq_re.match(w.text) and w.text != "CTRL"
                    )
        # a CTRL mark follows its frequency: the nearest to its left (several frequencies share a line in the narrower
        # layout)
        control = set()
        for cw in ln:
            if cw.text == "CTRL":
                left = [fw for fw in freq_words if fw.x < cw.x]
                if left:
                    control.add(id(max(left, key=lambda fw: fw.x)))
        for fw in freq_words:
            ctrl = id(fw) in control
            known = [i for i, (f_, _) in enumerate(cur["freqs"]) if f_ == fw.text]
            if known:
                # Repeated at a page break (one copy may have lost its CTRL mark): one entry, control if either says so.
                merged.append(f"frequency {fw.text} repeated at a page break, merged")
                k = known[0]
                cur["freqs"][k] = (fw.text, cur["freqs"][k][1] or ctrl)
                continue
            cur["freqs"].append((fw.text, ctrl))

    site_rows = []
    for s in sites:
        c = s["cells"]
        rfss_t, site_t, nac_t = text(c[0]), text(c[1]), text(c[2])
        m1, m2 = re.match(r"(\d+)", rfss_t), re.match(r"(\d{3}) \(([0-9A-F]+)\)", site_t)
        count = re.search(r"(\d+) FREQS(?: · (\d+))?", text(c[5]))
        if not (m1 and m2):
            problems.append(f"a site without its numbers: {rfss_t!r} {site_t!r} {text(c[3])!r}")
            continue
        row: dict[str, Any] = {
            "rfss": int(m1.group(1)),
            "site": int(m2.group(1)),
            "site_hex": m2.group(2),
            "nac": nac_t if re.fullmatch(r"[0-9A-F]{3}", nac_t) else "",
            "name": text(c[3]),
            "county": text(c[4]),
            "freqs": s["freqs"],
            "listed": (int(count.group(1)), int(count.group(2) or 0)) if count else None,
        }
        site_rows.append(row)
    # A site cut by a page break shows its numbers twice; merge rows of the same site: its RFSS and number (P25 numbers
    # sites within an RFSS: DESIGN-M4c section 3, R106-1).
    by_site: dict[tuple[int, int], dict[str, Any]] = {}
    for r in site_rows:
        site_key = (r["rfss"], r["site"])
        if site_key in by_site:
            merged.append(f"site {r['rfss']}-{r['site']}: repeated at a page break, merged")
            keep = by_site[site_key]
            keep["listed"] = keep["listed"] or r["listed"]
            for key in ("name", "county"):
                keep[key] = " ".join(joined(keep[key].split(), r[key].split()))
            keep["nac"] = keep["nac"] or r["nac"]
            for f in r["freqs"]:
                if f not in keep["freqs"]:
                    keep["freqs"].append(f)
        else:
            by_site[site_key] = r
    site_rows = list(by_site.values())
    if not site_rows:
        raise NotRecognized("no site read from the sites table (a layout this helper doesn't know)")
    # each site's frequencies against the page's count, once its parts are merged (a page break splits them)
    for row in site_rows:
        nctrl = sum(1 for _, ctrl in row["freqs"] if ctrl)
        if row["listed"] is None:
            problems.append(
                f"site {row['rfss']}-{row['site']} ({row['name']}): no frequency count found"
            )
        elif (len(row["freqs"]), nctrl) != row["listed"]:
            problems.append(
                f"site {row['rfss']}-{row['site']} ({row['name']}): {len(row['freqs'])} frequencies ({nctrl} "
                f"control) parsed, {row['listed'][0]} ({row['listed'][1]}) listed"
            )

    # --- Talkgroups ----------------------------------------------------------------------------------------------
    talkgroups: list[dict[str, Any]] = []
    notes: list[str] = []
    category: str | None = None
    tg_starts: list[float] | None = None
    group_lines: list[list[Word]] = []

    def flush_group() -> None:
        if category is None or tg_starts is None:
            return
        rows = [ln for ln in group_lines if ln]
        # A row's anchor is its DEC. A line with a HEX and no DEC is a row too: either a row the layout split (its DEC
        # on the next line) or a page-break remnant of the next row. Either way it merges with the row of the same
        # number.
        anchors = []
        for ln in rows:
            dec_w = next(
                (w for w in ln if column(w.x, tg_starts, slack) == 0 and w.text.isdigit()), None
            )
            hex_w = next(
                (
                    w
                    for w in ln
                    if column(w.x, tg_starts, slack) == 1 and re.fullmatch(r"[0-9a-f]{3,4}", w.text)
                ),
                None,
            )
            if dec_w is not None:
                anchors.append((ln[0].y, dec_w.text))
            elif hex_w is not None:
                anchors.append((ln[0].y, str(int(hex_w.text, 16))))
        if not anchors:
            return
        cells: list[dict[int, list[Word]]] = [{} for _ in anchors]
        own = [min(range(len(anchors)), key=lambda a: abs(anchors[a][0] - ln[0].y)) for ln in rows]
        by_col: list[dict[int, list[Word]]] = []
        for ln in rows:
            cols: dict[int, list[Word]] = {}
            for w in ln:
                cols.setdefault(column(w.x, tg_starts, slack), []).append(w)
            by_col.append(cols)

        def cut(i: int) -> int | None:
            """The row a page break cut whose text line i is, if any: no row of the group is on the line's page (after a
            group's last row, R107-2, or before its first, its first line left before the break): its nearest row; or
            the line is above its page's first row, or below its page's last row (the next page's first row's first
            line, left before the break), and not centered in its nearest row's cells (a wrapped cell's lines sit as far
            above the row's line as below): the row on the break's other side."""
            k, y = own[i], rows[i][0].y
            page = page_of(rows[i])
            if int(anchors[k][0] // PAGE_SPAN) != page:
                return k
            d = anchors[k][0] - y
            other = k - 1 if d > 0 else k + 1
            if (
                d == 0
                or not 0 <= other < len(anchors)
                or int(anchors[other][0] // PAGE_SPAN) == page
            ):
                return None
            mirror = anchors[k][0] + d
            centered = all(
                any(
                    w.y >= mirror - slack if d > 0 else w.y <= mirror + slack
                    for j in range(len(rows))
                    if own[j] == k
                    for w in by_col[j].get(col, [])
                )
                for col in by_col[i]
            )
            return None if centered else other

        to = [cut(i) for i in range(len(rows))]
        front: dict[tuple[int, int], int] = {}
        for i in range(len(rows)):
            if to[i] is None:
                for col, ws in by_col[i].items():
                    cells[own[i]].setdefault(col, []).extend(ws)
        for i in range(len(rows)):
            k = to[i]
            if k is None:
                continue
            if printed_again(by_col[i], cells[k], LINE_TOL * scale):
                merged.append(
                    f"talkgroup {anchors[k][1]}: {text(rows[i])!r} printed again after a page break, left out"
                )
            else:
                merged.append(
                    f"talkgroup {anchors[k][1]}: {text(rows[i])!r} carried over a page break"
                )
                for col, ws in by_col[i].items():
                    if rows[i][0].y < anchors[k][0]:  # the row's first lines, left before the break
                        at = front.get((k, col), 0)
                        cells[k].setdefault(col, [])[at:at] = ws
                        front[(k, col)] = at + len(ws)
                    else:
                        cells[k].setdefault(col, []).extend(ws)
        for (_, dec_text), c in zip(anchors, cells, strict=True):
            dec = int(dec_text)
            online = any(w.text == "ONLINE" for w in c.get(0, []) + c.get(1, []))
            hx = next((w.text for w in c.get(1, []) if re.fullmatch(r"[0-9a-f]+", w.text)), "")
            mode_words = [w.text for w in c.get(2, [])]
            mode = next((t for t in mode_words if t in ("D", "T", "A", "M")), "")
            enc = next((t for t in mode_words if t in ("ENC", "enc")), None)
            code = mode + ({"ENC": "E", "enc": "e"}[enc] if enc else "")
            row: dict[str, Any] = {
                "Decimal": dec,
                "Hex": hx,
                "Alpha Tag": text(c.get(3, [])),
                "Mode": code,
                "Description": text(c.get(4, [])),
                "Tag": text(c.get(5, [])),
                "Category": category,
                "_online": online,
            }
            if hx and int(hx, 16) != dec:
                problems.append(f"talkgroup {dec}: hex {hx} doesn't match")
            last = talkgroups[-1] if talkgroups else None
            if last is not None and (last["Decimal"], last["Category"]) == (dec, category):
                merged.append(f"talkgroup {dec}: repeated at a page break, merged")
                for key in ("Hex", "Mode"):
                    if len(row[key]) > len(last[key]):
                        last[key] = row[key]
                for key in ("Alpha Tag", "Description", "Tag"):
                    last[key] = " ".join(joined(last[key].split(), row[key].split()))
                continue
            talkgroups.append(row)

    for ln in lines[end + 1 :]:
        t = text(ln)
        if ln[-1].text == "Copy" and len(ln) > 1:
            flush_group()
            category = text(ln[:-1])
            tg_starts = None
            group_lines = []
        elif ln[0].text == "DEC" and "DESCRIPTION" in t:
            if tg_starts is None:
                xs = [w.x for w in ln]
                words_ = [w.text for w in ln]
                try:
                    tg_starts = [
                        xs[words_.index("DEC")],
                        xs[words_.index("HEX")],
                        xs[words_.index("MODE")],
                        xs[words_.index("ALPHA")],
                        xs[words_.index("DESCRIPTION")],
                        xs[len(words_) - 1 - words_[::-1].index("TAG")],
                    ]
                except ValueError:
                    raise NotRecognized(
                        f"a talkgroups table's header isn't DEC, HEX, MODE, ALPHA TAG, DESCRIPTION, TAG: {t!r}"
                    ) from None
        elif tg_starts is None:
            if category is not None and not t.startswith("Grouped") and not t.startswith("Rev:"):
                notes.append(f"{category}: {t}")
        else:
            group_lines.append(ln)
    flush_group()

    if not talkgroups:
        problems.append(
            "no talkgroups found (no talkgroups table recognized: DEC, HEX, MODE, ALPHA TAG, ...)"
        )
    for tg in talkgroups:
        for key in ("Hex", "Mode", "Tag"):
            if not tg[key]:
                problems.append(f"talkgroup {tg['Decimal']} ({tg['Category']}): no {key}")
    return {
        "system": system,
        "sites": site_rows,
        "talkgroups": talkgroups,
        "notes": notes,
        "merged": merged,
        "problems": problems,
    }


def write(page: dict[str, Any], out: Path, prefix: str) -> None:
    """The five CSV files and the notes."""
    system, site_rows, problems = page["system"], page["sites"], page["problems"]
    wacn, sysid, system_name = system["wacn"], system["sysid"], system["system_name"]
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"{prefix}_system.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(system))
        w.writeheader()
        w.writerow(system)
    # One capture plan per band a site uses: a site on VHF and 700 MHz needs one capture per band (a receiver follows
    # one of them at a time). The sites file shows the plan when the site uses one band; the plans file has them all.
    with (
        open(out / f"{prefix}_sites.csv", "w", newline="", encoding="utf-8") as f,
        open(out / f"{prefix}_capture_plans.csv", "w", newline="", encoding="utf-8") as g,
    ):
        cols = [
            "wacn",
            "sysid",
            "system_name",
            "rfss",
            "site",
            "site_hex",
            "nac",
            "name",
            "county",
            "bands",
            "control_channels_mhz",
            "voice_channels_mhz",
            "freqs",
            "low_mhz",
            "high_mhz",
            "span_mhz",
            "capture_center_mhz",
            "min_sample_rate_msps",
        ]
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        pw = csv.writer(g)
        pw.writerow(
            [
                "wacn",
                "sysid",
                "rfss",
                "site",
                "nac",
                "name",
                "band",
                "control_channels_mhz",
                "voice_channels_mhz",
                "low_mhz",
                "high_mhz",
                "span_mhz",
                "capture_center_mhz",
                "min_sample_rate_msps",
            ]
        )
        order = [b[0] for b in BANDS] + ["other"]
        for s in site_rows:
            values = [float(fr) for fr, _ in s["freqs"]]
            if not values:
                problems.append(f"site {s['rfss']}-{s['site']} ({s['name']}): no frequencies")
                continue
            bands = sorted({band(v) for v in values}, key=order.index)
            for b in bands:
                fs = [(fr, c) for fr, c in s["freqs"] if band(float(fr)) == b]
                lo, hi, span, center, rate = plan([float(fr) for fr, _ in fs])
                pw.writerow(
                    [
                        wacn,
                        sysid,
                        s["rfss"],
                        s["site"],
                        s["nac"],
                        s["name"],
                        b,
                        ";".join(fr for fr, c in fs if c),
                        ";".join(fr for fr, c in fs if not c),
                        f"{lo:.4f}",
                        f"{hi:.4f}",
                        f"{span:.4f}",
                        f"{center:.4f}",
                        f"{rate:.2f}",
                    ]
                )
            row = {
                "wacn": wacn,
                "sysid": sysid,
                "system_name": system_name,
                "rfss": s["rfss"],
                "site": s["site"],
                "site_hex": s["site_hex"],
                "nac": s["nac"],
                "name": s["name"],
                "county": s["county"],
                "bands": ";".join(bands),
                "control_channels_mhz": ";".join(fr for fr, c in s["freqs"] if c),
                "voice_channels_mhz": ";".join(fr for fr, c in s["freqs"] if not c),
                "freqs": len(values),
            }
            if len(bands) == 1:
                lo, hi, span, center, rate = plan(values)
                row.update(
                    {
                        "low_mhz": f"{lo:.4f}",
                        "high_mhz": f"{hi:.4f}",
                        "span_mhz": f"{span:.4f}",
                        "capture_center_mhz": f"{center:.4f}",
                        "min_sample_rate_msps": f"{rate:.2f}",
                    }
                )
            w.writerow(row)
    with open(out / f"{prefix}_site_frequencies.csv", "w", newline="", encoding="utf-8") as f:
        fw = csv.writer(f)
        fw.writerow(
            ["wacn", "sysid", "rfss", "site", "nac", "site_name", "frequency_mhz", "control"]
        )
        for s in site_rows:
            for fr, c in s["freqs"]:
                fw.writerow(
                    [
                        wacn,
                        sysid,
                        s["rfss"],
                        s["site"],
                        s["nac"],
                        s["name"],
                        fr,
                        "yes" if c else "no",
                    ]
                )
    with open(out / f"{prefix}_talkgroups.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["Decimal", "Hex", "Alpha Tag", "Mode", "Description", "Tag", "Category"],
            extrasaction="ignore",
        )
        w.writeheader()
        for tg in page["talkgroups"]:
            w.writerow(tg)
    with open(out / f"{prefix}_notes.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(page["notes"]) + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="A RadioReference trunked-system page, saved as PDF, to the CSV files tsdr imports"
    )
    parser.add_argument(
        "page", type=Path, help="the page saved as PDF (or pdftotext -tsv's output, .tsv)"
    )
    parser.add_argument("out", type=Path, help="the folder the CSV files go in")
    parser.add_argument(
        "prefix", nargs="?", default="", help="the files' name prefix (default: the page's name)"
    )
    args = parser.parse_args(argv)
    prefix = (
        args.prefix or re.sub(r"[^a-z0-9]+", "_", args.page.stem.lower()).strip("_")[:40] or "rr"
    )
    try:
        page = convert(read_words(page_lines(args.page)), args.page.name)
    except NotRecognized as e:
        print(f"{args.page.name}: {e}", file=sys.stderr)
        return 2
    write(page, args.out, prefix)
    system, talkgroups = page["system"], page["talkgroups"]
    modes: dict[str, int] = {}
    for tg in talkgroups:
        modes[tg["Mode"]] = modes.get(tg["Mode"], 0) + 1
    print(f"system: {system['system_name']} WACN {system['wacn']} SYSID {system['sysid']}")
    print(
        f"sites: {len(page['sites'])}, frequencies: {sum(len(s['freqs']) for s in page['sites'])}"
    )
    print(
        f"talkgroups: {len(talkgroups)} in {len({tg['Category'] for tg in talkgroups})} categories; "
        f"{sum(tg['_online'] for tg in talkgroups)} with a live feed"
    )
    print(f"modes: {dict(sorted(modes.items()))}")
    print(f"notes: {len(page['notes'])} lines")
    print(f"merged: {len(page['merged'])}")
    print(f"problems: {len(page['problems'])}")
    for p in page["problems"]:
        print("  " + p)
    print(f"written: {args.out / prefix}_*.csv")
    return 1 if page["problems"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
