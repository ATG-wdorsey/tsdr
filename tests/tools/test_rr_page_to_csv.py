"""The RadioReference helper (`tools/rr_page_to_csv.py`) on a made-up page in RadioReference's layout (no RadioReference
content in the repository: the owner, 2026-10-23): the sites CSV, with the system's name on every row, and the
talkgroups CSV, each read by tsdr's own import; a site number used in two RFSSs, a site cut by a page break, a cell
wrapped onto three lines, a wrapped system name, a table's header repeated at a page break, sites and talkgroups cut by
page breaks (their numbers repeated with the rest of a cell, their text printed again, their last lines carried, a
category's last row among them) beside a row whose cell wraps above it, the browser's header on every page, the page
printed at another scale; and pages it doesn't know, refused."""

import importlib.util
from pathlib import Path

import pytest

from tsdr.radio.decoders.p25 import rr_import, sites_import

_TOOL = Path(__file__).resolve().parents[2] / "tools" / "rr_page_to_csv.py"
_spec = importlib.util.spec_from_file_location("rr_page_to_csv", _TOOL)
assert _spec is not None and _spec.loader is not None
helper = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(helper)

# The sites table's and a talkgroup group's column headers, at RadioReference's x positions (pdftotext -tsv's points)
SITES_HEAD = [
    ("RFSS", 274.5),
    ("SITE", 320.7),
    ("NAC", 374.1),
    ("NAME", 415.7),
    ("COUNTY", 547.0),
    ("FREQUENCIES", 624.7),
]
TITLE = "Example County Radio Network Trunking System, Example, ..."
TG_HEAD = [
    ("DEC", 274.5),
    ("HEX", 318.4),
    ("MODE", 361.8),
    ("ALPHA", 413.5),
    ("TAG", 446.7),
    ("DESCRIPTION", 496.2),
    ("TAG", 689.9),
]


def _site(
    page: int, y: float, rfss: int, site: int, nac: str, name: list[str], county: str, count: str
):
    """A site's row: its numbers, NAC, name (one word a line, 14.63 apart, as the page wraps a cell) and count."""
    words = [
        (page, 274.5, y, str(rfss)),
        (page, 286.0, y, f"({rfss})"),
        (page, 320.7, y, f"{site:03d}"),
        (page, 344.0, y, f"({site:X})"),
        (page, 547.0, y, county),
    ]
    if nac:
        words.append((page, 374.1, y, nac))
    words += [(page, 415.7, y + 14.63 * i, word) for i, word in enumerate(name)]
    n, _, ctrl = count.partition(" · ")
    words += [
        (page, 624.7, y, n),
        (page, 637.0, y, "FREQS"),
        (page, 669.8, y, "·"),
        (page, 675.5, y, ctrl),
    ]
    return words


def _freq(page: int, y: float, mhz: str, ctrl: bool):
    return [(page, 630.4, y, mhz)] + ([(page, 682.4, y + 1.44, "CTRL")] if ctrl else [])


def _talkgroup(
    page: int,
    y: float,
    dec: str,
    hx: str,
    alpha: str,
    description: list[str],
    tag: str,
    enc: bool = False,
    cut: bool = False,
):
    """A talkgroup's row; a description of several lines centered on it, 14.63 apart (`cut`: its last line left to the
    next page)."""
    cells = [(dec, 274.5), (hx, 318.4), ("D", 361.8)] + ([("ENC", 375.0)] if enc else [])
    words = [(page, x, y, w) for w, x in cells]
    for x, w in zip((413.5, 429.7), alpha.split(), strict=True):
        words.append((page, x, y, w))
    for x, w in zip((697.1, 717.3), tag.split(), strict=False):
        words.append((page, x, y, w))
    top = y - 14.63 * (len(description) - 1) / 2
    shown = description[:-1] if cut else description
    for i, line in enumerate(shown):
        words += [(page, 496.2 + 40.0 * j, top + 14.63 * i, w) for j, w in enumerate(line.split())]
    return words


def _page(
    talkgroups_head: list[tuple[str, float]] = TG_HEAD, count_1: str = "3 · 1"
) -> list[tuple[int, float, float, str]]:
    """(page, x, y, word) of a made-up system on nine pages: RFSS 1 sites 1 and 2, RFSS 2 sites 1 (the same number as
    RFSS 1's, its name on three lines, no other site's channels) and 2 (sites 1-2 and 2-2 cut by page breaks), ten
    talkgroups in three categories (six cut by page breaks); its name wraps onto a second line; the browser's header on
    every page."""
    words = [(1, 100.0, 200.0, "Menu"), (1, 252.0, 210.0, "Links")]  # the left menu: left out
    words += [
        (1, x, 300.0, w)
        for x, w in (
            (274.5, "System"),
            (320.0, "Name:"),
            (360.0, "Example"),
            (410.0, "County"),
            (460.0, "Radio"),
        )
    ]
    words += [(1, 360.0, 314.6, "Network")]  # the value's second line, where the value starts
    words += [
        (1, x, 330.0, w)
        for x, w in ((274.5, "Sysid:"), (320.0, "2A1"), (360.0, "WACN:"), (410.0, "BEE05"))
    ]
    words += [(1, x, 500.0, w) for w, x in SITES_HEAD]
    words += _site(1, 520.0, 1, 1, "1A5", ["North", "Hill"], "Allegheny", count_1)
    words += (
        _freq(1, 552.0, "851.0125", True)
        + _freq(1, 572.0, "852.2500", False)
        + _freq(1, 592.0, "853.5000", False)
    )
    # RFSS 2's site 001: its name on three lines; its first frequency 3.24 under the name's third line, its CTRL mark
    # 4.68 under it (round 106, R106-2)
    words += _site(1, 620.26, 2, 1, "2B7", ["East", "Ridge", "Tower"], "Butler", "2 · 1")
    words += _freq(1, 652.76, "853.0125", True) + _freq(1, 672.0, "853.2625", False)
    words += _site(1, 700.0, 1, 2, "", ["South"], "Erie", "5 · 2")
    words += _freq(1, 720.0, "769.40625", True) + _freq(1, 740.0, "770.15625", True)
    words += _freq(1, 760.0, "771.00625", False) + _freq(1, 780.0, "772.50625", False)
    # the page break: the sites table's header repeated with its sort marks (as Chrome prints it), site 1-2's county
    # printed again under it (as Firefox prints a row cut by a break), then its last frequency
    words += [(2, x, 7.0, w) for w, x in SITES_HEAD]
    words += [(2, x + 26.0, 8.5, "\u2195") for _, x in SITES_HEAD[:5]]
    words += [(2, 547.0, 30.0, "Erie")]
    words += _freq(2, 70.0, "773.00625", False)
    # RFSS 2's site 002 at the bottom of page 2, its name's first line only; page 3 repeats its numbers with the name's
    # rest and part of its count (an A3 print), then its frequencies (R107-1)
    words += _site(2, 1170.0, 2, 2, "2B8", ["West"], "Mercer", "2 · 1")
    words += [(3, 274.5, 30.1, "2"), (3, 286.0, 30.1, "(2)"), (3, 320.7, 30.1, "002")]
    words += [(3, 344.0, 30.1, "(2)"), (3, 415.7, 30.1, "Valley"), (3, 637.0, 30.1, "FREQS")]
    words += _freq(3, 50.0, "851.5125", True) + _freq(3, 70.0, "851.7625", False)
    words += [
        (3, 265.5, 100.0, "Talkgroups"),
        (3, 350.0, 120.0, "Police"),
        (3, 438.2, 123.5, "Copy"),
    ]
    words += [(3, x, 140.0, w) for w, x in talkgroups_head]
    words += _talkgroup(3, 160.0, "101", "065", "PD Disp", ["Police Dispatch"], "Law Dispatch")
    words += _talkgroup(3, 1170.0, "102", "066", "PD Tac", ["Police Tactical"], "Law Tac", enc=True)
    # Page 4: the cut row's description printed again above the page's first row (Firefox), then a row whose
    # description wraps onto two lines centered on it (an A3 print)
    words += [(4, x, 7.0, w) for x, w in ((496.2, "Police"), (536.2, "Tactical"))]
    words += _talkgroup(4, 27.4, "103", "067", "FD Disp", ["Fire", "Dispatch"], "Fire Dispatch")
    words += _talkgroup(
        4, 1170.0, "104", "068", "FD Tac", ["Fire Tac 1 - Ch", "1"], "Fire-Tac", cut=True
    )
    # Page 5: the cut row's second line carried over the break, though its word is in the row already (R107-3); the
    # category's last row at the bottom
    words += [(5, 496.2, 7.0, "1")]
    words += _talkgroup(5, 27.4, "105", "069", "PD Ops", ["Police Operations"], "Law Talk")
    words += _talkgroup(5, 1170.0, "106", "06a", "PD Rec", ["Police Records"], "Law Talk")
    # Page 6: the last row's description printed again before the next category (R107-2); that category's first row cut
    # at the bottom, its description's first line only
    words += [(6, x, 7.0, w) for x, w in ((496.2, "Police"), (536.2, "Records"))]
    words += [(6, 350.0, 60.0, "Fire"), (6, 438.2, 63.5, "Copy")]
    words += [(6, x, 80.0, w) for w, x in talkgroups_head]
    words += _talkgroup(
        6, 1170.0, "201", "0c9", "FD Grnd", ["County Fire", "Ground"], "Fire-Tac", cut=True
    )
    # Page 7: its numbers again, with its description's rest under them (an A3 print: R107-1), then the last row
    words += _talkgroup(7, 30.1, "201", "0c9", "FD Grnd", [], "Fire-Tac")
    words += [(7, 496.2, 36.4, "Ground")]
    words += _talkgroup(7, 56.6, "202", "0ca", "FD Tac2", ["Fire Tactical 2"], "Fire-Tac")
    # the next page's first row's first description line, left at the bottom of this one (an A3 print)
    words += [(7, 496.2, 1160.0, "Fire")]
    # Page 8: that row whole, then a category whose first row's first line is left at the page's bottom (an A3 print)
    words += _talkgroup(8, 30.0, "203", "0cb", "FD Inv", ["Fire", "Investigation"], "Fire-Tac")
    words += [(8, 350.0, 1080.0, "EMS"), (8, 438.2, 1083.5, "Copy")]
    words += [(8, x, 1110.0, w) for w, x in talkgroups_head]
    words += [(8, 496.2, 1160.0, "Medic")]
    # Page 9: that row whole
    words += _talkgroup(9, 30.0, "301", "12d", "EMS Disp", ["Medic", "Dispatch"], "EMS Talk")
    # what the browser prints on every page: the page's title and address (Firefox's defaults; over the content)
    for page in range(1, 10):
        words += [(page, 8.0 + 50.0 * i, 16.22, w) for i, w in enumerate(TITLE.split())]
        words += [(page, 607.4, 16.22, "https://www.example.com/db/sid/1")]
    return words


def _tsv(path: Path, scale: float = 1.0, **kwargs) -> Path:
    lines = [
        "level\tpage_num\tpar_num\tblock_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext"
    ]
    for page, x, y, word in _page(**kwargs):
        lines.append(
            f"5\t{page}\t0\t0\t0\t0\t{x * scale}\t{y * scale}\t{6.0 * len(word) * scale}\t{9.2 * scale}\t100\t{word}"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


@pytest.mark.parametrize("scale", [1.0, 0.727])  # 0.727: another print scale (round 106's lead)
def test_the_helper_writes_what_tsdr_imports(tmp_path, scale):
    out = tmp_path / "out"
    assert helper.main([str(_tsv(tmp_path / "page.tsv", scale)), str(out), "example"]) == 0
    systems = sites_import.parse((out / "example_sites.csv").read_bytes())
    assert list(systems) == [(0xBEE05, 0x2A1)]
    system = systems[(0xBEE05, 0x2A1)]
    assert (
        system.name == "Example County Radio Network"
    )  # on every row (DESIGN-M4c section 3), its two lines joined
    assert system.sites == {
        (0x2A1, 1, 1): (
            "North Hill",
            "Allegheny",
            0x1A5,
            (851_012_500,),
            (852_250_000, 853_500_000),
        ),
        # the same site number in another RFSS: a site of its own (R106-1), its first channel a control one (R106-2)
        (0x2A1, 2, 1): ("East Ridge Tower", "Butler", 0x2B7, (853_012_500,), (853_262_500,)),
        # cut by a page break: one site, every channel once
        (0x2A1, 1, 2): (
            "South",
            "Erie",
            None,
            (769_406_250, 770_156_250),
            (771_006_250, 772_506_250, 773_006_250),
        ),
        # cut by a page break, its numbers repeated with the rest of its name (R107-1)
        (0x2A1, 2, 2): ("West Valley", "Mercer", 0x2B8, (851_512_500,), (851_762_500,)),
    }
    talkgroups = rr_import.parse((out / "example_talkgroups.csv").read_bytes())
    by_group = {
        r["group"]: (r["name"], r["description"], r["mode"], r["tag"], r["category"])
        for r in talkgroups.rows
    }
    assert by_group == {
        "101": ("PD Disp", "Police Dispatch", "D", "Law Dispatch", "Police"),
        "102": ("PD Tac", "Police Tactical", "DE", "Law Tac", "Police"),
        # its description wraps above it at the top of a page, beside the line 102 printed again there
        "103": ("FD Disp", "Fire Dispatch", "D", "Fire Dispatch", "Police"),
        # its last line carried over the break, though its word is in the row already (R107-3)
        "104": ("FD Tac", "Fire Tac 1 - Ch 1", "D", "Fire-Tac", "Police"),
        "105": ("PD Ops", "Police Operations", "D", "Law Talk", "Police"),
        # the category's last row, printed again on the next page (R107-2)
        "106": ("PD Rec", "Police Records", "D", "Law Talk", "Police"),
        # its two copies joined (R107-1)
        "201": ("FD Grnd", "County Fire Ground", "D", "Fire-Tac", "Fire"),
        "202": ("FD Tac2", "Fire Tactical 2", "D", "Fire-Tac", "Fire"),
        # its first line also left at the bottom of the page before (an A3 print)
        "203": ("FD Inv", "Fire Investigation", "D", "Fire-Tac", "Fire"),
        # the same, its category's first row
        "301": ("EMS Disp", "Medic Dispatch", "D", "EMS Talk", "EMS"),
    }
    for name in ("system.csv", "site_frequencies.csv", "capture_plans.csv", "notes.txt"):
        assert (out / f"example_{name}").exists()


def test_problems_are_listed_and_the_exit_status_says_so(tmp_path, capsys):
    # a site whose frequencies don't add up to the page's count: the files written, the problem listed, exit 1 (the
    # owner)
    page = _tsv(tmp_path / "page.tsv", count_1="4 · 1")
    assert helper.main([str(page), str(tmp_path / "out"), "example"]) == 1
    assert "3 frequencies (1 control) parsed, 4 (1) listed" in capsys.readouterr().out
    assert (tmp_path / "out" / "example_sites.csv").exists()


def test_pages_it_doesnt_know_are_refused(tmp_path, capsys):
    other = tmp_path / "other.tsv"
    other.write_text(
        "level\tpage_num\n5\t1\t0\t0\t0\t0\t300\t100\t30\t9\t100\tHello\n", encoding="utf-8"
    )
    assert helper.main([str(other), str(tmp_path / "out")]) == 2
    assert "no sites table" in capsys.readouterr().err
    # a talkgroups table whose header lost a column (R106-3)
    changed = _tsv(
        tmp_path / "changed.tsv", talkgroups_head=[h for h in TG_HEAD if h[0] != "ALPHA"]
    )
    assert helper.main([str(changed), str(tmp_path / "out")]) == 2
    assert "talkgroups table's header" in capsys.readouterr().err
    # neither a PDF nor pdftotext's text (a saved web page in another encoding: R106-4)
    html = tmp_path / "page.html"
    html.write_bytes(b"<html>\xff\xfe caf\xe9</html>")
    assert helper.main([str(html), str(tmp_path / "out")]) == 2
    assert "neither a PDF" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()
