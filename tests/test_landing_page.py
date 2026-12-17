"""The GitHub Pages landing page embeds the demo viewer and the README links to it."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_landing_page_assets_exist():
    html = (ROOT / "docs" / "index.html").read_text(encoding="utf-8")
    for ref in re.findall(r'(?:src|href)="(demo/[^"]*)"', html) + ["demo/index.html"]:
        target = ROOT / "docs" / (ref if ref.endswith(".jpg") or ref.endswith(".html") else ref + "index.html")
        assert target.exists(), ref
    assert "CC BY-NC-SA" in html  # the data licence notice must stay on the page


def test_readme_shows_the_preview_and_links_to_the_live_demo():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "docs/demo/preview.jpg" in readme
    assert "amirpourshafiee.github.io/ziggurat-sfm" in readme
    for img in re.findall(r"\((docs/demo/[^)]+\.jpg)\)", readme):
        assert (ROOT / img).exists(), img


def test_landing_files_have_no_em_dashes():
    for p in (ROOT / "README.md", ROOT / "docs" / "index.html"):
        assert not re.search("[\u2013\u2014]", p.read_text(encoding="utf-8")), p
