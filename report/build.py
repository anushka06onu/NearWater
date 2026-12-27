"""Draw the example pictures and print report.html to docs/NearWater-report.pdf. Needs: pip install playwright"""
import csv
import json
import os
from pathlib import Path

from PIL import Image, ImageDraw
from playwright.sync_api import sync_playwright

HERE = Path(__file__).parent
EXAMPLES = [102, 34, 142, 36, 16, 157]  # three ponds, then three mistakes, all from check/third


def examples():
    with open(HERE.parent / "check/third/key.csv") as f:
        key = {int(k["picture"]): k for k in csv.DictReader(f)}
    page = Image.new("RGB", (6 * 480 + 5 * 24, 480), "white")
    for i, n in enumerate(EXAMPLES):
        img = Image.open(HERE.parent / f"check/third/{n:03}.jpg").resize((480, 480), Image.LANCZOS)
        ImageDraw.Draw(img).line([(2 * x, 2 * y) for x, y in json.loads(key[n]["outline"])], fill=(255, 225, 60), width=5)
        page.paste(img, (i * 504, 0))
    page.save(HERE / "examples.jpg", quality=90)


if __name__ == "__main__":
    examples()
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=os.environ.get("CHROMIUM"))
        page = browser.new_page()
        page.goto((HERE / "report.html").resolve().as_uri())
        page.evaluate("document.fonts.ready")
        page.pdf(path=HERE.parent / "docs/NearWater-report.pdf", prefer_css_page_size=True, print_background=True)
        browser.close()
