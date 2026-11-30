"""Drives the running Streamlit UI with headless Chrome and saves screenshots for the report.

Usage: streamlit must be running on 127.0.0.1:8501, then
    python docs/ui_screenshots.py
"""
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

OUT = Path(__file__).resolve().parents[1] / "reports" / "figures" / "ui"
OUT.mkdir(parents=True, exist_ok=True)
URL = "http://127.0.0.1:8501"
CHILD = sys.argv[1] if len(sys.argv) > 1 else None

with sync_playwright() as p:
    b = p.chromium.launch(executable_path="/usr/bin/google-chrome", headless=True)
    pg = b.new_page(viewport={"width": 1400, "height": 900}, device_scale_factor=1.5)
    pg.goto(URL)
    pg.get_by_text("EEG Microstate Analyser").first.wait_for(timeout=60000)
    pg.wait_for_timeout(2000)
    pg.screenshot(path=str(OUT / "ui_home.png", ))

    # pick a child and analyse
    if CHILD:
        pg.locator("[data-testid='stSelectbox']").first.click()
        pg.keyboard.type(CHILD)
        pg.keyboard.press("Enter")
    pg.get_by_role("button", name="Analyse recording").click()
    pg.get_by_text("What drove the prediction").wait_for(timeout=180000)
    pg.wait_for_timeout(4000)
    pg.set_viewport_size({"width": 1400, "height": 2300})     # Streamlit scrolls internally; full_page misses it
    pg.wait_for_timeout(2500)
    pg.screenshot(path=str(OUT / "ui_result.png"))

    pg.get_by_role("tab", name="Model performance").click()
    pg.wait_for_timeout(4000)
    pg.set_viewport_size({"width": 1400, "height": 1500})
    pg.wait_for_timeout(2000)
    pg.screenshot(path=str(OUT / "ui_performance.png"))

    pg.get_by_role("tab", name="Method").click()
    pg.set_viewport_size({"width": 1400, "height": 900})
    pg.wait_for_timeout(4000)
    pg.screenshot(path=str(OUT / "ui_method.png"))
    b.close()
print("saved to", OUT)
