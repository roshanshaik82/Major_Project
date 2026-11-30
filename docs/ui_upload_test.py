"""Browser test of the upload path: uploads outside files through the real UI and saves screenshots.

Needs the UI on 127.0.0.1:8501 and data/outside/ from scripts/09_test_uploads.py.
"""
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
DATA, OUT = ROOT / "data" / "outside", ROOT / "reports" / "figures" / "ui"
CASES = [  # (files, mains option, expected text, screenshot)
    ([DATA / "sheffield_10Abby_Resting.set", DATA / "sheffield_10Abby_Resting.fdt"], "50 Hz",
     "What drove the prediction", "ui_upload_ok.png"),
    ([DATA / "eegbci_S001_eyes_open.edf"], "60 Hz", "was not analysed", "ui_upload_rejected.png"),
    ([DATA / "sheffield_23Abby_Resting.set"], "50 Hz", "upload both together", "ui_upload_missing_fdt.png"),
]

with sync_playwright() as p:
    b = p.chromium.launch(executable_path="/usr/bin/google-chrome", headless=True)
    for files, mains, expect, shot in CASES:
        pg = b.new_page(viewport={"width": 1400, "height": 1700}, device_scale_factor=1.5)
        pg.goto("http://127.0.0.1:8501")
        pg.get_by_text("EEG Microstate Analyser").first.wait_for(timeout=60000)
        pg.get_by_text("Upload a file", exact=True).click()
        pg.locator("input[type='file']").set_input_files([str(f) for f in files])
        pg.get_by_text(mains, exact=False).first.click()
        pg.wait_for_timeout(1500)
        pg.get_by_role("button", name="Clean and analyse").click()
        pg.get_by_text(expect, exact=False).first.wait_for(timeout=300000)
        pg.wait_for_timeout(3000)
        pg.screenshot(path=str(OUT / shot))
        print("PASS", [f.name for f in files], "->", expect)
        pg.close()
    b.close()
