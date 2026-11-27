from pathlib import Path

from playwright.sync_api import sync_playwright


ROOT = Path(__file__).resolve().parent
SCREENSHOT = ROOT / "screenshots" / "validation_results_vqc16.png"
CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"

with sync_playwright() as playwright:
    browser = playwright.chromium.launch(headless=True, executable_path=CHROME)
    page = browser.new_page(viewport={"width": 1440, "height": 1000}, device_scale_factor=1)
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.goto("http://127.0.0.1:8765/#validation", wait_until="domcontentloaded")
    row = page.locator("#comparison-body tr").filter(has_text="Qiskit VQC-16")
    row.wait_for()
    rendered = row.inner_text()
    expected = ("61.3%", "49.5%", "77.5%", "60.4%", "71.6%", "51.3%")
    assert all(value in rendered for value in expected), rendered
    assert not errors, errors
    page.locator("#validation").screenshot(path=str(SCREENSHOT))
    print(rendered)
    print(f"Screenshot: {SCREENSHOT}")
    browser.close()
