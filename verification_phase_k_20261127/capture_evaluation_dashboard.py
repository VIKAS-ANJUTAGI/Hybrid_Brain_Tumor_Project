import asyncio, json
from pathlib import Path
from playwright.async_api import async_playwright

ROOT = Path(__file__).resolve().parent
SHOTS = ROOT / 'screenshots'
BASE = 'http://127.0.0.1:8000'
CHROME = r'C:\Program Files\Google\Chrome\Application\chrome.exe'

async def main():
    report = {'viewport': {'width': 1440, 'height': 1000}, 'screenshots': {}, 'checks': {}}
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True, executable_path=CHROME)
        page = await browser.new_page(viewport={'width': 1440, 'height': 1000}, device_scale_factor=1)
        errors = []
        page.on('pageerror', lambda exc: errors.append(str(exc)))
        await page.goto(BASE, wait_until='domcontentloaded', timeout=120000); print('page loaded', flush=True)
        await page.wait_for_function("document.querySelector('#final-comparison-body tr td')?.textContent.includes('Logistic Regression')")
        await page.wait_for_function("document.querySelector('#qubit-comparison-body')?.innerText.includes('Qiskit VQC-16')")
        await page.wait_for_function("document.querySelector('#dice').textContent !== '—'")
        await page.wait_for_timeout(500)
        sections = [
            ('01_evaluation_overview_1440x1000.png', 'body'),
            ('02_held_out_model_comparison_1440x1000.png', '#held-out'),
            ('03_quantum_model_comparison_1440x1000.png', '#quantum'),
            ('04_unet_segmentation_evaluation_1440x1000.png', '#segmentation-metrics'),
            ('05_validation_and_scientific_disclosure_1440x1000.png', '#validation'),
        ]
        for filename, selector in sections:
            if selector == 'body':
                await page.evaluate('window.scrollTo(0, 0)')
            else:
                await page.locator(selector).evaluate('(el) => window.scrollTo(0, el.getBoundingClientRect().top + window.scrollY - 10)')
            await page.wait_for_timeout(250)
            path = SHOTS / filename
            await page.screenshot(path=str(path), full_page=False)
            report['screenshots'][filename] = str(path.resolve())
        report['checks'] = {
            'final_test_rows': await page.locator('#final-comparison-body tr').count(),
            'quantum_test_rows': await page.locator('#qubit-comparison-body tr').count(),
            'validation_rows': await page.locator('#comparison-body tr').count(),
            'final_cohort': await page.locator('#test-cohort').inner_text(),
            'segmentation_cohort': await page.locator('.validation-badge').first.inner_text(),
            'unet_dice': await page.locator('#dice').inner_text(),
            'unet_iou': await page.locator('#iou').inner_text(),
            'test_chart_groups': await page.locator('#test-chart .test-metric').count(),
            'quantum_chart_svg': await page.locator('#quantum-chart svg').count(),
            'disclosure_visible_text': await page.locator('#disclosure').inner_text(),
            'javascript_errors': errors,
        }
        assert report['checks']['final_test_rows'] == 6
        assert report['checks']['quantum_test_rows'] == 4
        assert report['checks']['test_chart_groups'] == 3
        assert report['checks']['quantum_chart_svg'] == 1
        assert not errors, errors
        (ROOT / 'browser_capture_report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
        print(json.dumps(report, indent=2))
        await browser.close()

asyncio.run(main())


