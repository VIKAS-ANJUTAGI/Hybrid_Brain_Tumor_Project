import asyncio
import json
from pathlib import Path

from playwright.async_api import async_playwright

ROOT = Path(__file__).resolve().parent
SHOTS = ROOT / "screenshots"
SHOTS.mkdir(exist_ok=True)
BASE = "http://127.0.0.1:8000"
CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"


async def main():
    report = {"browser": CHROME, "viewport": {"width": 1440, "height": 1000}, "checks": {}, "screenshots": {}}
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True, executable_path=CHROME)
        page = await browser.new_page(viewport={"width": 1440, "height": 1000}, device_scale_factor=1)
        page.set_default_timeout(900000)
        errors = []
        api_responses = []
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        page.on("response", lambda r: api_responses.append({"url": r.url, "status": r.status}) if "/api/" in r.url else None)
        await page.goto(BASE, wait_until="networkidle", timeout=120000)
        await page.wait_for_function("document.querySelector('#patient') && !document.querySelector('#patient').disabled")
        await page.wait_for_function("document.querySelector('#mri-image').complete && document.querySelector('#mri-image').naturalWidth > 0")
        await page.wait_for_function("document.querySelector('#enhanced-image').complete && document.querySelector('#enhanced-image').naturalWidth > 0")
        patient = await page.locator("#patient").input_value()
        status = await page.locator("#status").inner_text()
        assert "No-Tumor Slice Example" in status
        assert patient == "BraTS-GLI-00003-000" and await page.locator("#slice").input_value() == "0"
        report["checks"]["dashboard_start_and_no_tumor_example"] = {"status": "VERIFIED", "label": status, "patient": patient, "slice_index_zero_based": 0}
        await page.screenshot(path=str(SHOTS / "01_dashboard_desktop.png"), full_page=True)
        report["screenshots"]["dashboard"] = "screenshots/01_dashboard_desktop.png"

        image_pair = await page.evaluate("""async () => {
          const xs = [...document.querySelectorAll('#mri-image,#enhanced-image')];
          const bytes = await Promise.all(xs.map(async x => [...new Uint8Array(await (await fetch(x.src)).arrayBuffer())]));
          return {urls: xs.map(x => x.src), widths: xs.map(x => x.naturalWidth), different: bytes[0].length !== bytes[1].length || bytes[0].some((v,i) => v !== bytes[1][i])};
        }""")
        assert image_pair["different"] and all(w > 0 for w in image_pair["widths"])
        await page.locator(".viewer-card").screenshot(path=str(SHOTS / "02_original_enhanced_mri.png"))
        report["checks"]["original_and_enhanced_mri"] = {"status": "VERIFIED", **image_pair}
        report["screenshots"]["original_enhanced_mri"] = "screenshots/02_original_enhanced_mri.png"

        patient_options = await page.locator("#patient option").evaluate_all("xs => xs.map(x => x.value)")
        if len(patient_options) > 1:
            await page.locator("#patient").select_option(patient_options[1])
            await page.wait_for_function("document.querySelector('#mri-image').complete && document.querySelector('#mri-image').naturalWidth > 0")
            await page.locator("#patient").select_option(patient)
            await page.wait_for_function("document.querySelector('#mri-image').complete && document.querySelector('#mri-image').naturalWidth > 0")
        report["checks"]["patient_navigation"] = {"status": "VERIFIED", "options": patient_options, "selected_after_roundtrip": await page.locator("#patient").input_value()}

        # Saved held-out metrics and the scientific disclosure must agree with the visible page.
        final_data = await (await page.request.get(BASE + "/api/final-test-results")).json()
        await page.wait_for_function("document.querySelector('#final-comparison-body tr td')?.textContent.includes('Logistic Regression')")
        final_text = await page.locator("#final-comparison-body").inner_text()
        quantum_text = await page.locator("#qubit-comparison-body").inner_text()
        assert "Qiskit VQC-16" in final_text and "Qiskit VQC-16" in quantum_text
        qiskit_row = await page.locator("#final-comparison-body tr").filter(has_text="Qiskit VQC-16").inner_text()
        expected_display = [f"{100 * final_data['models']['qiskit_vqc_16'][key]:.2f}%" for key in ("accuracy", "precision", "recall", "specificity", "f1", "roc_auc")]
        assert all(value in qiskit_row for value in expected_display), (qiskit_row, expected_display)
        model_option = await page.locator("#model option[value='qiskit_vqc_16']").inner_text()
        assert "Trained and Evaluated" in model_option and "Experimental" in model_option
        assert "465 slices" in await page.locator("#test-cohort").inner_text()
        disclosure = await page.locator(".disclosure").inner_text()
        for phrase in ("Training budgets were unequal", "do not establish quantum advantage", "experimental research prototype"):
            assert phrase in disclosure
        qmetric = final_data["models"]["qiskit_vqc_16"]
        assert qmetric["accuracy"] is not None and qmetric["precision"] is not None
        report["checks"]["saved_metrics_and_disclosure"] = {"status": "VERIFIED", "qiskit_metrics": qmetric, "displayed_qiskit_row": qiskit_row, "qiskit_status": model_option, "cohort": await page.locator("#test-cohort").inner_text(), "disclosure": disclosure}

        await page.locator("#model").select_option("qiskit_vqc_16")
        async with page.expect_response(lambda r: "/api/analyze/BraTS-GLI-00003-000/qiskit_vqc_16" in r.url, timeout=900000) as info:
            await page.locator("#analyze").click()
        response = await info.value
        assert response.status == 200
        result = await response.json()
        assert result["prediction_source"]["kind"] == "live_inference" and result["prediction_source"]["engine"] == "Qiskit"
        await page.wait_for_function("document.querySelector('#selected-model').textContent.includes('Qiskit VQC-16') && document.querySelector('#probability').textContent !== '—'")
        await page.screenshot(path=str(SHOTS / "03_qiskit_live_metrics_desktop.png"), full_page=True)
        report["screenshots"]["qiskit_live_metrics"] = "screenshots/03_qiskit_live_metrics_desktop.png"
        report["checks"]["qiskit_live_predictions"] = {"status": "VERIFIED", "source": result["prediction_source"], "slices": result["slice_count"], "positive": result["positive_slices"], "negative": result["negative_slices"], "slice_zero_probability": result["detections"][0]["probability"]}

        positive = next(d["slice_index"] for d in result["detections"] if d["prediction"] == 1)
        await page.locator("#slice").evaluate("(e,v) => { e.value=String(v); e.dispatchEvent(new Event('input',{bubbles:true})); e.dispatchEvent(new Event('change',{bubbles:true})); }", positive)
        await page.wait_for_function("document.querySelector('#seg-content').hidden === false")
        await page.wait_for_function("[...document.querySelectorAll('#seg-content img')].every(x => x.complete && x.naturalWidth > 0)")
        # The ground-truth mask endpoint returns the selected slice's mask, rendered in the mask panel.
        ground = await page.locator("#ground-image").evaluate("x => ({src:x.src,width:x.naturalWidth,height:x.naturalHeight,complete:x.complete})")
        assert ground["complete"] and ground["width"] > 0 and "/ground_truth_mask" in ground["src"]
        await page.locator(".segmentation-card").screenshot(path=str(SHOTS / "04_unet_and_ground_truth.png"))
        report["screenshots"]["unet_ground_truth"] = "screenshots/04_unet_and_ground_truth.png"
        report["checks"]["unet_and_ground_truth_rendering"] = {"status": "VERIFIED", "slice_index_zero_based": positive, "segmentation_status": await page.locator("#seg-status").inner_text(), "ground_truth_image": ground, "prediction_status": await page.locator("#mask-state").inner_text()}
        await page.locator(".detection-card").screenshot(path=str(SHOTS / "05_live_slice_prediction.png"))
        report["screenshots"]["live_prediction"] = "screenshots/05_live_slice_prediction.png"

        await page.locator("#next").click()
        next_i = int(await page.locator("#slice").input_value())
        await page.wait_for_function("document.querySelector('#mri-image').complete && document.querySelector('#mri-image').naturalWidth > 0")
        assert next_i == positive + 1 and f"/{next_i}?" in await page.locator("#mri-image").get_attribute("src")
        report["checks"]["slice_navigation"] = {"status": "VERIFIED", "from": positive, "to": next_i}
        await page.locator("#status").scroll_into_view_if_needed()
        await page.screenshot(path=str(SHOTS / "06_no_tumor_slice_example.png"), full_page=True)
        report["screenshots"]["no_tumor_example"] = "screenshots/06_no_tumor_slice_example.png"
        report["checks"]["browser_javascript_errors"] = {"status": "VERIFIED" if not errors else "FAILED", "errors": errors}
        assert not errors, errors
        report["api_responses"] = api_responses
        (ROOT / "desktop_verification.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
        await browser.close()


asyncio.run(main())
