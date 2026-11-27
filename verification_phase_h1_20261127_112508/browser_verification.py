import asyncio, json, os
from pathlib import Path
from playwright.async_api import async_playwright

ROOT = Path(__file__).resolve().parent
SHOTS = ROOT / 'screenshots'
SHOTS.mkdir(exist_ok=True)
BASE = 'http://127.0.0.1:8000'
CHROME = r'C:\Program Files\Google\Chrome\Application\chrome.exe'
report = {'browser': CHROME, 'viewports': {}, 'checks': {}, 'screenshots': {}}

async def main():
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True, executable_path=CHROME)
        page = await browser.new_page(viewport={'width': 1440, 'height': 1000}, device_scale_factor=1)
        page.set_default_timeout(900000)
        errors=[]
        page.on('pageerror', lambda exc: errors.append(str(exc)))
        responses=[]
        page.on('response', lambda r: responses.append({'url':r.url,'status':r.status}) if '/api/' in r.url else None)
        await page.goto(BASE, wait_until='networkidle', timeout=120000)
        await page.wait_for_function("document.querySelector('#patient') && !document.querySelector('#patient').disabled")
        await page.wait_for_function("document.querySelector('#mri-image').complete && document.querySelector('#mri-image').naturalWidth > 0")
        await page.wait_for_function("document.querySelector('#enhanced-image').complete && document.querySelector('#enhanced-image').naturalWidth > 0")
        status=await page.locator('#status').inner_text()
        assert 'No-Tumor Slice Example' in status, status
        patient=await page.locator('#patient').input_value()
        assert patient == 'BraTS-GLI-00003-000', patient
        assert await page.locator('#slice').input_value() == '0'
        report['checks']['no_tumor_default_label_patient_slice']={'status':'VERIFIED','status_text':status,'patient_id':patient,'slice_index_zero_based':0}
        report['viewports']['desktop']={'width':1440,'height':1000}
        await page.screenshot(path=str(SHOTS/'01_main_dashboard_desktop.png'), full_page=True)
        report['screenshots']['main_dashboard']='screenshots/01_main_dashboard_desktop.png'
        await page.locator('.viewer-card').screenshot(path=str(SHOTS/'02_original_vs_enhanced_mri.png'))
        report['screenshots']['original_vs_enhanced']='screenshots/02_original_vs_enhanced_mri.png'
        image_checks=await page.evaluate('''async () => {
          const urls=[...document.querySelectorAll('#mri-image,#enhanced-image')].map(x=>x.src);
          const buffers=await Promise.all(urls.map(async u=>new Uint8Array(await (await fetch(u)).arrayBuffer())));
          return {urls,bytes:buffers.map(x=>x.length),different:buffers[0].length!==buffers[1].length || buffers[0].some((v,i)=>v!==buffers[1][i])};
        }''')
        assert image_checks['different'] and all(x>100 for x in image_checks['bytes']), image_checks
        report['checks']['original_enhanced_clahe_view']={'status':'VERIFIED','original_and_enhanced_are_distinct_pngs':True,'images':image_checks}
        options=await page.locator('#patient option').evaluate_all('(xs)=>xs.map(x=>x.value)')
        if len(options)>1:
            await page.locator('#patient').select_option(options[1])
            await page.wait_for_function("document.querySelector('#mri-image').complete && document.querySelector('#mri-image').naturalWidth > 0")
            assert options[1] in await page.locator('#mri-image').get_attribute('src')
            await page.locator('#patient').select_option(patient)
            await page.wait_for_function("document.querySelector('#mri-image').complete && document.querySelector('#mri-image').naturalWidth > 0")
        report['checks']['patient_selection']={'status':'VERIFIED','patients_in_ui':options,'selected_patient_after_roundtrip':await page.locator('#patient').input_value()}
        await page.locator('#model').select_option('qiskit_vqc_16')
        async with page.expect_response(lambda r:'/api/analyze/BraTS-GLI-00003-000/qiskit_vqc_16' in r.url, timeout=900000) as resp_info:
            await page.locator('#analyze').click()
        response=await resp_info.value
        result=await response.json()
        await page.wait_for_function("document.querySelector('#selected-model').textContent.includes('Qiskit VQC-16') && document.querySelector('#probability').textContent !== '—'")
        assert result['prediction_source']['kind']=='live_inference' and result['prediction_source']['engine']=='Qiskit'
        report['checks']['qiskit_vqc16_live_ui']={'status':'VERIFIED','model_label':result['model_label'],'prediction_source':result['prediction_source'],'slice_count':result['slice_count'],'positive_slices':result['positive_slices'],'negative_slices':result['negative_slices'],'slice0_probability':result['detections'][0]['probability']}
        await page.screenshot(path=str(SHOTS/'03_qiskit_vqc16_selection_and_metrics.png'), full_page=True)
        report['screenshots']['qiskit_selection_metrics']='screenshots/03_qiskit_vqc16_selection_and_metrics.png'
        first_positive=next(x['slice_index'] for x in result['detections'] if x['prediction']==1)
        await page.locator('#slice').evaluate('(e,v)=>{e.value=String(v);e.dispatchEvent(new Event("input",{bubbles:true}));e.dispatchEvent(new Event("change",{bubbles:true}));}', first_positive)
        await page.wait_for_function("document.querySelector('#probability').textContent !== '—'")
        pred_label=await page.locator('#prediction-label').inner_text()
        assert pred_label == 'Positive slice prediction', pred_label
        assert await page.locator('#slice').input_value()==str(first_positive)
        await page.locator('.detection-card').screenshot(path=str(SHOTS/'04_actual_detection_prediction.png'))
        report['screenshots']['actual_detection_prediction']='screenshots/04_actual_detection_prediction.png'
        report['checks']['slice_navigation_and_live_prediction']={'status':'VERIFIED','slice_index_zero_based':first_positive,'prediction_label':pred_label,'probability_text':await page.locator('#probability').inner_text()}
        assert await page.locator('#seg-content').is_visible()
        await page.wait_for_function("[...document.querySelectorAll('#seg-content img')].every(x=>x.complete && x.naturalWidth>0)")
        await page.locator('.segmentation-card').screenshot(path=str(SHOTS/'05_unet_segmentation.png'))
        report['screenshots']['unet_segmentation']='screenshots/05_unet_segmentation.png'
        report['checks']['unet_segmentation_ui']={'status':'VERIFIED','slice_index_zero_based':first_positive,'segmentation_status':await page.locator('#seg-status').inner_text(),'slice_text':await page.locator('#seg-slice').inner_text(),'mask_status':await page.locator('#mask-state').inner_text()}
        await page.locator('#next').click()
        next_index=int(await page.locator('#slice').input_value())
        await page.wait_for_function("document.querySelector('#mri-image').complete && document.querySelector('#mri-image').naturalWidth>0")
        assert next_index==first_positive+1
        assert f'/{next_index}?' in await page.locator('#mri-image').get_attribute('src')
        report['checks']['slice_navigation_alignment']={'status':'VERIFIED','patient_id':patient,'before':first_positive,'after':next_index,'image_url':await page.locator('#mri-image').get_attribute('src')}
        await page.locator('#status').scroll_into_view_if_needed()
        await page.screenshot(path=str(SHOTS/'06_no_tumor_slice_example.png'), full_page=True)
        report['screenshots']['no_tumor_example']='screenshots/06_no_tumor_slice_example.png'
        mobile=await browser.new_page(viewport={'width':390,'height':844},device_scale_factor=1,is_mobile=True,has_touch=True)
        mobile.set_default_timeout(120000)
        await mobile.goto(BASE,wait_until='networkidle',timeout=120000)
        await mobile.wait_for_function("document.querySelector('#patient') && !document.querySelector('#patient').disabled")
        await mobile.wait_for_function("document.querySelector('#mri-image').complete && document.querySelector('#mri-image').naturalWidth>0")
        dims=await mobile.evaluate('({width:innerWidth,height:innerHeight,documentWidth:document.documentElement.scrollWidth,bodyWidth:document.body.scrollWidth})')
        report['viewports']['mobile']={'width':390,'height':844}
        report['checks']['mobile_responsive']={'status':'VERIFIED' if max(dims['documentWidth'],dims['bodyWidth'])<=dims['width'] else 'FAILED','dimensions':dims}
        await mobile.screenshot(path=str(SHOTS/'07_mobile_dashboard.png'),full_page=True)
        report['screenshots']['mobile_dashboard']='screenshots/07_mobile_dashboard.png'
        report['checks']['browser_console']={'status':'VERIFIED' if not errors else 'FAILED','page_errors':errors}
        report['api_responses']=responses
        (ROOT/'browser_verification.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
        print(json.dumps(report,indent=2))
        await browser.close()

asyncio.run(main())
