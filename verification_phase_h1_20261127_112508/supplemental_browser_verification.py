import asyncio, json
from pathlib import Path
from playwright.async_api import async_playwright
P=Path('verification_phase_h1_20261127_112508/screenshots')
async def main():
 async with async_playwright() as p:
  b=await p.chromium.launch(headless=True,executable_path=r'C:\Program Files\Google\Chrome\Application\chrome.exe')
  page=await b.new_page(viewport={'width':1440,'height':1000});page.set_default_timeout(60000)
  page.on('pageerror',lambda e:print('PAGEERROR',e,flush=True))
  await page.goto('http://127.0.0.1:8000',wait_until='domcontentloaded'); print('goto',flush=True)
  await page.wait_for_function("document.querySelector('#patient')&&!document.querySelector('#patient').disabled"); print('patients',flush=True)
  await page.locator('#model').select_option('qiskit_vqc_16')
  async with page.expect_response(lambda r:'/api/analyze/BraTS-GLI-00003-000/qiskit_vqc_16' in r.url,timeout=120000) as ri:
   await page.locator('#analyze').click()
  res=await ri.value; print('analyze',res.status,flush=True); data=await res.json(); print('n',len(data['detections']),flush=True)
  await page.locator('#slice').evaluate('(e,v)=>{e.value=String(v);e.dispatchEvent(new Event("input",{bubbles:true}));}',79);print('setslice',await page.locator('#slice').input_value(),flush=True)
  await page.wait_for_function("document.querySelector('#seg-content').hidden===false",timeout=60000);print('segvisible',flush=True)
  await page.wait_for_function("[...document.querySelectorAll('#seg-content img')].every(x=>x.complete&&x.naturalWidth>0)",timeout=60000);print('imagesloaded',await page.locator('#seg-content img').evaluate_all('(xs)=>xs.map(x=>({alt:x.alt,w:x.naturalWidth,h:x.naturalHeight,src:x.src}))'),flush=True)
  await page.locator('.segmentation-card').screenshot(path=str(P/'09_unet_gt_positive_slice79.png'));print('shot',flush=True)
  m=await b.new_page(viewport={'width':390,'height':844});m.set_default_timeout(60000)
  await m.goto('http://127.0.0.1:8000',wait_until='domcontentloaded');await m.wait_for_function("document.querySelector('#patient')&&!document.querySelector('#patient').disabled")
  dims=await m.evaluate('({innerWidth,innerHeight,documentWidth:document.documentElement.scrollWidth,bodyWidth:document.body.scrollWidth})');print('mobile',dims,flush=True)
  await m.screenshot(path=str(P/'10_mobile_dashboard_390x844.png'),full_page=True);print('mobile shot',flush=True)
  await b.close()
asyncio.run(main())
