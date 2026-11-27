import asyncio
from pathlib import Path
from playwright.async_api import async_playwright
async def main():
 async with async_playwright() as p:
  b=await p.chromium.launch(headless=True,executable_path=r'C:\Program Files\Google\Chrome\Application\chrome.exe')
  page=await b.new_page(viewport={'width':1440,'height':1000})
  await page.goto('http://127.0.0.1:8000',wait_until='networkidle')
  await page.wait_for_function("document.querySelector('#patient') && !document.querySelector('#patient').disabled")
  await page.wait_for_function("document.querySelector('#mri-image').complete && document.querySelector('#mri-image').naturalWidth>0")
  text=await page.locator('#status').inner_text()
  assert 'No-Tumor Slice Example' in text,text
  assert await page.locator('#slice').input_value()=='0'
  out=Path('verification_phase_h1_20261127_112508/screenshots/08_no_tumor_slice_example_initial.png')
  await page.screenshot(path=str(out),full_page=True)
  print({'status':text,'patient':await page.locator('#patient').input_value(),'slice_index_zero_based':await page.locator('#slice').input_value(),'screenshot':str(out)})
  await b.close()
asyncio.run(main())
