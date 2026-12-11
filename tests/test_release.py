"""Smoke-test RC website using Playwright and installed Chromium. No remote calls."""
from pathlib import Path
import json, math, re, os
from playwright.sync_api import sync_playwright
root=Path(__file__).resolve().parents[1]
site=root/'site'
data=json.loads((site/'results.json').read_text())
assert len(data['history'])==5
assert round(data['budget']['20'][2]['precision'],3)==38.281
assert round(data['history'][3]['overlap'],2)==94.78
html=(site/'demo.html').read_text()
cases=json.loads(re.search(r'<script id="case-data" type="application/json">(.*?)</script>',html,re.S).group(1))
assert len(cases)==4 and sum(len(c['readers']) for c in cases)==10
errors=[]
def top(rows,field,k):return set(x['id'] for x in sorted(rows,key=lambda r:(-r[field],r['id']))[:k])
with sync_playwright() as p:
 options = {'executable_path': os.environ['CHROMIUM_PATH']} if os.environ.get('CHROMIUM_PATH') else {}
 browser=p.chromium.launch(**options)
 page=browser.new_page(viewport={'width':1440,'height':1000})
 page.on('pageerror',lambda err:errors.append(str(err)))
 page.goto((site/'index.html').as_uri())
 for b in ['10','20','30']:
  page.locator('[data-budget="'+b+'"]').click()
  assert page.locator('.barrow').count()==3
  for i,r in enumerate(data['budget'][b]):
   assert page.locator('.barlabel strong').nth(i).inner_text()==f"{r['precision']:.2f}%"
  assert page.locator('#delta').inner_text()==f"+{data['budget'][b][2]['delta']:.2f} pp"
 assert page.locator('#history tr').count()==5
 page.locator('[data-budget="20"]').click()
 page.screenshot(path='/tmp/adaptive_v3_home.png',full_page=True)
 page.locator('.primary').click()
 assert 'demo.html' in page.url
 count=0
 for ci,c in enumerate(cases):
  page.locator('#case').select_option(index=ci)
  assert page.locator('#reader option').count()==len(c['readers'])
  for ri,rr in enumerate(c['readers']):
   page.locator('#reader').select_option(index=ri)
   rows=rr['rows']
   for b in [10,20,30]:
    page.locator('#budget').select_option(str(b))
    k=math.ceil(len(rows)*b/100)
    truth=top(rows,'observed',k)
    assert page.locator('#observed .reference').count()==k
    for elem,field in [('baseline','bits'),('optimized','predicted')]:
     selected=top(rows,field,k)
     assert page.locator('#'+elem+' .hit').count()==len(truth & selected)
     assert page.locator('#'+elem+' .false').count()==len(selected-truth)
     assert page.locator('#'+elem+' .word').count()==len(rows)
    count+=1
 page.locator('#optimized .word').first.click()
 assert 'ms' in page.locator('#detail').inner_text()
 page.locator('#projection').click()
 assert page.locator('body').evaluate('(x)=>x.classList.contains("projection")')
 page.locator('#projection').click()
 page.locator('#case').select_option(index=0)
 page.locator('#reader').select_option(index=0)
 page.locator('#budget').select_option('20')
 page.screenshot(path='/tmp/adaptive_v3_demo.png',full_page=True)
 page.set_viewport_size({'width':390,'height':844})
 page.goto((site/'index.html').as_uri())
 assert page.evaluate('document.documentElement.scrollWidth <= innerWidth+1')
 page.screenshot(path='/tmp/adaptive_v3_mobile.png',full_page=True)
 page.locator('.primary').click()
 assert page.evaluate('document.documentElement.scrollWidth <= innerWidth+1')
 browser.close()
assert not errors,errors
print(f'PASS: 3 aggregate budgets, 5 history model rows, {count} frozen case/reader/budget combinations, word detail, projection, navigation, desktop/mobile, 0 browser JS errors.')
