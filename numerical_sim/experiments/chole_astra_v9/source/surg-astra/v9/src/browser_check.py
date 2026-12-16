"""Exercise the exported inspection controls in Chromium."""
from common import *
from playwright.sync_api import sync_playwright

def main():
    errors=[]
    with sync_playwright() as p:
        browser=p.chromium.launch(executable_path='/usr/bin/google-chrome',args=['--no-sandbox'])
        page=browser.new_page(viewport=dict(width=1440,height=1000))
        page.on('pageerror',lambda e:errors.append(str(e)))
        page.goto((HOME/'Inspect.html').as_uri(),wait_until='load',timeout=120000)
        page.wait_for_function("document.querySelector('#slice').width>300")
        assert page.locator('#parts input').count()==7
        page.locator('#links').check();page.locator('#tets').check();page.locator('#wire').check()
        page.locator('#plane').fill('122');page.locator('#plane').dispatch_event('input')
        for axis in ('0','1','2'):
            page.select_option('#axis',axis)
            page.wait_for_function("document.querySelector('#caption').textContent.includes('Actual label samples')")
        page.locator('#tets').uncheck();page.locator('#wire').uncheck()
        page.locator('#p0').uncheck();page.locator('#p5').check();page.locator('#p6').check()
        page.locator('#wide').click();page.locator('#neck').click()
        page.screenshot(path=str(HOME/'browser-desktop.png'),full_page=True)
        assert page.evaluate('Array.from(document.images).every(x=>x.naturalWidth>0)')
        page.set_viewport_size(dict(width=390,height=844))
        page.screenshot(path=str(HOME/'browser-mobile.png'),full_page=True)
        assert page.evaluate('document.body.scrollWidth')<=390
        browser.close()
    save_json(HOME/'browser.json',dict(passed=not errors,errors=errors,controls='seven tissues, attachments, tet section, wire, three voxel axes, whole organs, focus',case=CASE,inspect_sha256=sha(HOME/'Inspect.html'),scene_sha256=sha(HOME/'scene.js'),case_yaml_sha256=sha(SCENE),bundle_manifest_sha256=sha(OUT/'bundle-manifest.json')))
    assert not errors,errors
if __name__=='__main__':main()
