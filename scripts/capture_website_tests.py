import asyncio
from pathlib import Path
from playwright.async_api import async_playwright

async def run():
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        page = await browser.new_page(viewport={"width": 1280, "height": 720})
        
        # Open page
        await page.goto("http://127.0.0.1:8000")
        await page.wait_for_selector("#canvas-container svg")
        
        # Set Speed slider to max (10) for instant drawing
        await page.evaluate("() => { const s = document.getElementById('speed-slider'); s.value = '10'; s.dispatchEvent(new Event('input')); }")
        
        # Test 1: Helllo World! (Default)
        await page.screenshot(path="outputs/web_test_helllo_world.png")
        print("Captured outputs/web_test_helllo_world.png")
        
        # Test 2: hello world HHHHHHHHH
        input_elem = await page.query_selector("#text-input")
        await input_elem.fill("hello world HHHHHHHHH")
        write_btn = await page.query_selector("#write-btn")
        await write_btn.click()
        # Wait until write button is re-enabled
        await page.wait_for_function("() => !document.getElementById('write-btn').disabled")
        await page.wait_for_timeout(300)
        await page.screenshot(path="outputs/web_test_hhhhh.png")
        print("Captured outputs/web_test_hhhhh.png")
        
        # Test 3: // // /
        await input_elem.fill("// // /")
        await write_btn.click()
        await page.wait_for_function("() => !document.getElementById('write-btn').disabled")
        await page.wait_for_timeout(300)
        await page.screenshot(path="outputs/web_test_slashes.png")
        print("Captured outputs/web_test_slashes.png")
        
        await browser.close()

if __name__ == "__main__":
    asyncio.run(run())
