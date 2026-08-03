import asyncio
from playwright.async_api import async_playwright
import os

async def main():
    async with async_playwright() as p:
        browser = await p.chromium.launch()
        page = await browser.new_page(viewport={"width": 1280, "height": 800})
        
        # Ensure dark mode is set
        await page.goto("http://127.0.0.1:5001/")
        await page.evaluate("document.documentElement.setAttribute('data-bs-theme', 'dark')")
        
        # Capture Diagnose Page
        await page.goto("http://127.0.0.1:5001/diagnose")
        await asyncio.sleep(1) # let animations finish
        await page.screenshot(path="static/img/diagnose_page.png")
        
        # Capture History Page
        await page.goto("http://127.0.0.1:5001/history")
        await asyncio.sleep(1)
        await page.screenshot(path="static/img/history_page.png")
        
        # Capture Dashboard Page
        await page.goto("http://127.0.0.1:5001/dashboard")
        await asyncio.sleep(1)
        await page.screenshot(path="static/img/dashboard_page.png")
        
        # Capture Result Page by uploading an image
        await page.goto("http://127.0.0.1:5001/diagnose")
        await asyncio.sleep(1)
        
        try:
            # Check if herooooooo.png exists in root
            test_img = "herooooooo.png"
            if os.path.exists(test_img):
                # We assume the file input has id="fileInput"
                await page.evaluate("document.getElementById('fileInput').classList.remove('d-none')")
                await page.locator("#fileInput").set_input_files(test_img)
                await page.click("button[type='submit']")
                
                # Wait for navigation to /result
                await page.wait_for_url("**/result**", timeout=15000)
                await asyncio.sleep(2) # let images load
                await page.screenshot(path="static/img/result_page.png", full_page=True)
            else:
                print("test image not found, skipping result page capture.")
        except Exception as e:
            print(f"Could not capture result page automatically: {e}")
            # Fallback
            await page.goto("http://127.0.0.1:5001/history")
            await page.screenshot(path="static/img/result_page.png")

        # Finally take the homepage full page
        await page.goto("http://127.0.0.1:5001/")
        await asyncio.sleep(1)
        await page.screenshot(path="static/img/home_page.png", full_page=True)
        # Also save to brain for the walkthrough
        await page.screenshot(path="/Users/avaneeshhh/.gemini/antigravity/brain/85970f02-ae7e-4fa3-89ca-3db1475db0e4/homepage_v3.png", full_page=True)

        await browser.close()

asyncio.run(main())
