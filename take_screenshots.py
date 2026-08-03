from playwright.sync_api import sync_playwright
import time
import os
import glob

def take_screenshots():
    # Get any image from the dataset for testing upload
    test_image = glob.glob('dataset/train/*/*.jpg')
    if not test_image:
        test_image = glob.glob('dataset/train/*/*.png')
        if not test_image:
            print("No test image found in dataset/train/")
            return
            
    test_image_path = os.path.abspath(test_image[0])
    
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        
        # 1. Home Page
        print("Taking screenshot of Home Page...")
        page.goto('http://127.0.0.1:5002/')
        time.sleep(2) # wait for animations
        page.screenshot(path='/Users/avaneeshhh/.gemini/antigravity/brain/85970f02-ae7e-4fa3-89ca-3db1475db0e4/home_page.png', full_page=True)
        
        # 2. Diagnose Page
        print("Taking screenshot of Diagnose Page...")
        page.goto('http://127.0.0.1:5002/diagnose')
        time.sleep(1)
        page.screenshot(path='/Users/avaneeshhh/.gemini/antigravity/brain/85970f02-ae7e-4fa3-89ca-3db1475db0e4/diagnose_page.png', full_page=True)

        # 3. Result Page (Requires upload)
        print("Taking screenshot of Result Page...")
        page.goto('http://127.0.0.1:5002/diagnose')
        page.set_input_files('input[type="file"]', test_image_path)
        page.click('button[type="submit"]')
        page.wait_for_selector('h1:has-text("Diagnostic Report")', timeout=60000)
        time.sleep(2)
        page.screenshot(path='/Users/avaneeshhh/.gemini/antigravity/brain/85970f02-ae7e-4fa3-89ca-3db1475db0e4/result_page.png', full_page=True)
        
        # 4. History Page
        print("Taking screenshot of History Page...")
        page.goto('http://127.0.0.1:5002/history')
        time.sleep(1)
        page.screenshot(path='/Users/avaneeshhh/.gemini/antigravity/brain/85970f02-ae7e-4fa3-89ca-3db1475db0e4/history_page.png', full_page=True)
        
        # 5. Dashboard Page
        print("Taking screenshot of Dashboard Page...")
        page.goto('http://127.0.0.1:5002/dashboard')
        time.sleep(2) # Wait for ChartJS to render
        page.screenshot(path='/Users/avaneeshhh/.gemini/antigravity/brain/85970f02-ae7e-4fa3-89ca-3db1475db0e4/dashboard_page.png', full_page=True)
        
        browser.close()
        print("All screenshots taken successfully!")

if __name__ == "__main__":
    take_screenshots()
