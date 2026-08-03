import os
import time
import timeit
import glob
from bs4 import BeautifulSoup
from app import create_app

def find_test_image(crop):
    crop_lower = crop.lower()
    
    test_folders = glob.glob(f"image data/test/{crop_lower}/*")
    if not test_folders and crop_lower == "orange":
         test_folders = glob.glob(f"image data/test/citrus/*")
         
    # Filter out healthy! We want to test RAG
    test_folders = [f for f in test_folders if 'healthy' not in f.lower()]
         
    if test_folders:
        for folder in test_folders:
            images = glob.glob(f"{folder}/*.jpg") + glob.glob(f"{folder}/*.JPG")
            if images: return images[0]
            
    crop_prefix = crop.replace(" ", "")
    if crop == "Orange": crop_prefix = "Citrus"
    elif crop == "Cassava": crop_prefix = "Cassava"
        
    folders = [f for f in os.listdir('dataset/train') if f.startswith(crop_prefix) and 'Healthy' not in f]
    if folders:
        folder = folders[0]
        images = glob.glob(f"dataset/train/{folder}/*.jpg") + glob.glob(f"dataset/train/{folder}/*.JPG")
        if images: return images[0]
        
    return None

def test_all():
    app = create_app()
    app.config['TESTING'] = True
    client = app.test_client()
    
    crops = [
        "Apple", "Bell Pepper", "Cassava", "Cherry", "Corn", 
        "Grape", "Orange", "Peach", "Potato", "Rice", 
        "Squash", "Strawberry", "Tomato"
    ]
    
    results = []
    
    for crop in crops:
        print(f"\n{'='*50}\nTESTING: {crop}\n{'='*50}")
        img_path = find_test_image(crop)
        if not img_path:
            print(f"Could not find test image for {crop}")
            continue
            
        print(f"Image: {img_path}")
        
        start_time = timeit.default_timer()
        with open(img_path, 'rb') as img:
            response = client.post('/diagnose', data={'image': img})
        end_time = timeit.default_timer()
        
        total_latency = end_time - start_time
        print(f"Total Request Time: {total_latency:.2f}s")
        
        html = response.get_data(as_text=True)
        soup = BeautifulSoup(html, 'html.parser')
        
        prediction = "Unknown"
        confidence = "Unknown"
        
        # In result.html, they might be in a different element, let's just parse the HTML
        if 'Disease:</strong>' in html:
            prediction = html.split('Disease:</strong>')[1].split('<')[0].strip()
        if 'Confidence:</strong>' in html:
            confidence = html.split('Confidence:</strong>')[1].split('<')[0].strip()
        
        citations = soup.find_all('div', class_='citation-item')
        num_citations = len(citations)
        orgs = set()
        for cit in citations:
            # We can also check inner text of citation item
            text = cit.get_text()
            if '-' in text:
                # The format is typically Organization - Title
                org = text.split('-')[0].strip()
                if org: orgs.add(org)
                
        rec_div = soup.find('div', class_='recommendation-content')
        has_recommendation = bool(rec_div and len(rec_div.get_text().strip()) > 50)
        is_graceful = "I was unable to find specific authoritative evidence" in (rec_div.get_text() if rec_div else "") or num_citations == 0
        
        print(f"Prediction: {prediction}")
        print(f"Confidence: {confidence}")
        print(f"Orgs: {orgs}")
        print(f"Citations: {num_citations}")
        print(f"Has Rec: {has_recommendation}, Graceful: {is_graceful}")
        
        results.append({
            "crop": crop,
            "prediction": prediction,
            "latency": total_latency,
            "confidence": confidence,
            "orgs": list(orgs),
            "citations": num_citations,
            "graceful": is_graceful
        })
        
        time.sleep(2)
        
    print("\n" + "="*50)
    print("FINAL RESULTS")
    print("="*50)
    for r in results:
        print(f"{r['crop']:12s} | Pred: {r['prediction'][:15]:15s} | {r['latency']:.2f}s | Citations: {r['citations']} | Orgs: {r['orgs']} | Graceful: {r['graceful']}")
        
if __name__ == '__main__':
    test_all()
