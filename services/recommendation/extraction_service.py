import requests
from bs4 import BeautifulSoup
import re
from services.recommendation.config import NETWORK_TIMEOUT
import urllib3

# Disable insecure request warnings for legacy environments
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

def extract_content(url: str) -> dict:
    """
    Downloads HTML and uses heuristic boilerplate removal to extract main text.
    Does not depend on the specific HTML layout of the agricultural domain.
    """
    headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}
    
    try:
        r = requests.get(url, headers=headers, timeout=NETWORK_TIMEOUT, verify=False)
        if r.status_code != 200:
            return None
            
        soup = BeautifulSoup(r.text, 'html.parser')
        
        # Extract title
        title = "Agricultural Resource"
        if soup.title and soup.title.string:
            title = soup.title.string.strip()
            
        # Remove boilerplate elements
        for element in soup(["nav", "footer", "header", "aside", "script", "style", "meta", "noscript"]):
            element.decompose()
            
        # Remove elements with class names typical of ads/menus
        for element in soup.find_all(class_=re.compile(r'(menu|nav|footer|header|sidebar|ad|banner|cookie)', re.I)):
            element.decompose()
            
        # Extract text from remaining paragraphs
        paragraphs = soup.find_all('p')
        text_content = " ".join([p.get_text(separator=' ', strip=True) for p in paragraphs if len(p.get_text(strip=True)) > 20])
        
        # If paragraphs are sparse, just extract body text
        if len(text_content) < 200 and soup.body:
            text_content = soup.body.get_text(separator=' ', strip=True)
            
        # Clean up whitespace
        text_content = re.sub(r'\s+', ' ', text_content).strip()
        
        if len(text_content) > 100:
            return {
                "title": title,
                "text": text_content,
                "url": url
            }
            
    except Exception as e:
        print(f"[Extractor Error] Failed to extract {url}: {str(e)}")
        
    return None
