import requests
from typing import List
from services.recommendation.config import TRUSTED_DOMAINS, NETWORK_TIMEOUT
import urllib.parse
import urllib3
import ssl
from bs4 import BeautifulSoup

# Disable insecure request warnings for legacy environments
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# List of public SearxNG instances that return JSON
SEARX_INSTANCES = [
    "https://searx.tiekoetter.com/search",
    "https://search.mdosch.de/search",
    "https://searx.be/search",
    "https://paulgo.io/search"
]

def discover_pages(crop: str, disease: str) -> List[dict]:
    """
    Discovers URLs from trusted agricultural domains using a JSON API router.
    This avoids depending on the HTML layout of any search engine.
    """
    urls_found = []
    
    # We will search one tier at a time to respect priority
    for tier_key, tier_data in TRUSTED_DOMAINS.items():
        domain_list = tier_data["domains"]
        org_type = tier_data["type"]
        
        # Construct query: Crop Disease site:domain1 OR site:domain2
        site_queries = " OR ".join([f"site:{d}" for d in domain_list[:5]]) # limit to 5 per query to avoid overly long URLs
        query = f"{crop} {disease} treatment ({site_queries})"
        encoded_query = urllib.parse.quote(query)
        
        # Try finding URLs via JSON Search APIs
        tier_urls = _query_json_apis(encoded_query, org_type)
        urls_found.extend(tier_urls)
        
        # If we have enough URLs, stop
        if len(urls_found) >= 2:
            break
            
    return urls_found

def _query_json_apis(query: str, org_type: str) -> List[dict]:
    """Queries SearxNG instances for JSON results."""
    headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'}
    results = []
    
    for instance in SEARX_INSTANCES:
        try:
            url = f"{instance}?q={query}&format=json"
            response = requests.get(url, headers=headers, timeout=NETWORK_TIMEOUT, verify=False)
            if response.status_code == 200:
                data = response.json()
                for item in data.get('results', []):
                    link = item.get('url')
                    if link and not any(r['url'] == link for r in results):
                        results.append({
                            "url": link,
                            "type": org_type
                        })
                if results:
                    return results
        except Exception:
            continue
            
    # As a fallback if all JSON APIs are rate limited, attempt Wikipedia External Links lookup (No HTML scraping)
    if not results:
        results = _fallback_wikipedia_discovery(query, org_type)
        
    return results

def _fallback_wikipedia_discovery(query: str, org_type: str) -> List[dict]:
    """Uses the Wikipedia REST API to find external links matching our whitelist."""
    try:
        # 1. Search Wikipedia for the disease
        clean_query = urllib.parse.unquote(query).split('(')[0].strip()
        search_url = f"https://en.wikipedia.org/w/api.php?action=query&list=search&srsearch={urllib.parse.quote(clean_query)}&utf8=&format=json"
        headers = {'User-Agent': 'AgriBot/1.0'}
        r = requests.get(search_url, headers=headers, timeout=NETWORK_TIMEOUT, verify=False)
        if r.status_code == 200:
            data = r.json()
            if data['query']['search']:
                page_id = data['query']['search'][0]['pageid']
                # 2. Get external links
                ext_url = f"https://en.wikipedia.org/w/api.php?action=query&prop=extlinks&pageids={page_id}&ellimit=50&format=json"
                ext_r = requests.get(ext_url, headers=headers, timeout=NETWORK_TIMEOUT, verify=False)
                if ext_r.status_code == 200:
                    ext_data = ext_r.json()
                    pages = ext_data['query']['pages']
                    links = []
                    for pid, pdata in pages.items():
                        for link_obj in pdata.get('extlinks', []):
                            url = link_obj.get('*', '')
                            # Check against whitelist
                            for tier in TRUSTED_DOMAINS.values():
                                if any(d in url for d in tier['domains']):
                                    links.append({
                                        "url": url,
                                        "type": tier['type']
                                    })
                                    break
                    return links
    except Exception:
        pass
    return []
