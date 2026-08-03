import os
from dotenv import load_dotenv
load_dotenv()
os.environ["AKE_LLM_PROVIDER"] = "gemini"

from services.ake.engine import AgriculturalKnowledgeEngine

def test_rag():
    engine = AgriculturalKnowledgeEngine()
    
    test_cases = [
        ("Apple", "Apple Scab"),
        ("Cassava", "Brown Streak Disease"),
        ("Cherry", "Powdery Mildew"),
        ("Corn", "Common Rust"),
        ("Grape", "Black Rot"),
        ("Orange", "Citrus Greening"),
        ("Peach", "Bacterial Spot"),
        ("Pepper", "Bacterial Spot"),
        ("Potato", "Early Blight"),
        ("Rice", "Brown Spot"),
        ("Squash", "Powdery Mildew"),
        ("Strawberry", "Leaf Scorch"),
        ("Tomato", "Septoria Leaf Spot")
    ]
    
    success_count = 0
    
    for crop, disease in test_cases:
        print(f"\n{'='*50}\nTESTING: {crop} -> {disease}\n{'='*50}")
        import time
        try:
            result = engine.get_recommendation(crop, disease)
            
            # The result is a dictionary representation of the final recommendation
            evidence = result.get("evidence", [])
            print("RETRIEVED CHUNKS:", len(evidence))
            
            orgs = set()
            for chunk in evidence:
                if isinstance(chunk, dict):
                    orgs.add(chunk.get("organization", "Unknown"))
                else:
                    orgs.add(getattr(chunk, "organization", "Unknown"))
                    
            print("ORGANIZATIONS:", list(orgs))
            print("TELEMETRY:")
            if "retrieval_metadata" in result:
                for k, v in result["retrieval_metadata"].items():
                    print(f"  {k}: {v}")
                
            recommendation = result.get("disease_overview", "") + result.get("chemical_treatment", "")
            
            if not evidence or "I'm sorry" in recommendation or "unable to find" in recommendation.lower():
                print("\n[!] WARNING: Graceful Degradation Triggered!")
            else:
                success_count += 1
                
            time.sleep(15)
                
        except Exception as e:
            print(f"ERROR: {e}")

    print(f"\nFinal Success Rate: {success_count}/{len(test_cases)}")

if __name__ == "__main__":
    test_rag()
