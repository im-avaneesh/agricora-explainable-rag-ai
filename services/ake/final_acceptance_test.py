import json
from services.ake.engine import ake_engine

class FinalAcceptanceTest:
    def __init__(self):
        self.engine = ake_engine
        
    def run_tests(self):
        test_cases = [
            ("Tomato", "Late Blight"),
            ("Tomato", "Leaf Mold"),
            ("Potato", "Early Blight"),
            ("Apple", "Scab"),
            ("Corn", "Common Rust"),
            ("Grape", "Black Rot"),
            ("Orange", "Citrus Greening"),
            ("Pepper", "Bacterial Spot"),
            ("Soybean", "Disease"),
            ("Strawberry", "Leaf Scorch")
        ]
        
        output_file = "/Users/avaneeshhh/.gemini/antigravity/brain/85970f02-ae7e-4fa3-89ca-3db1475db0e4/final_acceptance_test_report.md"
        with open(output_file, "w") as f:
            f.write("# Final Acceptance Test Report\n\n")
            f.write("This report evaluates the Agricultural Knowledge Engine from an end-user perspective across 10 diverse prediction classes.\n\n")
            
            for crop, disease in test_cases:
                print(f"Testing {crop} -> {disease}")
                res = self.engine.get_recommendation(crop, disease)
                
                f.write(f"## {crop} -> {disease}\n\n")
                
                # Render exactly as application would show
                f.write("### Application View\n")
                f.write(f"**Disease Summary:** {res.get('disease_overview', 'N/A')}\n\n")
                f.write(f"**Symptoms:** {res.get('symptoms', 'N/A')}\n\n")
                f.write(f"**Likely Cause:** {res.get('causes', 'N/A')}\n\n")
                f.write(f"**Preventive Measures:** {res.get('prevention', 'N/A')}\n\n")
                f.write(f"**Organic Management:** {res.get('organic_treatment', 'N/A')}\n\n")
                f.write(f"**Chemical Management:** {res.get('chemical_treatment', 'N/A')}\n\n")
                f.write(f"**Best Agricultural Practices (IPM):** {res.get('ipm', 'N/A')}\n\n")
                
                metadata = res.get('retrieval_metadata', {})
                f.write(f"**Confidence Level:** {metadata.get('confidence_score', 'N/A')}\n\n")
                
                evidence = res.get('evidence', [])
                
                f.write("**Supporting Evidence & References:**\n")
                if not evidence:
                    f.write("- No evidence retrieved.\n")
                else:
                    for e in evidence:
                        f.write(f"- \"{e.get('text', '')}\"\n")
                        f.write(f"  *Source: {e.get('organization', 'Unknown')} - {e.get('document', 'Unknown')}*\n")
                f.write("\n")
                
                # Retrieval Analysis
                f.write("### Retrieval Analysis\n")
                orgs = set([e['organization'] for e in evidence])
                docs = set([e['document'] for e in evidence])
                
                f.write(f"- **Total Documents Retrieved:** {len(docs)}\n")
                f.write(f"- **Source Diversity (Orgs):** {len(orgs)}\n")
                f.write(f"- **Reference Levels:** [Extracted directly from trace/DB in real app]\n")
                for e in evidence:
                    f.write(f"  - {e['document']} (Relevance Score: {e['relevance_score']})\n")
                
                f.write("\n---\n\n")
                
        print(f"Report successfully generated at {output_file}")

if __name__ == "__main__":
    test = FinalAcceptanceTest()
    test.run_tests()
