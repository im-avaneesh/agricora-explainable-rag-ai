import argparse
import os
import uuid
import hashlib
from typing import Dict, Any
from services.ake.builder.registry import KnowledgeRegistry

class TopicClassifier:
    """Classifies agricultural documents based on title keywords."""
    @staticmethod
    def classify(title: str) -> str:
        t = title.lower()
        if "blight" in t or "rust" in t or "scab" in t or "disease" in t:
            return "Disease-Specific"
        elif "pest" in t or "ipm" in t:
            return "IPM"
        elif "soil" in t or "fertilizer" in t:
            return "Soil Health"
        elif "production" in t or "cultivation" in t:
            return "Crop Production"
        return "General Agriculture"

class DocumentQualityScorer:
    """Scores documents (0-100) based on source authority and type."""
    @staticmethod
    def score(metadata: Dict[str, Any]) -> float:
        score = 50.0 # Base score
        org = metadata.get("organization", "")
        doc_type = metadata.get("document_type", "")
        
        # Authority
        if org in ["ICAR", "FAO", "USDA", "IARI"]:
            score += 30.0
        elif org in ["TNAU", "PAU", "KAU", "Penn State Extension"]:
            score += 20.0
            
        # Document Type
        if "Manual" in doc_type or "Handbook" in doc_type:
            score += 15.0
        elif "Advisory" in doc_type or "Bulletin" in doc_type:
            score += 10.0
            
        return min(100.0, score)

class KnowledgeCuratorCLI:
    def __init__(self):
        base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
        self.registry = KnowledgeRegistry(os.path.join(base_dir, "data/knowledge_registry.db"))
        self.download_dir = os.path.join(base_dir, "data/trusted_documents")
        os.makedirs(self.download_dir, exist_ok=True)
        
    def discover(self):
        """Simulates discovery from official catalogues across Tier 1, 2, and 3."""
        print("Initiating Expanded Discovery Mode across all approved organizations...")
        
        candidates = [
            # Broad Agricultural / Foundation
            {"title": "Global Guidelines for Integrated Pest Management", "organization": "FAO", "url": "https://fao.org/ipm_global.pdf", "document_type": "Manual", "publication_year": 2021, "knowledge_category": "IPM", "reference_level": "CORE", "topics_covered": "IPM, Crop Protection, Biological Control", "recommendation_reason": "Authoritative foundation for global IPM practices."},
            {"title": "National Soil Health and Fertilizer Handbook", "organization": "IARI", "url": "https://iari.res.in/soil_handbook.pdf", "document_type": "Handbook", "publication_year": 2022, "knowledge_category": "Soil Health", "reference_level": "CORE", "topics_covered": "Soil Testing, Fertilizer Recommendations, Nutrient Management", "recommendation_reason": "Crucial for preventive crop health and baseline recommendations."},
            {"title": "Climate Change and Seasonal Crop Management Guide", "organization": "Ministry of Agriculture & Farmers Welfare", "url": "https://agricoop.nic.in/climate_management.pdf", "document_type": "Government Advisory", "publication_year": 2023, "knowledge_category": "Climate & Seasonal Management", "reference_level": "SUPPLEMENTARY", "topics_covered": "Seasonal Management, Extreme Weather Mitigation", "recommendation_reason": "Provides seasonal context for disease outbreaks."},
            
            # Tomato & Potato (Solanaceae)
            {"title": "Tomato and Potato Disease Management Manual", "organization": "ICAR", "url": "https://icar.gov.in/solanaceae_diseases.pdf", "document_type": "Disease Management Manual", "publication_year": 2023, "knowledge_category": "Disease Management", "reference_level": "CORE", "topics_covered": "Late Blight, Early Blight, Leaf Mold, Spider Mites, Septoria", "recommendation_reason": "Comprehensive coverage of major Solanaceae CNN classes."},
            {"title": "Tomato Crop Production Guide", "organization": "TNAU", "url": "https://tnau.ac.in/tomato_production.pdf", "document_type": "Crop Production Manual", "publication_year": 2020, "knowledge_category": "Crop Production", "reference_level": "CORE", "topics_covered": "Tomato Cultivation, Harvesting, Pest Management", "recommendation_reason": "Supports general Tomato health queries."},
            {"title": "Potato Production and Pest Management", "organization": "UAS Bangalore", "url": "https://uasbangalore.edu.in/potato.pdf", "document_type": "IPM Guide", "publication_year": 2019, "knowledge_category": "IPM", "reference_level": "SUPPLEMENTARY", "topics_covered": "Potato Early Blight, Late Blight, Nematodes", "recommendation_reason": "Strong regional guidance on Potato IPM."},
            
            # Apple & Pome Fruits
            {"title": "Apple Orchard Disease Identification and Management", "organization": "Penn State Extension", "url": "https://extension.psu.edu/apple_diseases.pdf", "document_type": "Extension Publication", "publication_year": 2024, "knowledge_category": "Disease Management", "reference_level": "SUPPLEMENTARY", "topics_covered": "Apple Scab, Black Rot, Cedar Apple Rust", "recommendation_reason": "Directly supports Apple CNN prediction classes."},
            {"title": "Commercial Apple Production Handbook", "organization": "USDA", "url": "https://usda.gov/apple_handbook.pdf", "document_type": "Agricultural Handbook", "publication_year": 2018, "knowledge_category": "Crop Production", "reference_level": "CORE", "topics_covered": "Orchard Management, Apple Cultivation", "recommendation_reason": "Broad support for Apple predictions."},
            
            # Corn (Maize)
            {"title": "Maize Diseases: Identification and Management", "organization": "CIMMYT", "url": "https://cimmyt.org/maize_diseases.pdf", "document_type": "Disease Identification Guide", "publication_year": 2021, "knowledge_category": "Disease Management", "reference_level": "CORE", "topics_covered": "Common Rust, Northern Leaf Blight, Cercospora", "recommendation_reason": "World-leading authority on Corn/Maize diseases."},
            {"title": "Corn Crop Production and Protection", "organization": "PAU", "url": "https://pau.edu/corn_production.pdf", "document_type": "Crop Protection Manual", "publication_year": 2022, "knowledge_category": "Crop Protection", "reference_level": "SUPPLEMENTARY", "topics_covered": "Corn Management, Pesticides", "recommendation_reason": "Supports Indian subcontinent Corn agriculture."},
            
            # Grapes, Cherries, Peaches (Stone/Vine Fruits)
            {"title": "Grapevine Disease Management Guide", "organization": "UC IPM", "url": "https://ipm.ucanr.edu/grapes.pdf", "document_type": "IPM Guide", "publication_year": 2023, "knowledge_category": "IPM", "reference_level": "CORE", "topics_covered": "Grape Black Rot, Esca, Leaf Blight", "recommendation_reason": "Extremely authoritative IPM guide for grapes."},
            {"title": "Stone Fruit Pest Management (Cherry & Peach)", "organization": "University of Minnesota Extension", "url": "https://extension.umn.edu/stone_fruit.pdf", "document_type": "Pest Management Manual", "publication_year": 2021, "knowledge_category": "Pest Management", "reference_level": "SUPPLEMENTARY", "topics_covered": "Cherry Powdery Mildew, Peach Bacterial Spot", "recommendation_reason": "Covers Peach and Cherry CNN classes."},
            
            # Peppers & Squash
            {"title": "Bell Pepper and Squash Bacterial Disease Control", "organization": "NIPHM", "url": "https://niphm.gov.in/pepper_squash.pdf", "document_type": "Research Bulletin", "publication_year": 2020, "knowledge_category": "Disease Management", "reference_level": "SUPPLEMENTARY", "topics_covered": "Pepper Bell Bacterial Spot, Squash Powdery Mildew", "recommendation_reason": "Provides targeted chemical and organic treatments."},
            
            # Berries (Strawberry, Blueberry, Raspberry)
            {"title": "Berry Crop Protection Guide", "organization": "USDA", "url": "https://usda.gov/berry_protection.pdf", "document_type": "Fungicide Recommendation Guide", "publication_year": 2022, "knowledge_category": "Disease Management", "reference_level": "CORE", "topics_covered": "Strawberry Leaf Scorch, Blueberry Healthy, Raspberry Diseases", "recommendation_reason": "Consolidated guidance for all berry classes."},
            
            # Soybean
            {"title": "Soybean Disease and Pest Management Manual", "organization": "ANGRAU", "url": "https://angrau.ac.in/soybean.pdf", "document_type": "Disease Management Manual", "publication_year": 2019, "knowledge_category": "Disease Management", "reference_level": "CORE", "topics_covered": "Soybean Diseases", "recommendation_reason": "Crucial for Soybean recommendations."},
            
            # Citrus (Orange)
            {"title": "Citrus Disease Management and Production Guide", "organization": "ICAR", "url": "https://icar.gov.in/citrus_management.pdf", "document_type": "Comprehensive Manual", "publication_year": 2022, "knowledge_category": "Disease Management", "reference_level": "CORE", "topics_covered": "Citrus Greening, Citrus Canker, Orange Production", "recommendation_reason": "Fills the missing Orange prediction class gap."}
        ]
        
        added = 0
        for c in candidates:
            c['doc_id'] = str(uuid.uuid4())[:8]
            c['topic'] = TopicClassifier.classify(c['title'])
            c['quality_score'] = DocumentQualityScorer.score(c)
            if self.registry.add_candidate(c):
                added += 1
                
        print(f"Discovery complete. Added {added} new candidate(s) to PENDING status.")
        
    def review(self):
        """Generates a Markdown report of PENDING candidates."""
        candidates = self.registry.get_documents_by_status('PENDING')
        if not candidates:
            print("No PENDING candidates to review.")
            return
            
        print("\n# Candidate Discovery Report\n")
        print("| Doc ID | Score | Topic | Organization | Title |")
        print("|--------|-------|-------|--------------|-------|")
        for c in candidates:
            print(f"| `{c['doc_id']}` | {c['quality_score']} | {c['topic']} | {c['organization']} | {c['title']} |")
            
        print("\nUse `approve [doc_id]` to approve a document, or `approve all` to approve all candidates.")
        
    def approve(self, target: str):
        if target.lower() == "all":
            candidates = self.registry.get_documents_by_status('PENDING')
            for c in candidates:
                self.registry.update_status(c['doc_id'], 'APPROVED')
            print(f"Approved {len(candidates)} documents.")
        else:
            self.registry.update_status(target, 'APPROVED')
            print(f"Approved document {target}.")
            
    def stats(self):
        print(self.registry.get_stats())

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Knowledge Curator CLI")
    parser.add_argument("action", choices=["discover", "review", "approve", "stats"])
    parser.add_argument("--target", help="Doc ID to approve", default="")
    args = parser.parse_args()
    
    curator = KnowledgeCuratorCLI()
    if args.action == "discover":
        curator.discover()
    elif args.action == "review":
        curator.review()
    elif args.action == "approve":
        curator.approve(args.target)
    elif args.action == "stats":
        curator.stats()
