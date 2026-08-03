import os
import hashlib
from PyPDF2 import PdfReader
import yaml

def scan_and_validate():
    with open("services/ake/builder/knowledge_registry.yaml", "r") as f:
        registry = yaml.safe_load(f)
    base_dir = "data/knowledge_library"
    
    validation_report = "# Knowledge Library Validation Report\n\n"
    validation_report += "## Scanning Results\n\n"
    
    total_pdfs = 0
    readable = 0
    corrupted = 0
    duplicates = 0
    
    seen_hashes = {}
    parsing_failures = []
    success_docs = []
    
    for crop in os.listdir(base_dir):
        crop_path = os.path.join(base_dir, crop)
        if not os.path.isdir(crop_path): continue
        
        for doc_type in os.listdir(crop_path):
            doc_type_path = os.path.join(crop_path, doc_type)
            if not os.path.isdir(doc_type_path): continue
            
            for file in os.listdir(doc_type_path):
                if not file.endswith(".pdf"): continue
                total_pdfs += 1
                
                filepath = os.path.join(doc_type_path, file)
                
                # Verify readability
                try:
                    reader = PdfReader(filepath)
                    if len(reader.pages) == 0:
                        raise ValueError("Empty PDF")
                    text = reader.pages[0].extract_text()
                    readable += 1
                except Exception as e:
                    corrupted += 1
                    parsing_failures.append((filepath, str(e)))
                    continue
                
                # Compute SHA-256
                sha256 = hashlib.sha256()
                with open(filepath, 'rb') as f:
                    sha256.update(f.read())
                file_hash = sha256.hexdigest()
                
                if file_hash in seen_hashes:
                    duplicates += 1
                    parsing_failures.append((filepath, f"Duplicate of {seen_hashes[file_hash]}"))
                    continue
                
                seen_hashes[file_hash] = filepath
                
                # Generate stable document_id
                document_id = f"doc_{file_hash[:12]}"
                
                # Detect organization (mocked from filename or path, but let's assume it's part of registry or filename)
                # In real scenario we extract from text. Since these are provided by user, they might not have org in filename anymore,
                # let's extract from filename or just default to unknown.
                # E.g., "Apple Crop Production Guide.pdf" -> No clear org in filename. We'll rely on text extraction later.
                
                success_docs.append({
                    "crop": crop,
                    "doc_type": doc_type,
                    "filename": file,
                    "document_id": document_id
                })
                
    validation_report += f"- **Total PDFs Discovered:** {total_pdfs}\n"
    validation_report += f"- **Readable PDFs:** {readable}\n"
    validation_report += f"- **Corrupted PDFs:** {corrupted}\n"
    validation_report += f"- **Duplicates Detected:** {duplicates}\n\n"
    
    if parsing_failures:
        validation_report += "## ❌ Parsing Failures\n\n"
        for pf, error in parsing_failures:
            validation_report += f"- **{pf}**: {error}\n"
        validation_report += "\n"
        
    validation_report += "## ✅ Successfully Validated Documents\n\n"
    for doc in success_docs:
        validation_report += f"- `[{doc['crop']}]` {doc['filename']} (ID: {doc['document_id']})\n"
        
    app_data = os.environ.get("GEMINI_APP_DATA_DIR", "/Users/avaneeshhh/.gemini/antigravity")
    report_path = f"{app_data}/brain/85970f02-ae7e-4fa3-89ca-3db1475db0e4/validation_report.md"
    
    with open(report_path, "w") as f:
        f.write(validation_report)
        
    print(f"Validation Report generated at {report_path}")
    print(f"Total: {total_pdfs}, Corrupted: {corrupted}, Duplicates: {duplicates}")

if __name__ == "__main__":
    scan_and_validate()
