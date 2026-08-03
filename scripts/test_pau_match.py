from PyPDF2 import PdfReader
import re
reader = PdfReader("data/knowledge_library/apple/disease_management/Apple Disease Management Manual.pdf")
text = "\n".join([page.extract_text() for page in reader.pages if page.extract_text()])
print(re.findall(r'\b\w*pau\w*\b', text.lower()))
