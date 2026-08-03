from PyPDF2 import PdfReader
import re
reader = PdfReader("data/knowledge_library/apple/ipm/Apple Integrated Pest Management (IPM).pdf")
text = "\n".join([page.extract_text() for page in reader.pages if page.extract_text()])
print("Does Cornell appear? ", bool(re.search(r'\bcornell\b', text.lower())))
