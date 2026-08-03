from PyPDF2 import PdfReader
reader = PdfReader("data/knowledge_library/apple/disease_management/Apple Disease Management Manual.pdf")
text = "\n".join([page.extract_text() for page in reader.pages if page.extract_text()])
print(f"Total Text length: {len(text)}")
print("Does 'PAU' appear? ", "PAU" in text)
print("Does 'pau' appear? ", "pau" in text.lower())
