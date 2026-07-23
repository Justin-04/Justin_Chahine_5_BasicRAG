import re
from dotenv import load_dotenv

# 1. Load environment variables
load_dotenv()

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma

PDF_PATH = "./data/resume.pdf"

loader = PyPDFLoader(PDF_PATH)
raw_docs = loader.load()

full_text = "\n".join([doc.page_content for doc in raw_docs])

headers = ["EDUCATION", "PROFESSIONAL EXPERIENCE", "PROJECTS", "Certifications", "SKILLS & INTERESTS"]

pattern = r'(' + '|'.join([re.escape(h) for h in headers]) + r')'

parts = re.split(pattern, full_text)

documents = []
if parts[0].strip():
    documents.append(Document(
        page_content=parts[0].strip(),
        metadata={"category": "HEADER"}
    ))

for i in range(1, len(parts), 2):
    category_name = parts[i].strip()
    category_text = parts[i+1].strip() if i+1 < len(parts) else ""
    
    doc_text = f"{category_name}\n{category_text}"
    documents.append(Document(
        page_content=doc_text,
        metadata={"category": category_name}
    ))

print(f"\n Created {len(documents)} Category-Based Chunks:\n")
for idx, doc in enumerate(documents, 1):
    print(f"   [{idx}] Category: {doc.metadata['category']}")
    print(f"       Preview: {doc.page_content[:70].replace(chr(10), ' ')}...\n")

DB_DIR = "./chroma_db_sections"

embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

vectorstore = Chroma.from_documents(
    documents=documents,
    embedding=embeddings,
    persist_directory=DB_DIR
)

print("Section ingestion complete!")