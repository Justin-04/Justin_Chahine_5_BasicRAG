from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma

PDF_PATH = "./data/resume.pdf"
DB_DIR = "./chroma_db_ollama"

print(f"Loading PDF from '{PDF_PATH}'...")
loader = PyPDFLoader(PDF_PATH)
documents = loader.load()
print(f"Loaded {len(documents)} page(s) from the PDF.")

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=400,
    chunk_overlap=50
)
chunks = text_splitter.split_documents(documents)
print(f"Created {len(chunks)} chunks from resume.")

embeddings = OllamaEmbeddings(model="all-minilm:l6-v2")

vectorstore = Chroma.from_documents(
    documents=chunks,
    persist_directory=DB_DIR,
    embedding=embeddings
)

print(f"Ingestion complete! Persisted {len(chunks)} chunks to '{DB_DIR}'.")