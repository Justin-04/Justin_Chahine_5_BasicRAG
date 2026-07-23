from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma

load_dotenv()
loader = PyPDFLoader("./data/resume.pdf")
document = loader.load()
print(f"Loaded {len(document)} pages from the PDF.")

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=400,
    chunk_overlap=50
)
chunks = text_splitter.split_documents(document)
print(len(chunks))


embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

DB_DIR = "./chroma_db_openai"

vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory=DB_DIR
)

print("Ingestion complete! ChromaDB ready.")