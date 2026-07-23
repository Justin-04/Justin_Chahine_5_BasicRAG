from dotenv import load_dotenv
load_dotenv()
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

# DB_DIR = "./chroma_db_ollama"
DB_DIR = "./chroma_db_sections"

# embeddings = OllamaEmbeddings(model="all-minilm:l6-v2")
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

vectorstore = Chroma(
    persist_directory=DB_DIR,
    embedding_function=embeddings
)

# Top k=2, retrieves 2 chunks
retriever = vectorstore.as_retriever(search_kwargs={"k": 2})

# Temeperatute set to 0 = deterministic only answers based on the retrieved chunks
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

prompt = ChatPromptTemplate.from_template("""
You are a helpful assistant answering questions based on a candidate's resume.
Answer the question accurately and concisely based ONLY on the provided context below.
If the information is not in the context, state that you do not know.

Context:
{context}

Question: 
{question}
""")

def format_docs(docs):
    formatted = []
    for doc in docs:
        source = doc.metadata.get("file_name", doc.metadata.get("source", "Unknown"))
        section = doc.metadata.get("section", "")
        header = f"[{source}" + (f" | {section}" if section else "") + "]"
        formatted.append(f"{header}\n{doc.page_content}")
    return "\n\n".join(formatted)

generation_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

print("Type 'exit', 'quit', or 'q' to stop.")
print("="*60 + "\n")

while True:
    try:
        user_query = input("Enter your question: ").strip()
        
        if user_query.lower() in ["exit", "quit", "q", ""]:
            break
            
        print("Searching & Generating Answer...\n")
        
        retrieved_docs = retriever.invoke(user_query)
        print("RETRIEVED CONTEXT:")
        for i, doc in enumerate(retrieved_docs, 1):
            print(f"   --- Chunk {i} ---")
            print(f"   {doc.page_content.strip()}")
        
        answer = generation_chain.invoke(user_query)
        
        print("\n GENERATED ANSWER:")
        print(f"   {answer}")
        print("\n" + "-"*60 + "\n")
        
    except KeyboardInterrupt:
        break