# SECTION 1: IMPORT LIBRARIES
import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import FAISS

# SECTION 2: CONFIGURATION
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PDF_FOLDER = os.path.join(BASE_DIR, "RAG DOC")
VECTOR_STORE_FOLDER = os.path.join(PDF_FOLDER, "vector_store")

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
EMBEDDING_MODEL = "nomic-embed-text"


# SECTION 3: LOAD ALL PDFs FROM THE FOLDER AND EXTRACT TEXT
def load_all_pdfs(folder_path):
    all_documents = []
    
    if not os.path.exists(folder_path):
        print(f"Error: Folder path '{folder_path}' does not exist.")
        return all_documents

    pdf_files = [f for f in os.listdir(folder_path) if f.lower().endswith(".pdf")]
    print(f"Found {len(pdf_files)} PDF file(s) in: {folder_path}")

    for pdf_file in pdf_files:
        full_path = os.path.join(folder_path, pdf_file)
        print(f" -> Extracting text from: {pdf_file}")
        loader = PyPDFLoader(full_path)
        pages = loader.load()
        all_documents.extend(pages)

    return all_documents


# SECTION 4: SPLIT EXTRACTED TEXT INTO SMALL CHUNKS
def split_into_chunks(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
    )
    chunks = splitter.split_documents(documents)
    print(f"Created {len(chunks)} text chunks from {len(documents)} page(s)")
    return chunks


# SECTION 5: CREATE EMBEDDINGS AND SAVE THE OFFLINE VECTOR STORE (FAISS)
def build_and_save_vector_store(chunks):
    print(f"Generating embeddings using local Ollama model: {EMBEDDING_MODEL}")
    embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)

    vector_store = FAISS.from_documents(chunks, embeddings)

    os.makedirs(VECTOR_STORE_FOLDER, exist_ok=True)
    vector_store.save_local(VECTOR_STORE_FOLDER)
    print(f"Vector store saved at: {VECTOR_STORE_FOLDER}")


# SECTION 6: MAIN - RUN THE FULL PIPELINE
if __name__ == "__main__":
    docs = load_all_pdfs(PDF_FOLDER)

    if not docs:
        print("No PDFs found. Add PDF files to 'RAG DOC' folder and run this file again.")
    else:
        chunks = split_into_chunks(docs)
        build_and_save_vector_store(chunks)
        print("DONE. You can now run rag_agent_bot.py to ask questions.")
