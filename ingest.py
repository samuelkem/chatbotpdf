import concurrent.futures
import os
import json
import time

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import SentenceTransformersTokenTextSplitter
from tqdm import tqdm
from langchain_community.document_loaders import PyPDFLoader

# Set a polite User-Agent
os.environ["USER_AGENT"] = "MyLangchainBot/1.0 (+https://example.com)"


def process_pdf(pdf_path, link_limit=10):  # Keeping 'link_limit' so you don't have to change the function call
    # 1️⃣ Load the PDF
    print(f"Loading PDF: {pdf_path}")
    loader = PyPDFLoader(pdf_path)
    all_documents = loader.load()

    print(f"📚 Loaded {len(all_documents)} pages.")


    MODEL_NAME = "intfloat/multilingual-e5-large"

    print("Splitting text into chunks...")

    splitter = SentenceTransformersTokenTextSplitter(
        model_name=MODEL_NAME,
        chunk_size=300,
        chunk_overlap=50,
        #device="cuda"
    )

    texts = []
    for doc in tqdm(all_documents, desc="Splitting docs"):
        texts.extend(splitter.split_documents([doc]))

    tokenizer = splitter.tokenizer
    max_tokens = tokenizer.model_max_length  # usually 512

    # Enforce hard token limit (simple)
    safe_texts = []
    for t in texts:
        ids = tokenizer.encode(t.page_content, add_special_tokens=False)
        if len(ids) <= max_tokens:
            safe_texts.append(t)
        else:
            # break into safe slices with small overlap
            for i in range(0, len(ids), max_tokens - 50):
                piece = ids[i:i + max_tokens]
                text_piece = tokenizer.decode(piece, skip_special_tokens=True)
                safe_texts.append(Document(page_content=text_piece, metadata=t.metadata))

    chunk_token_counts = [len(tokenizer.encode(t.page_content, add_special_tokens=False)) for t in safe_texts]
    print(f"Tokenizer: {tokenizer.__class__.__name__}")
    print(f"✂️ Split into {len(safe_texts)} chunks.")
    print(f"🔍 Largest chunk has {max(chunk_token_counts) if chunk_token_counts else 0} tokens.")

    # Use the same model for embeddings, with the same cache
    print("Creating embeddings...")
    embeddings = HuggingFaceEmbeddings(
        model_name=MODEL_NAME,
        model_kwargs={'device': 'cuda'}
    )

    # 5️⃣ Build and save FAISS index
    print("Building FAISS index from documents...")
    db = FAISS.from_documents(safe_texts, embeddings)

    # Save the vector store to a local file
    FAISS_INDEX_PATH = os.path.join("faiss_data", "faiss_index")
    os.makedirs("faiss_data", exist_ok=True)
    db.save_local(FAISS_INDEX_PATH)

    # 6️⃣ Save metadata about the ingested content
    filename = os.path.basename(pdf_path)  # Gets 'document.pdf' from the full path

    metadata = {
        "source_file": filename,
        "source_type": "PDF",
        "total_chunks": len(safe_texts),
        "ingestion_timestamp": str(time.time()),
        # This helps the chatbot know what document it is talking about
        "doc_title": filename.replace('.pdf', '').replace('_', ' ')
    }

    metadata_path = os.path.join("faiss_data", "metadata.json")
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"✅ Metadata saved. Source: {filename}")
    print("Vector store created and saved to faiss_data/faiss_index")


if __name__ == "__main__":
    # Make sure this PDF file is in the same folder as your script
    my_file = "kenny.pdf"
    process_pdf(my_file)