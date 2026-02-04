import os
import time
from pathlib import Path
from flask import Flask, render_template, request, jsonify

# LangChain & Transformers
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings, HuggingFacePipeline
from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM

app = Flask(__name__)


import torch
print(f"Is CUDA available? {torch.cuda.is_available()}")
print(f"GPU Name: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None'}")

# 1️⃣ --- CONFIGURATION & PATHS ---
BASE_DIR = Path(__file__).resolve().parent
MODELS_CACHE_DIR = BASE_DIR / "models_cache"
FAISS_INDEX_PATH = BASE_DIR / "faiss_data" / "faiss_index"

# Ensure cache exists and tell Hugging Face to use it
os.makedirs(MODELS_CACHE_DIR, exist_ok=True)
os.environ["HF_HOME"] = str(MODELS_CACHE_DIR)

# Model IDs
LLM_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
EMB_MODEL = "intfloat/multilingual-e5-large"  # Change to "sentence-transformers/all-MiniLM-L6-v2" if ingest used it

# Global variables to hold our loaded tools
db = None
llm_chain = None


# 2️⃣ --- INITIALIZATION ---
from transformers import BitsAndBytesConfig  # Oben importieren


def initialize_system():
    global db, llm_chain
    print("🚀 Initializing System...")

    # Embeddings laden
    embeddings = HuggingFaceEmbeddings(
        model_name=EMB_MODEL,
        model_kwargs={"device": "cuda"}
    )

    db = FAISS.load_local(str(FAISS_INDEX_PATH), embeddings, allow_dangerous_deserialization=True)

    # --- DER FIX: 4-BIT KONFIGURATION ---
    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True
    )

    tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL)

    # Modell mit Quantisierung laden (dtype statt torch_dtype)
    model = AutoModelForCausalLM.from_pretrained(
        LLM_MODEL,
        quantization_config=quant_config,  # Wichtig!
        device_map="auto",
        dtype=torch.float16,
        low_cpu_mem_usage=True
    )

    # Pipeline erstellen
    pipe = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=100,
        temperature=0.01,
        do_sample=False,
        return_full_text=False
    )
    llm_chain = HuggingFacePipeline(pipeline=pipe)
    print("✅ System läuft stabil im 4-Bit Modus!")
    return True


# 3️⃣ --- ROUTES ---
@app.route("/")
def home():
    return render_template("index.html")


@app.route("/query", methods=["POST"])
def query():
    user_input = request.json.get("query")
    if not user_input:
        return jsonify({"error": "No query provided"}), 400

    # 1. Retrieval
    docs = db.similarity_search(user_input, k=3)
    context = "\n".join([d.page_content for d in docs])

    # 2. Augmented Prompt
    prompt = f"""<|im_start|>system
    You are a strict retrieval assistant. 
    FATAL RULES:
    1. Use ONLY the information provided in the "Context" section below.
    2. If the answer is not explicitly found in the context, respond ONLY with: "I don't know."
    3. Do NOT use outside knowledge, common sense, or pre-trained facts.
    4. Answer in 1-2 short sentences.<|im_end|>
    <|im_start|>user
    Context:
    {context}

    Question: {user_input}<|im_end|>
    <|im_start|>assistant
    """

    # Inside your query() function:
    docs = db.similarity_search(user_input, k=3)
    print(f"DEBUG: Retrieved {len(docs)} chunks. First chunk start: {docs[0].page_content[:100]}")

    # 3. Generation
    start_time = time.time()
    response = llm_chain.invoke(prompt)

    # Clean up the response (removes the prompt text if the model repeats it)
    clean_answer = response.split("Answer:")[-1].strip()

    print(f"⏱️ Time taken: {time.time() - start_time:.2f}s")
    return jsonify({"answer": clean_answer})


if __name__ == "__main__":
    if initialize_system():
        # Port 5010 to match your previous setup
        app.run(host="0.0.0.0", port=5010, debug=False)