import re

import faiss
import streamlit as st
import torch
from peft import PeftModel
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"

@st.cache_resource(show_spinner="Model load ho raha hai...")
def load():
    reader = PdfReader("constitution.pdf")
    text = "\n".join(page.extract_text() or "" for page in reader.pages)
    words = text.split()
    chunks = [" ".join(words[i:i + 150]) for i in range(0, len(words), 120)]
    chunks = [c for c in chunks if "......" not in c]

    embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
    vectors = embedder.encode(chunks, normalize_embeddings=True)
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)

    tok = AutoTokenizer.from_pretrained(MODEL)
    base = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True)
    model = PeftModel.from_pretrained(base, ".", torch_device="cpu").merge_and_unload().eval()
    return text, chunks, embedder, index, tok, model


text, chunks, embedder, index, tok, model = load()


def generate(context, question):
    msgs = [{"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"}]
    prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inputs = tok(prompt, return_tensors="pt")
    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=120, do_sample=False)
    return tok.decode(output[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)


def get_article(number):
    pattern = rf"(?m)^\s*(?:\d*\[)?\s*{number}\.\s"
    for m in re.finditer(pattern, text):
        part = text[m.start():m.start() + 1200]
        if "—" in part[:200] or "(1)" in part[:200]:
            return part
    return None


# 3. Agent: faisla karta hai ke kaunsa tool chalana hai
def agent(question):
    if not question.strip():
        return "Pehle sawaal likhein.", ""

    m = re.search(r"article\s*(\d+[A-Za-z]?)", question, re.I)
    if m:
        article = get_article(m.group(1).upper())
        if article:
            return article, "Tool: Article lookup"

    q = embedder.encode([question], normalize_embeddings=True)
    scores, ids = index.search(q, 3)
    score = scores[0][0]
    if score < 0.3:
        return "Ye sawaal Constitution se mutalliq nahi lagta.", f"Tool: Reject (score {score:.2f})"

    context = "\n\n".join(chunks[i] for i in ids[0])
    return generate(context, question), f"Tool: RAG search (score {score:.2f})"


st.title("Pakistan Constitution Assistant")
st.caption("Sirf maloomat ke liye, legal advice nahi.")
question = st.text_input("Sawaal poochein (English)")
if st.button("Submit") and question:
    with st.spinner("Jawab ban raha hai..."):
        answer, tool = agent(question)
    st.write(answer)
    st.info(tool)
