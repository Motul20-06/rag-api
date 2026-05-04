from fastapi import FastAPI
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from transformers import pipeline

app = FastAPI()

# Embedding model
embed_model = SentenceTransformer('all-MiniLM-L6-v2')

# LLM (text generation)
generator = pipeline(
    "text2text-generation",
    model="google/flan-t5-base"
)

documents = [
    "Machine learning is a subset of artificial intelligence.",
    "FastAPI is used to build APIs in Python.",
    "Docker helps deploy applications consistently.",
    "RAG combines retrieval and generation for better answers."
]

doc_embeddings = embed_model.encode(documents, normalize_embeddings=True)

class Query(BaseModel):
    question: str

@app.post("/ask")
def ask(query: Query):
    # Step 1: Embed query
    query_embedding = embed_model.encode([query.question], normalize_embeddings=True)
    
    # Step 2: Retrieve
    scores = cosine_similarity(query_embedding, doc_embeddings)
    best_idx = scores.argmax()
    context = documents[best_idx]
    
    # Step 3: Generate answer using LLM
    prompt = f"""
        Answer the question using only the context below.

        Context: {context}

        Question: {query.question}

        Answer in a clear and concise way:
        """
    
    result = generator(
        prompt,
        max_length=100,
        do_sample=False
    )
    answer = result[0]["generated_text"].strip()
    
    return {
        "question": query.question,
        "context_used": context,
        "answer": answer
    }