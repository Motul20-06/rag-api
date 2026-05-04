from fastapi import FastAPI
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

app = FastAPI()

# Load embedding model
model = SentenceTransformer('all-MiniLM-L6-v2')

# Sample knowledge base
documents = [
    "Machine learning is a subset of artificial intelligence.",
    "FastAPI is used to build APIs in Python.",
    "Docker helps deploy applications consistently.",
    "RAG combines retrieval and generation for better answers."
]

doc_embeddings = model.encode(documents)

# Input schema
class Query(BaseModel):
    question: str

@app.post("/ask")
def ask(query: Query):
    query_embedding = model.encode([query.question])
    
    scores = cosine_similarity(query_embedding, doc_embeddings)
    best_idx = scores.argmax()
    
    answer = documents[best_idx]
    
    return {
        "question": query.question,
        "answer": answer,
        "similarity_score": float(scores[0][best_idx])
    }