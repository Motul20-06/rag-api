from fastapi import FastAPI
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
import chromadb

app = FastAPI()

# Embedding model
model = SentenceTransformer('all-MiniLM-L6-v2')

# Vector DB (Chroma)
client = chromadb.Client()
collection = client.create_collection("docs")

# Sample data
docs = [
    "Machine learning is a subset of AI.",
    "FastAPI is used to build APIs.",
    "Docker is used for containerization.",
    "RAG combines retrieval and generation."
]

# Store embeddings in DB
for i, doc in enumerate(docs):
    embedding = model.encode(doc).tolist()
    collection.add(
        ids=[str(i)],
        embeddings=[embedding],
        documents=[doc]
    )

class Query(BaseModel):
    question: str

@app.post("/ask")
def ask(q: Query):
    query_embedding = model.encode(q.question).tolist()

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=1
    )

    context = results["documents"][0][0]

    return {
        "question": q.question,
        "context": context
    }