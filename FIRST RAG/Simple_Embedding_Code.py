from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

model = SentenceTransformer('all-MiniLM-L6-v2')

docs = [
    "Machine learning is a subset of AI",
    "FastAPI is used for building APIs",
    "Docker helps in deployment"
]

doc_embeddings = model.encode(docs)

query = "What is used for deployment?"
query_embedding = model.encode([query])

scores = cosine_similarity(query_embedding, doc_embeddings)

best_match = docs[scores.argmax()]
print("Similarity scores:", scores)
print("Best match:", best_match)