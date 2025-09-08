from flask import Flask, request, jsonify
from flask_cors import CORS
from pymongo import MongoClient
from sklearn.feature_extraction.text import TfidfVectorizer
from sentence_transformers import SentenceTransformer
from numpy.linalg import norm
from collections import defaultdict
import numpy as np
import nltk
from nltk.corpus import stopwords
import string
from bson import ObjectId
import os # Import the os module to access environment variables

# --- One-time Setup ---
nltk.download("punkt", quiet=True)
nltk.download("stopwords", quiet=True)

# Initialize Flask app
app = Flask(__name__)
CORS(app)  # Allow requests from your React frontend

# --- Database and Model Connection ---
# Get the MongoDB connection string from an environment variable
# Provide a default local connection string for development
MONGO_URI = os.environ.get("MONGO_URI", "mongodb://localhost:27017/")

try:
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    client = MongoClient(MONGO_URI)
    db = client["knowledge_base"]
    collection = db["Summaries"]
    # Test the connection
    client.server_info() 
    print("Successfully connected to models and database.")
except Exception as e:
    print(f"Error during initialization: {e}")

# --- Helper Functions ---

def serialize_document(doc):
    """Safely converts MongoDB document to a JSON-serializable format."""
    for key, value in doc.items():
        if isinstance(value, np.float32):
            doc[key] = float(value)
    if "_id" in doc and isinstance(doc["_id"], ObjectId):
        doc["_id"] = str(doc["_id"])
    return doc

def preprocess_query(query):
    """Preprocesses the user's search query."""
    query = query.lower().translate(str.maketrans("", "", string.punctuation))
    tokens = nltk.word_tokenize(query)
    stop_words = set(stopwords.words("english"))
    return [word for word in tokens if word not in stop_words and word.isalnum()]

def fetch_links_from_db(keywords, max_results=20):
    """Fetches documents from MongoDB that match any of the keywords."""
    matched_ids = set()
    matched_documents = []
    regex_pattern = "|".join(keywords)
    cursor = collection.find(
        {"$or": [
            {"annotations": {"$regex": regex_pattern, "$options": "i"}},
            {"summary": {"$regex": regex_pattern, "$options": "i"}}
        ]}
    ).limit(max_results)
    for doc in cursor:
        if doc['_id'] not in matched_ids:
            matched_documents.append(doc)
            matched_ids.add(doc['_id'])
    return matched_documents

# --- Ranking Logic Functions ---

def bm25_ranking(query, documents):
    """Ranks documents using BM25-like TF-IDF scores."""
    if not documents: return documents
    contents = [doc.get("summary", "") or doc.get("annotations", "") for doc in documents]
    vectorizer = TfidfVectorizer().fit(contents)
    query_vector = vectorizer.transform([query])
    document_vectors = vectorizer.transform(contents)
    scores = np.dot(document_vectors, query_vector.T).toarray().flatten()
    for i, doc in enumerate(documents):
        doc["bm25_score"] = scores[i]
    return documents

def vector_ranking(query, documents):
    """Ranks documents based on semantic vector similarity."""
    if not documents: return documents
    query_embedding = model.encode(query)
    for doc in documents:
        doc_text = doc.get("summary", "") or doc.get("annotations", "")
        doc_vector = model.encode(doc_text)
        similarity = np.dot(query_embedding, doc_vector) / (norm(query_embedding) * norm(doc_vector))
        doc["vector_score"] = float(similarity)
    return documents

def reciprocal_rank_fusion(documents, k=60):
    """Combines scores from different ranking methods."""
    if not documents: return []
    bm25_sorted = sorted(documents, key=lambda x: x.get("bm25_score", 0), reverse=True)
    vector_sorted = sorted(documents, key=lambda x: x.get("vector_score", 0), reverse=True)
    rrf_scores = defaultdict(float)
    for rank, doc in enumerate(bm25_sorted):
        rrf_scores[doc['_id']] += 1 / (k + rank + 1)
    for rank, doc in enumerate(vector_sorted):
        rrf_scores[doc['_id']] += 1 / (k + rank + 1)
    return sorted(documents, key=lambda x: rrf_scores[x['_id']], reverse=True)

# --- Main API Endpoint ---

@app.route("/rankDocuments", methods=["POST"])
def rank_documents_endpoint():
    data = request.get_json()
    query = data.get("query")
    if not query:
        return jsonify({"error": "Query is required"}), 400
    try:
        keywords = preprocess_query(query)
        documents = fetch_links_from_db(keywords)
        if not documents:
            return jsonify({"results": []})
        bm25_results = bm25_ranking(query, documents)
        vector_results = vector_ranking(query, bm25_results)
        final_results = reciprocal_rank_fusion(vector_results)
        serialized_results = [serialize_document(doc) for doc in final_results]
        return jsonify({"results": serialized_results[:10]})
    except Exception as e:
        print(f"An error occurred: {e}")
        return jsonify({"error": "An internal server error occurred."}), 500

# This part is for local development. Render will use Gunicorn to run the app.
if __name__ == "__main__":
    app.run(port=5000, debug=True)

