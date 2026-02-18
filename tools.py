import os
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

# ----------------------
# Existing Tools
# ----------------------

def check_balance(customer_id):
    return {
        "status": "success",
        "balance": "₹249",
        "validity": "3 days"
    }

def check_network(area_code):
    return {
        "status": "degraded",
        "reason": "Maintenance work",
        "expected_resolution": "24 hours"
    }

def recharge_status(customer_id):
    return {
        "status": "completed",
        "amount": "₹299",
        "date": "2 days ago"
    }

# ----------------------
# RAG Implementation
# ----------------------

class LocalRAG:
    def __init__(self):
        self.model = SentenceTransformer("all-MiniLM-L6-v2")
        self.index = None
        self.documents = []
        self._load_knowledge()

    def _load_knowledge(self):
        file_path = os.path.join("knowledge_base", "telecom_faq.txt")

        with open(file_path, "r") as f:
            text = f.read()

        self.documents = text.split("\n")
        embeddings = self.model.encode(self.documents)

        dimension = embeddings.shape[1]
        self.index = faiss.IndexFlatL2(dimension)
        self.index.add(np.array(embeddings))

    def search(self, query, top_k=2):
        query_embedding = self.model.encode([query])
        distances, indices = self.index.search(np.array(query_embedding), top_k)

        results = [self.documents[i] for i in indices[0]]
        return results


# Initialize once
rag_engine = LocalRAG()


def faq_search(query):
    results = rag_engine.search(query)

    return {
        "answer": " ".join(results)
    }

def escalate_ticket(customer_id, reason):
    return {
        "status": "ticket_created",
        "ticket_id": "TCKT1001",
        "reason": reason,
        "message": "Your issue has been escalated to our support team."
    }