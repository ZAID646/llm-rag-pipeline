"""Example: Ingest a document and ask a question."""

import httpx

BASE_URL = "http://localhost:8000/api/v1"

# Ingest a text document
response = httpx.post(
    f"{BASE_URL}/ingest",
    json={"text": "The Eiffel Tower is located in Paris, France. It was built in 1889."},
)
print("Ingest:", response.json())

# Ask a question
response = httpx.post(
    f"{BASE_URL}/query",
    json={"question": "Where is the Eiffel Tower?"},
)
print("Query:", response.json()["answer"])
print("Sources:", response.json()["sources"])
