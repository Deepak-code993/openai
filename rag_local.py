from google import genai
from google.genai import types
import numpy as np
from pathlib import Path

client = genai.Client()

# Read text
text = Path(__file__).resolve().with_name("file.txt").read_text(encoding="utf-8")

# Chunking
words = text.split()
chunks = [
    " ".join(words[i:i + 200])
    for i in range(0, len(words), 200)
]

if not chunks:
    raise ValueError("No readable text found in file.txt")

# Create embeddings using Gemini
def embed(text, task_type):
    result = client.models.embed_content(
        model="gemini-embedding-001",
        contents=text,
        config=types.EmbedContentConfig(task_type=task_type)
    )
    vector = np.array(result.embeddings[0].values)
    return vector / np.linalg.norm(vector)

vectors = np.array([
    embed(chunk, "RETRIEVAL_DOCUMENT")
    for chunk in chunks
])

while True:
    question = input("You: ").strip()

    if question.lower() == "exit":
        break
    if not question:
        continue

    # Retrieval
    query_vector = embed(question, "RETRIEVAL_QUERY")
    best_index = np.argmax(vectors @ query_vector)
    context = chunks[best_index]

    # Generation
    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=(
            f"Context: {context}\n\n"
            f"Question: {question}\n"
            "Answer using only the context. "
            "If information is missing, say so."
        )
    )

    print("AI:", response.text)