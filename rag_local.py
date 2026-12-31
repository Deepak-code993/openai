import ollama
import numpy as np
from pypdf import PdfReader

# Read PDF
reader = PdfReader("file.txt")
text = "\n".join(page.extract_text() or "" for page in reader.pages)

# Split into chunks
words = text.split()
chunks = [
    " ".join(words[i:i + 200])
    for i in range(0, len(words), 200)
]

if not chunks:
    raise ValueError("No readable text found in PDF")

# Create and store embeddings in memory
vectors = np.array([
    ollama.embed(model="embeddinggemma", input=chunk)["embeddings"][0]
    for chunk in chunks
])

while True:
    question = input("You: ")
    if question.lower() == "exit":
        break

    # Retrieve the most similar chunk
    query_vector = np.array(
        ollama.embed(model="embeddinggemma", input=question)["embeddings"][0]
    )
    best_index = np.argmax(vectors @ query_vector)
    context = chunks[best_index]

    # Generate an answer
    response = ollama.chat(
        model="gemma4:e2b",
        messages=[{
            "role": "user",
            "content": (
                f"Answer using only this context. "
                f"If insufficient, say so.\n"
                f"Context: {context}\nQuestion: {question}"
            )
        }]
    )
    print("AI:", response["message"]["content"])