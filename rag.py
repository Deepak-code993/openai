from openai import OpenAI

client = OpenAI()

store = client.vector_stores.create(name="My Knowledge Base")

with open("file.txt", "rb") as file:
    client.vector_stores.files.upload_and_poll(
        vector_store_id=store.id,
        file=file
    )

print("Vector store ID:", store.id)