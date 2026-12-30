from openai import OpenAI, RateLimitError

client = OpenAI()
store_id = "vs_6b354ab0b0188191ae60fd50f466cfda"

while True:
    question = input("You: ")

    if question.lower() == "exit":
        break

    try:
        response = client.responses.create(
            model="gpt-4.1-mini",
            instructions=(
                "Answer using the uploaded documents. "
                "If the answer is missing, say so."
            ),
            input=question,
            tools=[{
                "type": "file_search",
                "vector_store_ids": [store_id]
            }]
        )
    except RateLimitError as exc:
        print(f"OpenAI API rate limit or quota error: {exc}")
        print("Check your account billing and usage limits, then try again.")
        break

    print("AI:", response.output_text)