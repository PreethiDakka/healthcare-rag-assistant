import ollama


def ask_llm(question):
    response = ollama.chat(
        model="llama3.2:3b",
        messages=[
            {
                "role": "system",
                "content": """
You are an AI assistant specialized in Artificial Intelligence
and Natural Language Processing.

When discussing RAG in the context of AI, RAG means
Retrieval-Augmented Generation.

Give accurate, beginner-friendly explanations.
If you are unsure about something, say that you are unsure
instead of making up information.
"""
            },
            {
                "role": "user",
                "content": question
            }
        ]
    )

    return response["message"]["content"]


question = "What is RAG? Explain it in simple terms."
answer = ask_llm(question)

print("\nLLM Response:")
print(answer)