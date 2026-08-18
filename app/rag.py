import ollama

from retriever import retrieve_documents
from vector_store import build_vector_store


MODEL_NAME = "llama3.2:3b"


def generate_answer(
    question,
    retrieved_documents
):
    """
    Generate a grounded answer using
    retrieved healthcare documents.
    """

    if not retrieved_documents:

        return (
            "I couldn't find relevant information "
            "in the provided healthcare documents."
        )

    # Build context for the LLM
    context_parts = []

    for i, document in enumerate(
        retrieved_documents,
        start=1
    ):

        source = document["source"]
        page = document["page"]

        if page is not None:
            source_info = (
                f"{source}, page {page}"
            )
        else:
            source_info = source

        context_parts.append(
            f"[Source {i}: {source_info}]\n"
            f"{document['text']}"
        )

    context = "\n\n".join(
        context_parts
    )

    prompt = f"""
You are a healthcare information assistant.

Answer the user's question using ONLY the
provided context.

Rules:

1. Do not invent medical information.
2. If the answer is not present in the context,
   say that you could not find the answer.
3. Keep the answer concise and clear.
4. Do not diagnose the user.
5. Do not recommend personalized treatment.
6. Mention the relevant source numbers in your answer
   when appropriate.
7. This is educational information, not medical advice.

Context:

{context}

User Question:

{question}

Answer:
"""

    response = ollama.chat(
        model=MODEL_NAME,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    return response.message.content


if __name__ == "__main__":

    # Build the knowledge base
    index, chunks = (
        build_vector_store()
    )

    question = (
        "What are the common motor symptoms "
        "of Parkinson's disease?"
    )

    # Retrieve relevant documents
    retrieved_documents = retrieve_documents(
        question,
        index,
        chunks,
        top_k=3,
        max_distance=1.0
    )

    # Generate grounded answer
    answer = generate_answer(
        question,
        retrieved_documents
    )

    print("\nUser Question:")
    print(question)

    print("\nGenerated Answer:")
    print(answer)

    print("\nSources:")

    if not retrieved_documents:

        print("No sources found.")

    else:

        for i, document in enumerate(
            retrieved_documents,
            start=1
        ):

            print(
                f"{i}. {document['source']}"
            )

            if document["page"] is not None:

                print(
                    f"   Page: {document['page']}"
                )