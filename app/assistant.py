import ollama

from vector_store import build_vector_store
from retriever import retrieve_documents
from tools import tools, run_tool


MODEL_NAME = "llama3.2:3b"

conversation_history = []

MAX_HISTORY = 6


def get_conversation_context():
    """
    Return recent conversation history as text.
    """

    if not conversation_history:
        return ""

    recent_history = conversation_history[-MAX_HISTORY:]

    history_text = []

    for message in recent_history:

        if message["role"] == "user":

            history_text.append(
                f"User: {message['content']}"
            )

        else:

            history_text.append(
                f"Assistant: {message['content']}"
            )

    return "\n".join(history_text)


def rewrite_question(question, conversation_context):
    """
    Rewrite a follow-up question into a standalone
    question using recent conversation context.
    """

    if not conversation_context:
        return question

    prompt = f"""
You rewrite follow-up questions so they can be understood
without conversation history.

Use the recent conversation to resolve references such as:
"it", "they", "that", "this", or "what about it".

Return ONLY the rewritten standalone question.

Do not answer the question.
Do not add explanations.

Recent conversation:
{conversation_context}

Current question:
{question}

Standalone question:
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

    rewritten_question = (
        response.message.content.strip()
    )

    return rewritten_question


def generate_rag_answer(
    question,
    retrieved_documents,
    conversation_context=""
):
    """
    Generate a grounded answer using retrieved
    healthcare documents.
    """

    if not retrieved_documents:

        return (
            "I couldn't find relevant information in the "
            "available healthcare documents."
        )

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

    context = "\n\n".join(context_parts)

    prompt = f"""
You are a healthcare information assistant.

Answer the user's question using ONLY the information
provided in the retrieved healthcare documents.

The recent conversation is provided only to help
understand context.

Rules:

1. Do not invent medical facts.

2. If the answer is not contained in the documents, say:
"I couldn't find that information in the provided documents."

3. Do not diagnose the user.

4. Do not provide personalized treatment recommendations.

5. Keep the answer clear and concise.

6. This is educational information and not professional
medical advice.

Recent Conversation:
{conversation_context}

Retrieved Healthcare Documents:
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


def generate_tool_answer(
    question,
    conversation_context=""
):
    """
    Handle questions that require a tool.
    """

    messages = [
        {
            "role": "system",
            "content": """
You are a healthcare assistant.

Use the available tools whenever a calculation,
measurement conversion, or other supported tool
operation is required.

You MUST use the exact result returned by the tool.

Do not recalculate, modify, or invent a different result.
"""
        }
    ]

    if conversation_context:

        messages.append(
            {
                "role": "system",
                "content":
                    f"Recent conversation:\n"
                    f"{conversation_context}"
            }
        )

    messages.append(
        {
            "role": "user",
            "content": question
        }
    )

    response = ollama.chat(
        model=MODEL_NAME,
        messages=messages,
        tools=tools
    )

    if not response.message.tool_calls:
        return response.message.content

    tool_call = response.message.tool_calls[0]

    tool_result = run_tool(tool_call)

    # Create a clear final prompt using the exact tool result
    final_prompt = f"""
The user asked:

{question}

The tool used was:

{tool_call.function.name}

The EXACT result returned by the Python tool is:

{tool_result}

Answer the user's question clearly using this exact result.

Do not change, recalculate, or invent another value.
"""

    final_response = ollama.chat(
        model=MODEL_NAME,
        messages=[
            {
                "role": "user",
                "content": final_prompt
            }
        ]
    )

    return final_response.message.content


def ask_assistant(question, index, chunks):
    """
    Main assistant function.

    Rewrites follow-up questions and routes
    requests between RAG and available tools.
    """

    conversation_context = (
        get_conversation_context()
    )

    # Rewrite follow-up questions
    standalone_question = rewrite_question(
        question,
        conversation_context
    )

    print(
        f"\nUnderstanding question as: "
        f"{standalone_question}"
    )

    # Decide whether the question should use
    # a Python tool or the RAG knowledge base.
    routing_response = ollama.chat(
        model=MODEL_NAME,
        messages=[
            {
                "role": "system",
                "content": """
You are a routing assistant.

Classify the user's question into exactly one category.

Respond with TOOL if the question requires:

- BMI calculation
- Weight conversion
- Unit conversion
- Mathematical calculation
- Any calculation or conversion that can be handled
  using one of the available tools

Respond with RAG if the question asks for:

- Healthcare information
- Parkinson's disease information
- Symptoms
- Diagnosis
- Treatment
- Lifestyle information
- Any factual information that should be searched
  in the healthcare knowledge base

For questions that do not clearly require a tool,
respond with RAG.

Return ONLY one word:

TOOL

or

RAG
"""
            },
            {
                "role": "user",
                "content": standalone_question
            }
        ]
    )

    route = (
        routing_response.message.content
        .strip()
        .upper()
    )

    # Tool route
    if route == "TOOL":

        return generate_tool_answer(
            standalone_question,
            conversation_context
        )

    # RAG route
    retrieved_documents = retrieve_documents(
        standalone_question,
        index,
        chunks,
        top_k=2,
        max_distance=1.0
    )

    return generate_rag_answer(
        standalone_question,
        retrieved_documents,
        conversation_context
    )


if __name__ == "__main__":

    print("Loading healthcare knowledge base...")

    index, chunks = build_vector_store()

    print("\nHealthcare AI Assistant")
    print("Type 'exit' to quit.")

    while True:

        question = input("\nYou: ")

        if question.lower() == "exit":

            print("Goodbye!")
            break

        answer = ask_assistant(
            question,
            index,
            chunks
        )

        print("\nAssistant:")
        print(answer)

        # Save conversation history
        conversation_history.append(
            {
                "role": "user",
                "content": question
            }
        )

        conversation_history.append(
            {
                "role": "assistant",
                "content": answer
            }
        )