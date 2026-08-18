from sentence_transformers import SentenceTransformer

from vector_store import build_vector_store


# Load the embedding model
embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)


def retrieve_documents(
    query,
    index,
    chunks,
    top_k=3,
    max_distance=1.0
):
    """
    Retrieve the most relevant document chunks
    for a user query.
    """

    # Convert the user's question into an embedding
    query_embedding = embedding_model.encode(
        [query],
        convert_to_numpy=True
    )

    query_embedding = query_embedding.astype(
        "float32"
    )

    # Search the FAISS index
    distances, indices = index.search(
        query_embedding,
        top_k
    )

    results = []

    for distance, index_position in zip(
        distances[0],
        indices[0]
    ):

        # Ignore irrelevant results
        if distance <= max_distance:

            chunk = chunks[index_position]

            results.append(
                {
                    "text": chunk["text"],
                    "source": chunk["source"],
                    "page": chunk["page"],
                    "distance": float(distance)
                }
            )

    return results


if __name__ == "__main__":

    # Build vector store
    index, chunks = (
        build_vector_store()
    )

    question = (
        "How is Parkinson's disease diagnosed?"
    )

    results = retrieve_documents(
        question,
        index,
        chunks,
        top_k=3,
        max_distance=1.0
    )

    print("\nUser Question:")
    print(question)

    print("\nRetrieved Documents:")

    if not results:
        print(
            "No sufficiently relevant documents found."
        )

    for i, result in enumerate(results):

        print(
            f"\n--- Result {i + 1} ---"
        )

        print(
            "Distance:",
            result["distance"]
        )

        print(
            "Source:",
            result["source"]
        )

        print(
            "Page:",
            result["page"]
        )

        print("Content:")
        print(result["text"])