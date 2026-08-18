import faiss
from pathlib import Path
from sentence_transformers import SentenceTransformer

from chunking import load_document, split_into_chunks
from vector_store import create_vector_store


# Load the embedding model
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")


def build_vector_store():
    """
    Load the document, split it into chunks,
    and create a FAISS vector store.
    """

    project_root = Path(__file__).resolve().parent.parent

    file_path = (
        project_root
        / "data"
        / "documents"
        / "parkinsons_info.txt"
    )

    text = load_document(file_path)

    chunks = split_into_chunks(text)

    index, embeddings = create_vector_store(chunks)

    return index, chunks


def retrieve_documents(query, index, chunks, top_k=2):
    """
    Find the most relevant chunks for a user query.
    """

    # Convert the query into an embedding
    query_embedding = embedding_model.encode(
        [query],
        convert_to_numpy=True
    )

    query_embedding = query_embedding.astype("float32")

    # Search FAISS
    distances, indices = index.search(
        query_embedding,
        top_k
    )

    results = []

    for distance, index_position in zip(
        distances[0],
        indices[0]
    ):
        results.append({
            "chunk": chunks[index_position],
            "distance": float(distance)
        })

    return results


if __name__ == "__main__":

    index, chunks = build_vector_store()

    question = "What are the common motor symptoms of Parkinson's disease?"

    results = retrieve_documents(
        question,
        index,
        chunks,
        top_k=2
    )

    print("\nUser Question:")
    print(question)

    print("\nRetrieved Documents:")

    for i, result in enumerate(results):

        print(f"\n--- Result {i + 1} ---")

        print("Distance:", result["distance"])

        print("Content:")
        print(result["chunk"])
        