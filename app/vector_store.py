import json
from pathlib import Path

import faiss
from sentence_transformers import SentenceTransformer

from document_loader import load_documents
from chunking import create_all_chunks


embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DOCUMENTS_DIRECTORY = (
    PROJECT_ROOT / "data" / "documents"
)

INDEX_DIRECTORY = (
    PROJECT_ROOT / "data" / "index"
)

INDEX_FILE = (
    INDEX_DIRECTORY / "healthcare.index"
)

METADATA_FILE = (
    INDEX_DIRECTORY / "metadata.json"
)


def build_and_save_vector_store():
    """
    Load documents, create chunks, generate embeddings,
    build the FAISS index, and save everything to disk.
    """

    print("Building healthcare knowledge base...")

    documents = load_documents(
        DOCUMENTS_DIRECTORY
    )

    chunks = create_all_chunks(
        documents
    )

    texts = [
        chunk["text"]
        for chunk in chunks
    ]

    embeddings = embedding_model.encode(
        texts,
        convert_to_numpy=True
    )

    embeddings = embeddings.astype(
        "float32"
    )

    dimension = embeddings.shape[1]

    index = faiss.IndexFlatL2(
        dimension
    )

    index.add(embeddings)

    # Create index directory if needed
    INDEX_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True
    )

    # Save FAISS index
    faiss.write_index(
        index,
        str(INDEX_FILE)
    )

    # Save metadata/chunks
    with open(
        METADATA_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            chunks,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("Knowledge base saved successfully.")

    print(
        "Chunks:",
        len(chunks)
    )

    return index, chunks


def load_vector_store():
    """
    Load an existing FAISS index and metadata.
    """

    print(
        "Loading existing healthcare knowledge base..."
    )

    index = faiss.read_index(
        str(INDEX_FILE)
    )

    with open(
        METADATA_FILE,
        "r",
        encoding="utf-8"
    ) as file:

        chunks = json.load(
            file
        )

    return index, chunks


def build_vector_store():
    """
    Load an existing vector store if available.
    Otherwise, build and save a new one.
    """

    if (
        INDEX_FILE.exists()
        and METADATA_FILE.exists()
    ):

        return load_vector_store()

    return build_and_save_vector_store()


if __name__ == "__main__":

    index, chunks = build_vector_store()

    print(
        "\nVectors stored in FAISS:",
        index.ntotal
    )

    print(
        "Chunks loaded:",
        len(chunks)
    )

    print(
        "\nMetadata example:"
    )

    print(
        chunks[0]
    )