from pathlib import Path

from document_loader import load_documents


def split_document_into_chunks(
    document,
    max_words=80,
    overlap_words=20
):
    """
    Split a document into smaller word-based chunks.

    Each chunk preserves source and page metadata.
    Consecutive chunks share overlapping words to
    preserve context between chunks.
    """

    text = document["text"]

    words = text.split()

    chunks = []

    start = 0

    while start < len(words):

        end = start + max_words

        chunk_words = words[start:end]

        if not chunk_words:
            break

        chunks.append(
            {
                "text": " ".join(chunk_words),
                "source": document["source"],
                "page": document["page"]
            }
        )

        # Stop if we reached the end
        if end >= len(words):
            break

        # Move forward while keeping overlap
        start = end - overlap_words

    return chunks


def create_all_chunks(documents):
    """
    Create chunks from all loaded documents.
    """

    all_chunks = []

    for document in documents:

        chunks = split_document_into_chunks(
            document,
            max_words=80,
            overlap_words=20
        )

        all_chunks.extend(chunks)

    return all_chunks


if __name__ == "__main__":

    project_root = (
        Path(__file__)
        .resolve()
        .parent
        .parent
    )

    documents_directory = (
        project_root
        / "data"
        / "documents"
    )

    documents = load_documents(
        documents_directory
    )

    chunks = create_all_chunks(
        documents
    )

    print(
        "Total chunks:",
        len(chunks)
    )

    for i, chunk in enumerate(
        chunks,
        start=1
    ):

        print(
            f"\n--- Chunk {i} ---"
        )

        print(
            "Source:",
            chunk["source"]
        )

        print(
            "Page:",
            chunk["page"]
        )

        print("Text:")

        print(chunk["text"])