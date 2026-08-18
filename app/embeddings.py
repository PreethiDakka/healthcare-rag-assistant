from sentence_transformers import SentenceTransformer


# Load the embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")


def create_embedding(text):
    """
    Convert text into a numerical vector.
    """
    embedding = model.encode(text)
    return embedding


if __name__ == "__main__":
    text = "Parkinson's disease can affect movement."
    
    vector = create_embedding(text)

    print("Original text:")
    print(text)

    print("\nEmbedding:")
    print(vector)

    print("\nEmbedding dimensions:")
    print(len(vector))