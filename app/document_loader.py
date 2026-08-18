from pathlib import Path
from pypdf import PdfReader


def load_text_file(file_path):
    """
    Load a plain text file.
    """

    with open(file_path, "r", encoding="utf-8") as file:
        text = file.read()

    return [
        {
            "text": text,
            "source": file_path.name,
            "page": None
        }
    ]


def load_pdf(file_path):
    """
    Extract text from every page of a PDF.
    """

    reader = PdfReader(file_path)

    documents = []

    for page_number, page in enumerate(reader.pages, start=1):

        text = page.extract_text()

        if text and text.strip():

            documents.append(
                {
                    "text": text.strip(),
                    "source": file_path.name,
                    "page": page_number
                }
            )

    return documents


def load_documents(directory):
    """
    Load all supported documents from a directory.
    """

    directory = Path(directory)

    documents = []

    for file_path in directory.iterdir():

        if file_path.suffix.lower() == ".txt":

            documents.extend(
                load_text_file(file_path)
            )

        elif file_path.suffix.lower() == ".pdf":

            documents.extend(
                load_pdf(file_path)
            )

    return documents


if __name__ == "__main__":

    project_root = Path(__file__).resolve().parent.parent

    documents_directory = (
        project_root
        / "data"
        / "documents"
    )

    documents = load_documents(
        documents_directory
    )

    print("Documents loaded:", len(documents))

    for document in documents:

        print("\nSource:", document["source"])
        print("Page:", document["page"])
        print("Characters:", len(document["text"]))