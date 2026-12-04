
import os

from pathlib import Path
from langchain_core.tools import tool
from langchain_community.document_loaders import (PyPDFLoader,TextLoader
)


# 1. Define upload folder
UPLOAD_FOLDER = Path("uploads/useruploads").resolve()


# 2. Create document reading tool
@tool
def document_tool(filename: str) -> str:
    """
    Read and extract text from a user-uploaded PDF or TXT file.
    Provide the filename of the uploaded document.
    """

    # Create full file path
    filepath = (UPLOAD_FOLDER / filename).resolve()

    # Prevent access outside the upload folder
    if filepath.parent != UPLOAD_FOLDER:
        return "Invalid file path."

    # Check whether file exists
    if not filepath.is_file():
        return "File not found."

    # Read PDF files
    if filepath.suffix.lower() == ".pdf":

        loader = PyPDFLoader(str(filepath))
        documents = loader.load()

    # Read TXT files
    elif filepath.suffix.lower() == ".txt":

        loader = TextLoader(
            str(filepath),
            encoding="utf-8"
        )
        documents = loader.load()

    else:
        return "Only PDF and TXT files are supported."

    # Extract text from documents
    extracted_text = "\n\n".join(
        doc.page_content for doc in documents
    )

    # Limit returned content
    return extracted_text[:6000]


# 3. Test the tool independently
if __name__ == "__main__":
    while True:

        filename = input(
            "\nEnter document filename (exit to stop): "
        )

        if filename.lower() == "exit":
            break

        result = document_tool.invoke({
            "filename": filename
        })

        print("\nExtracted Document Content:")
        print(result)
