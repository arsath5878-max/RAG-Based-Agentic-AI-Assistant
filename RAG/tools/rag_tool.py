
import os
from dotenv import load_dotenv
load_dotenv()
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader
)

from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma

from langchain_core.tools import tool


# 1. Document folder
DOCUMENT_FOLDER = "knowledge_base"


# 2. Load documents
def load_documents():

    documents = []

    for filename in os.listdir(DOCUMENT_FOLDER):

        filepath = os.path.join(DOCUMENT_FOLDER, filename)

        if filename.endswith(".pdf"):

            loader = PyPDFLoader(filepath)

            documents.extend(loader.load())

        elif filename.endswith(".txt"):

            loader = TextLoader(filepath, encoding="utf-8")

            documents.extend(loader.load())

    if not documents:
        raise ValueError("No documents found!")

    return documents


# 3. Split documents
def split_documents(documents):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100
    )

    return splitter.split_documents(documents)


# 4. Create vector database
def create_vectorstore(chunks):
    
    embeddings = GoogleGenerativeAIEmbeddings(
        model="gemini-embedding-001",
        api_key=os.getenv("GOOGLE_API_KEY")
    )
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name="technical_knowledge"
    )

    return vectorstore


# 5. Initialize RAG database
documents = load_documents()

chunks = split_documents(documents)

vectorstore = create_vectorstore(chunks)


# 6. Create RAG tool

@tool
def rag_tool(question: str) -> str:
    """
    Search internal technical documentation.
    Use this tool for questions related to the knowledge base.
    """

    results = vectorstore.similarity_search_with_relevance_scores(
        question,
        k=4
    )

    # No documents retrieved
    if not results:
        return "NO_RELEVANT_INFORMATION"

    # Filter relevant chunks
    relevant_chunks = []

    for doc, score in results:

        print(f"Relevance score: {score:.3f}")

        if score >= 0.45:
            relevant_chunks.append(doc.page_content)

    # If no relevant chunks exist
    if not relevant_chunks:
        return "NO_RELEVANT_INFORMATION"

    context = "\n\n".join(relevant_chunks)

    return context



# 7. Test independently
if __name__ == "__main__":

    while True:

        question = input("\nAsk a question (exit to stop): ")

        if question.lower() == "exit":
            break

        result = rag_tool.invoke({
            "question": question
        })

        print("\nRetrieved Information:")
        print(result)
