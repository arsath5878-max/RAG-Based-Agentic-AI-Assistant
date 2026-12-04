
from dotenv import load_dotenv

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_ollama import ChatOllama

# Load environment variables
load_dotenv()


# 1. Primary LLM - Gemini
gemini_llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    
)


# 2. Backup LLM - Ollama
ollama_llm = ChatOllama(
    model="llama3.2:3b",
    
)
