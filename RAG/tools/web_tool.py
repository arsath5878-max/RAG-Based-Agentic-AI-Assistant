
from json import tool
from langchain_core.tools import tool

from dotenv import load_dotenv
from langchain_tavily import TavilySearch

# 1. Load API key from .env
load_dotenv()


# 2. Create Tavily search tool
web_search_tool = TavilySearch(
    max_results=3,
    topic="general"
)
@tool
def search_web(question: str) -> str:
    """
    Search the internet for information related to the user's question.
    Returns concise search results with titles and content.
    """

    result = web_search_tool.invoke({
        "query": question
    })

    search_results = []

    for item in result.get("results", []):

        title = item.get("title", "No title")
        content = item.get("content", "No content")

        content = content[:500]

        search_results.append(
            f"Title: {title}\nContent: {content}"
        )

    if not search_results:
        return "No relevant web results found."

    return "\n\n".join(search_results)


# 4. Test the tool independently
if __name__ == "__main__":

    while True:

        question = input("\nEnter your search question: ")

        if question.lower() == "exit":
            print("Exiting web search...")
            break

        result = search_web(question)

        print("\nWeb Search Results:")
        print(result)
