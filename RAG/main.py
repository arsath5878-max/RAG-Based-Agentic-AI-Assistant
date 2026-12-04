
from langchain_core.messages import HumanMessage, SystemMessage

from langgraph.graph import StateGraph, START, END, MessagesState
from langgraph.prebuilt import ToolNode, tools_condition

# Import Gemini
from llm import gemini_llm, ollama_llm

# Import our three tools
from tools.rag_tool import rag_tool
from tools.web_tool import search_web
from tools.document_tool import document_tool


# 1. Collect all tools
tools = [
    rag_tool,
    search_web,
    document_tool
]


# Connect tools with both models / for fallback mechanism

gemini_with_tools = gemini_llm.bind_tools(tools)
ollama_with_tools = ollama_llm.bind_tools(tools)


# 3. Define agent node

# Agent node with model fallback

def call_model(state: MessagesState):

    try:

        # Try primary model - Gemini
        

        response = gemini_with_tools.invoke(
            state["messages"]
        )

        

    except Exception as gemini_error:

        # Gemini failed, switch to Ollama
        print("\n[WARNING] Gemini failed.")
        

        print("\n(fallback) Switching to Ollama...")

        try:

            response = ollama_with_tools.invoke(
                state["messages"]
            )

            print("[SUCCESS] Ollama responded.")

        except Exception as ollama_error:

            raise RuntimeError(
                "Both Gemini and Ollama failed."
            ) from ollama_error

    return {
        "messages": [response]
    }


# 4. Create LangGraph workflow
workflow = StateGraph(MessagesState)


# 5. Add nodes
workflow.add_node("agent", call_model)

workflow.add_node(
    "tools",
    ToolNode(tools)
)


# 6. Define edges
workflow.add_edge(START, "agent")

workflow.add_conditional_edges(
    "agent",
    tools_condition
)

workflow.add_edge("tools", "agent")


# 7. Compile workflow
app = workflow.compile()


# 8. CLI interface
if __name__ == "__main__":

    messages = [
        SystemMessage(
            content="""
            You are a helpful technical assistant.Use RAG to search internal knowledge.Use web search for current external information.Use Document Tool to read user-uploaded files.
            If a tool returns no useful information,explain that and use your general knowledgewhen appropriate.Give clear and concise answers.
            """
        )
    ]

    while True:

        question = input("\n User: ")

        if question.lower() == "exit":
            print("Agent stopped.")
            break

        messages.append(
            HumanMessage(content=question)
        )

        response = app.invoke({
            "messages": messages
        })

        messages = response["messages"]

        print("\nAI Agent:")
        print(messages[-1].content)
