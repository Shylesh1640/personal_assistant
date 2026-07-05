import os
from dotenv import load_dotenv

load_dotenv()

# LangSmith tracing must be set BEFORE importing langchain/langgraph
os.environ["LANGSMITH_TRACING"] = os.getenv("LANGSMITH_TRACING", "true")
os.environ["LANGSMITH_API_KEY"] = os.getenv("LANGSMITH_API_KEY", "")
os.environ["LANGSMITH_PROJECT"] = os.getenv("LANGSMITH_PROJECT", "personal-assistant")
os.environ["LANGCHAIN_TRACING_V2"] = os.getenv("LANGSMITH_TRACING", "true")
os.environ["LANGCHAIN_API_KEY"] = os.getenv("LANGSMITH_API_KEY", "")
os.environ["LANGCHAIN_PROJECT"] = os.getenv("LANGSMITH_PROJECT", "personal-assistant")

from langchain_groq import ChatGroq
from langchain.agents import create_agent
from langgraph.checkpoint.sqlite import SqliteSaver
from tools import calculator, get_weather, search_docs, ingest_docs

ingest_docs()

llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    api_key=os.getenv("GROQ_API_KEY"),
    temperature=0,
)

tool_list = [calculator, get_weather, search_docs]

SYSTEM_PROMPT = (
    "You are a helpful personal assistant. Remember details the user tells you "
    "within the conversation and use tools when needed for math, weather, or "
    "document lookups. Be concise and friendly."
)


def chat(agent, message: str, session_id: str = "default") -> str:
    config = {
        "configurable": {"thread_id": session_id},
        "run_name": "personal-assistant-chat",
        "tags": ["personal-assistant", "step-3-tracing"],
        "metadata": {"session_id": session_id},
    }
    result = agent.invoke(
        {"messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": message},
        ]},
        config=config,
    )
    return result["messages"][-1].content


if __name__ == "__main__":
    tracing_on = os.getenv("LANGSMITH_TRACING", "true") == "true"
    print("Personal AI Assistant - Step 3: LangSmith Tracing")
    print(f"Tracing enabled: {tracing_on} | Project: {os.getenv('LANGSMITH_PROJECT')}")
    print("Type 'exit' to quit | Type 'new' for a new session\n")

    session = "session-1"

    with SqliteSaver.from_conn_string("memory.db") as memory:
        agent = create_agent(
            model=llm,
            tools=tool_list,
            checkpointer=memory,
        )

        while True:
            user_input = input("You: ").strip()
            if not user_input:
                continue
            if user_input.lower() == "exit":
                print("Goodbye!")
                break
            if user_input.lower() == "new":
                import time
                session = f"session-{int(time.time())}"
                print(f"[New session started: {session}]\n")
                continue

            response = chat(agent, user_input, session_id=session)
            print(f"\nAssistant: {response}\n")