import os
from dotenv import load_dotenv

load_dotenv()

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
from guardrails import validate_input, validate_output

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
    safe_input = validate_input(message)

    config = {
        "configurable": {"thread_id": session_id},
        "run_name": "personal-assistant-chat",
        "tags": ["personal-assistant", "step-4-guardrails"],
        "metadata": {"session_id": session_id},
    }

    result = agent.invoke(
        {
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": safe_input},
            ]
        },
        config=config,
    )

    raw_output = result["messages"][-1].content
    return validate_output(raw_output)


if __name__ == "__main__":
    tracing_on = os.getenv("LANGSMITH_TRACING", "true") == "true"
    print("Personal AI Assistant - Step 4: Guardrails")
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

            try:
                response = chat(agent, user_input, session_id=session)
            except ValueError as e:
                response = f"Guardrail blocked input: {e}"

            print(f"\nAssistant: {response}\n")