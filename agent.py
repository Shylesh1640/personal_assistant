import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langgraph.prebuilt import create_react_agent
from langgraph.checkpoint.sqlite import SqliteSaver
from tools import tools, ingest_docs

import sqlite3

load_dotenv()

ingest_docs()

llm = ChatGroq(
    model="llama-3.1-8b-instant",
    api_key=os.getenv("GROQ_API_KEY"),
)

conn = sqlite3.connect("memory.db", check_same_thread=False)
memory = SqliteSaver(conn)

agent = create_react_agent(
    model=llm,
    tools=tools,
    checkpointer=memory,
)


def chat(message: str, session_id: str = "default") -> str:
    config = {"configurable": {"thread_id": session_id}}
    result = agent.invoke(
        {"messages": [{"role": "user", "content": message}]},
        config=config,
    )
    return result["messages"][-1].content


if __name__ == "__main__":
    print("Personal AI Assistant - Step 2: Agent with Memory")
    print("Type 'exit' to quit | Type 'new' for a new session\n")
    session = "session-1"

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
        response = chat(user_input, session_id=session)
        print(f"\nAssistant: {response}\n")
        