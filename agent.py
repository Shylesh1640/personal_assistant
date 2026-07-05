import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain.agents import create_agent
from langgraph.checkpoint.sqlite import SqliteSaver
from tools import calculator, get_weather, search_docs, ingest_docs

load_dotenv()
ingest_docs()

llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    api_key=os.getenv("GROQ_API_KEY"),
    temperature=0,
)

tool_list = [calculator, get_weather, search_docs]


def chat(agent, message: str, session_id: str = "default") -> str:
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