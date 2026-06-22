import os
import ast
import operator
import requests
from dotenv import load_dotenv
import chromadb
from sentence_transformers import SentenceTransformer
from langchain_core.tools import tool

load_dotenv()

DATA_DIR = "./data"
DOC_PATH = os.path.join(DATA_DIR, "your_docs.txt")
CHROMA_PATH = "./chroma_db"

os.makedirs(DATA_DIR, exist_ok=True)

if not os.path.exists(DOC_PATH):
    with open(DOC_PATH, "w", encoding="utf-8") as f:
        f.write("""OceanLedger is a blue carbon tracking platform.
It uses satellite data to measure mangrove ecosystems.
Blue carbon is carbon stored in coastal ecosystems.
LangSmith helps trace and debug LLM applications.
LangGraph helps build agent workflows with memory and tools.
RAG stands for Retrieval Augmented Generation.
""")

embed_model = SentenceTransformer("all-MiniLM-L6-v2")
chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)
collection = chroma_client.get_or_create_collection("personal_docs")


def ingest_docs():
    with open(DOC_PATH, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]

    if collection.count() == 0:
        embeddings = embed_model.encode(lines).tolist()
        collection.add(
            documents=lines,
            embeddings=embeddings,
            ids=[f"doc_{i}" for i in range(len(lines))]
        )
        print(f"[INFO] Ingested {len(lines)} chunks into ChromaDB.")
    else:
        print(f"[INFO] ChromaDB already has {collection.count()} chunks.")


@tool
def calculator(expression: str) -> str:
    """Safely evaluate a mathematical expression."""
    allowed = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.Pow: operator.pow,
        ast.USub: operator.neg,
    }

    def eval_node(node):
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.BinOp):
            return allowed[type(node.op)](eval_node(node.left), eval_node(node.right))
        if isinstance(node, ast.UnaryOp):
            return allowed[type(node.op)](eval_node(node.operand))
        raise ValueError(f"Unsupported: {type(node)}")

    try:
        tree = ast.parse(expression, mode="eval")
        result = eval_node(tree.body)
        return f"{expression} = {result}"
    except Exception as e:
        return f"Calculator error: {e}"


@tool
def get_weather(city: str) -> str:
    """Get weather for a city."""
    api_key = os.getenv("OPENWEATHER_API_KEY")
    if not api_key:
        try:
            r = requests.get(f"https://wttr.in/{city}?format=3", timeout=10)
            return r.text.strip()
        except Exception as e:
            return f"Weather error: {e}"

    try:
        url = f"http://api.openweathermap.org/data/2.5/weather?q={city}&appid={api_key}&units=metric"
        r = requests.get(url, timeout=10)
        data = r.json()
        if r.status_code == 200:
            return f"{city}: {data['main']['temp']}°C, {data['weather'][0]['description']}, Humidity: {data['main']['humidity']}%"
        return f"Weather error: {data.get('message', 'Unknown error')}"
    except Exception as e:
        return f"Weather error: {e}"


@tool
def search_docs(query: str) -> str:
    """Search the local knowledge base."""
    try:
        q_emb = embed_model.encode(query).tolist()
        res = collection.query(query_embeddings=[q_emb], n_results=3)
        docs = res["documents"][0]
        if not docs:
            return "No relevant documents found."
        return "\n\n".join(f"- {d}" for d in docs)
    except Exception as e:
        return f"Search error: {e}"


tools = [calculator, get_weather, search_docs]

if __name__ == "__main__":
    ingest_docs()
    print("--- Testing Tools ---")
    print(calculator.invoke("100 * 3.14"))
    print(get_weather.invoke("Chennai"))
    print(search_docs.invoke("What is OceanLedger?"))