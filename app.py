import requests
import streamlit as st

API_BASE = "http://127.0.0.1:8000"

st.set_page_config(page_title="Personal AI Assistant", page_icon="🤖", layout="wide")

if "messages" not in st.session_state:
    st.session_state.messages = []

if "session_id" not in st.session_state:
    st.session_state.session_id = "streamlit-session-1"


def stream_api_response(message: str, session_id: str):
    response = requests.post(
        f"{API_BASE}/chat/stream",
        json={"message": message, "session_id": session_id},
        stream=True,
        timeout=120,
    )
    response.raise_for_status()
    for chunk in response.iter_content(chunk_size=None, decode_unicode=True):
        if chunk:
            yield chunk


st.title("🤖 Personal AI Assistant")
st.caption("Memory-enabled assistant with tools, guardrails, and FastAPI streaming")

with st.sidebar:
    st.subheader("Settings")
    api_url = st.text_input("API Base URL", value=API_BASE)
    if api_url != API_BASE:
        API_BASE = api_url.rstrip("/")

    st.text_input("Session ID", key="session_id")

    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()

    st.markdown("---")
    st.markdown("### Sample prompts")
    st.markdown("- What is 500 * 1.18?")
    st.markdown("- What is the weather in Chennai?")
    st.markdown("- What is OceanLedger?")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

prompt = st.chat_input("Ask your assistant anything...")

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        try:
            full_response = st.write_stream(
                stream_api_response(prompt, st.session_state.session_id)
            )
        except requests.HTTPError as e:
            if e.response is not None:
                try:
                    detail = e.response.json().get("detail", str(e))
                except Exception:
                    detail = e.response.text or str(e)
            else:
                detail = str(e)
            full_response = f"Error: {detail}"
            st.error(full_response)
        except requests.RequestException:
            full_response = (
                "Error: Could not reach the FastAPI backend. "
                "Start it with `uvicorn api:app --reload`."
            )
            st.error(full_response)

    st.session_state.messages.append({"role": "assistant", "content": full_response})