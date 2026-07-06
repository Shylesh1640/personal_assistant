from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from agent import build_agent, chat, stream_chat

agent = None
memory_ctx = None


class ChatRequest(BaseModel):
    message: str
    session_id: str = "default"


@asynccontextmanager
async def lifespan(app: FastAPI):
    global agent, memory_ctx
    agent, memory_ctx = build_agent()
    yield
    if memory_ctx:
        memory_ctx.__exit__(None, None, None)


app = FastAPI(title="Personal Assistant API", lifespan=lifespan)


@app.get("/")
def root():
    return {"status": "ok", "message": "Personal Assistant API is running"}


@app.post("/chat")
def chat_endpoint(request: ChatRequest):
    try:
        response = chat(agent, request.message, session_id=request.session_id)
        return {
            "response": response,
            "session_id": request.session_id,
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/chat/stream")
def chat_stream_endpoint(request: ChatRequest):
    try:
        generator = stream_chat(agent, request.message, session_id=request.session_id)
        return StreamingResponse(generator, media_type="text/plain")
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))