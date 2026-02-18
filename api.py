from fastapi import FastAPI
from pydantic import BaseModel
from agent import BharatAgent
from typing import Dict
import uuid
from fastapi.responses import StreamingResponse
import asyncio
import json


app = FastAPI(
    title="BharatAssist AI Backend",
    description="Session-based Multi-step Agentic AI",
    version="2.0"
)

# In-memory session store
agents: Dict[str, BharatAgent] = {}


class QueryRequest(BaseModel):
    message: str
    session_id: str | None = None


class QueryResponse(BaseModel):
    response: str
    session_id: str


@app.get("/")
def root():
    return {"status": "BharatAssist backend running with sessions"}


@app.post("/chat", response_model=QueryResponse)
def chat(request: QueryRequest):

    # If no session_id provided → create one
    if not request.session_id:
        session_id = str(uuid.uuid4())
    else:
        session_id = request.session_id

    # If session doesn't exist → create new agent
    if session_id not in agents:
        agents[session_id] = BharatAgent()

    agent = agents[session_id]

    response = agent.handle_query(request.message)

    if not response:
        response = "I need more information to assist you."

    return QueryResponse(
        response=response,
        session_id=session_id
    )


@app.post("/chat/stream")
async def chat_stream(request: QueryRequest):

    # Session handling
    if not request.session_id:
        session_id = str(uuid.uuid4())
    else:
        session_id = request.session_id

    if session_id not in agents:
        agents[session_id] = BharatAgent()

    agent = agents[session_id]

    async def event_generator():

        response = agent.handle_query(request.message)

        if not response:
            response = "I need more information to assist you."

        # Stream word-by-word
        words = response.split()

        for word in words:
            yield f"data: {json.dumps({'token': word})}\n\n"
            await asyncio.sleep(0.05)

        # End event
        yield f"data: {json.dumps({'done': True, 'session_id': session_id})}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream"
    )