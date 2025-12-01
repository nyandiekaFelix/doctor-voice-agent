from functools import lru_cache
from typing import Dict, List, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from .graph import GraphRunner
from .state import ConversationState, ConversationMessage, default_state

load_dotenv()


class ConversationMessageModel(BaseModel):
    role: str
    content: str


class ConversationStateModel(BaseModel):
    model_config = ConfigDict(extra="ignore")

    messages: List[ConversationMessageModel] = Field(default_factory=list)
    symptoms: str = ""
    triage_complete: bool = False
    is_existing_patient: bool = False
    eligibility_complete: bool = False
    preferred_slot: str = ""
    booking_complete: bool = False
    current_node: str = "triage"


class ChatRequest(BaseModel):
    text: str


class ChatResponse(BaseModel):
    reply: str
    state: ConversationStateModel


class Settings(BaseModel):
    openai_model: str = "gpt-4o-mini"


@lru_cache
def get_settings() -> Settings:
    return Settings()


app = FastAPI(title="Doctor Voice LangGraph API")
settings = get_settings()
runner = GraphRunner(model_name=settings.openai_model)
SESSION_STATE: ConversationState = default_state()


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    text = request.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="text must not be empty")
    global SESSION_STATE
    SESSION_STATE = runner.run_turn(SESSION_STATE, text)
    reply = SESSION_STATE.get("last_reply", "")
    state_payload = ConversationStateModel(**SESSION_STATE)
    return ChatResponse(reply=reply, state=state_payload)

