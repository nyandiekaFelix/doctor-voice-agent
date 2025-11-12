from typing import Dict, List, Optional, TypedDict


class ConversationMessage(TypedDict):
    role: str
    content: str


class ConversationState(TypedDict, total=False):
    messages: List[ConversationMessage]
    symptoms: str
    triage_complete: bool
    is_existing_patient: bool
    eligibility_complete: bool
    preferred_slot: str
    booking_complete: bool
    current_node: str
    last_reply: str


def default_state() -> ConversationState:
    return {
        "messages": [],
        "symptoms": "",
        "triage_complete": False,
        "is_existing_patient": False,
        "eligibility_complete": False,
        "preferred_slot": "",
        "booking_complete": False,
        "current_node": "triage",
        "last_reply": "",
    }


def append_message(state: ConversationState, role: str, content: str) -> None:
    state.setdefault("messages", []).append({"role": role, "content": content})

