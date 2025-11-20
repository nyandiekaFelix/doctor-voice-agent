import json
from typing import Dict

from langchain.schema import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, StateGraph

from .state import ConversationState, append_message


def mock_existing_patient_check(text: str) -> bool:
    lowered = text.lower()
    if "existing" in lowered:
        return True
    if "return" in lowered or "follow up" in lowered:
        return True
    if "patient id" in lowered:
        return True
    return False


class GraphRunner:
    def __init__(self, model_name: str):
        self.llm = ChatOpenAI(model=model_name, temperature=0)
        self.graph = self._build_graph()

    def _build_graph(self):
        workflow = StateGraph(ConversationState)
        workflow.add_node("triage", self._triage_node)
        workflow.add_node("eligibility", self._eligibility_node)
        workflow.add_node("booking", self._booking_node)
        workflow.set_entry_point("triage")
        workflow.add_conditional_edges(
            "triage",
            lambda state: "eligibility" if state.get("triage_complete") else "triage",
            {"triage": "triage", "eligibility": "eligibility"},
        )
        workflow.add_conditional_edges(
            "eligibility",
            lambda state: "booking" if state.get("eligibility_complete") else "eligibility",
            {"eligibility": "eligibility", "booking": "booking"},
        )
        workflow.add_conditional_edges(
            "booking",
            lambda state: END if state.get("booking_complete") else "booking",
            {"booking": "booking", END: END},
        )
        workflow.add_edge("triage", END)
        workflow.add_edge("eligibility", END)
        workflow.add_edge("booking", END)
        return workflow.compile()

    def run_turn(self, state: ConversationState, user_text: str) -> ConversationState:
        append_message(state, "user", user_text)
        updated_state = self.graph.invoke(state)
        return updated_state

    def _triage_node(self, state: ConversationState) -> ConversationState:
        latest = state["messages"][-1]["content"] if state["messages"] else ""
        prompt = [
            SystemMessage(
                content="You are a medical intake assistant. Respond in JSON with keys complete (true or false), summary (string symptom summary), and reply (string response to patient). Mark complete true only if the user has described symptoms clearly enough for a clinician."
            ),
            HumanMessage(
                content=json.dumps(
                    {
                        "previous_summary": state.get("symptoms", ""),
                        "latest_input": latest,
                    }
                )
            ),
        ]
        result = self.llm.invoke(prompt)
        data = self._safe_json(result.content)
        summary = data.get("summary", latest)
        complete = bool(data.get("complete", False))
        reply = data.get("reply", "Please describe your symptoms in more detail.")
        state["symptoms"] = summary
        state["triage_complete"] = complete
        state["current_node"] = "triage"
        state["last_reply"] = reply
        append_message(state, "assistant", reply)
        return state

    def _eligibility_node(self, state: ConversationState) -> ConversationState:
        transcript = " ".join([m["content"] for m in state.get("messages", [])])
        existing = mock_existing_patient_check(transcript)
        state["is_existing_patient"] = existing
        state["eligibility_complete"] = True
        prompt = [
            SystemMessage(
                content="You are verifying whether the caller is an existing patient. Respond with a short sentence acknowledging their status and next steps."
            ),
            HumanMessage(
                content=json.dumps(
                    {
                        "existing_patient": existing,
                        "symptoms": state.get("symptoms", ""),
                    }
                )
            ),
        ]
        result = self.llm.invoke(prompt)
        reply = result.content.strip()
        state["current_node"] = "eligibility"
        state["last_reply"] = reply
        append_message(state, "assistant", reply)
        return state

    def _booking_node(self, state: ConversationState) -> ConversationState:
        latest = state["messages"][-1]["content"] if state["messages"] else ""
        slot = state.get("preferred_slot", "")
        if not slot:
            slot = self._extract_slot(latest)
        if slot:
            state["preferred_slot"] = slot
            state["booking_complete"] = True
            instruction = "Confirm the appointment time and express gratitude."
        else:
            state["booking_complete"] = False
            instruction = "Ask the user to share a preferred appointment time window."
        prompt = [
            SystemMessage(content=instruction),
            HumanMessage(
                content=json.dumps(
                    {
                        "latest_input": latest,
                        "preferred_slot": state.get("preferred_slot", ""),
                    }
                )
            ),
        ]
        result = self.llm.invoke(prompt)
        reply = result.content.strip()
        state["current_node"] = "booking"
        state["last_reply"] = reply
        append_message(state, "assistant", reply)
        return state

    def _extract_slot(self, text: str) -> str:
        if not text.strip():
            return ""
        prompt = [
            SystemMessage(
                content="Extract a preferred appointment time from the user's sentence. Respond in JSON with key slot (string) or empty string if unknown."
            ),
            HumanMessage(content=text),
        ]
        result = self.llm.invoke(prompt)
        data = self._safe_json(result.content)
        slot = data.get("slot", "")
        return slot.strip()

    def _safe_json(self, text: str) -> Dict:
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return {}

