# Doctor Voice LangGraph Backend

FastAPI backend exposing a LangGraph workflow for a Doctor Voice agent. The graph enforces the order Triage → Eligibility → Booking and uses OpenAI for natural language handling.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export OPENAI_API_KEY=your_key
uvicorn app.main:app --reload
```

## API

POST `/chat`

```json
{
  "text": "I have a sore throat and mild fever."
}
```

Response contains the assistant reply and current state. Continue calling the endpoint with additional user text to progress through the workflow.

