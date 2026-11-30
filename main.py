from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from agent import ask_agent

app = FastAPI(
    title="AI Credit Decisioning Agent API",
    description="Autonomous FinTech AI Agent combining AdaBoost Credit Scoring and Qwen 2.5 LLM.",
    version="1.0.0",
)


class DecisionRequest(BaseModel):
    query: str = Field(
        ...,
        min_length=5,
        description="Natural language credit application details",
        examples=[
            "Client is 28 years old, with an income of 400,000 AMD, and is requesting a loan of 3,000,000 AMD. Should we approve it?"
        ],
    )


class DecisionResponse(BaseModel):
    query: str
    decision: str


@app.get("/health", tags=["System"])
def health_check():
    """Health check endpoint for Docker and load balancers."""
    return {"status": "healthy", "model": "Qwen2.5-3B-Instruct + AdaBoost"}


@app.post("/evaluate", response_model=DecisionResponse, tags=["Credit Decisioning"])
def evaluate_application(request: DecisionRequest):
    """Evaluates a loan application using the autonomous AI agent."""
    try:
        result = ask_agent(request.query)
        return DecisionResponse(query=request.query, decision=result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Agent execution failed: {str(e)}")
