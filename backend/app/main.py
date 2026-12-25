
from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
from app.agent.agent import agent

app = FastAPI(
    title="InsureIQ API",
    description="Agentic RAG-powered Insurance Policy Assistant",
    version="1.0.0"
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Request format
class QueryRequest(BaseModel):
    query: str


# Health check
@app.get("/")
def home():
    return {
        "message": "Welcome to InsureIQ API",
        "status": "running"
    }


# Ask questions about the policy
@app.post("/ask")
def ask_policy(request: QueryRequest):
    result = agent.invoke({
        "query": request.query,
        "intent": "",
        "response": ""
    })

    return {
        "query": request.query,
        "intent": result["intent"],
        "answer": result["response"]
    }


# Summarize the policy
@app.post("/summarize")
def summarize_policy_endpoint():
    result = agent.invoke({
        "query": "Summarize this insurance policy",
        "intent": "",
        "response": ""
    })

    return {
        "answer": result["response"]
    }


# Compare policies
@app.post("/compare")
def compare_policies_endpoint():
    result = agent.invoke({
        "query": "Compare these two insurance policies",
        "intent": "",
        "response": ""
    })

    return {
        "answer": result["response"]
    }
