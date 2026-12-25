
from pathlib import Path
from dotenv import load_dotenv
from groq import Groq

# Locate backend/.env
BACKEND_ROOT = Path(__file__).resolve().parents[2]

# Load environment variables
load_dotenv(BACKEND_ROOT / ".env")

# Initialize Groq client
client = Groq()

# Send a test request
response = client.chat.completions.create(
    model="openai/gpt-oss-120b",
    messages=[
        {
            "role": "user",
            "content": "Explain RAG in two simple sentences."
        }
    ],
    temperature=0.3
)

# Display response
print("\nGroq response:\n")
print(response.choices[0].message.content)
