\# InsureIQ – Agentic RAG Insurance Assistant



InsureIQ is an AI-powered insurance policy assistant that uses Retrieval-Augmented Generation (RAG) and a LangGraph-based agent to answer questions about insurance policy documents.



It combines semantic retrieval, keyword search, reranking, and LLM-generated responses to help users understand complex insurance policy wording.



\## Features



\- \*\*Policy Q\&A:\*\* Ask natural-language questions about insurance policy documents.

\- \*\*Hybrid Retrieval:\*\* Combines FAISS vector search and BM25 keyword search using Reciprocal Rank Fusion.

\- \*\*Reranking:\*\* Uses a Cross-Encoder model to improve the relevance of retrieved passages.

\- \*\*Grounded Responses:\*\* Generates answers using retrieved policy evidence with page references.

\- \*\*Policy Summary:\*\* Generates an AI-powered summary of the uploaded policy.

\- \*\*Agentic Workflow:\*\* Uses LangGraph to classify queries and route them to the appropriate workflow.

\- \*\*Interactive UI:\*\* React-based interface for interacting with the assistant.

\- \*\*Docker Support:\*\* Containerized frontend and backend services.



\## Architecture



```text

&#x20;                User

&#x20;                 |

&#x20;                 v

&#x20;         React Frontend

&#x20;                 |

&#x20;                 v

&#x20;            FastAPI

&#x20;                 |

&#x20;                 v

&#x20;         LangGraph Agent

&#x20;                 |

&#x20;          Query Classification

&#x20;                 |

&#x20;         +-------+--------+

&#x20;         |                |

&#x20;         v                v

&#x20;     Policy Q\&A       Summary

&#x20;         |

&#x20;         v

&#x20;    Hybrid Retrieval

&#x20;         |

&#x20;    +----+-----+

&#x20;    |          |

&#x20;    v          v

&#x20;  FAISS       BM25

&#x20; Search      Search

&#x20;    |          |

&#x20;    +----+-----+

&#x20;         |

&#x20;         v

&#x20;  Reciprocal Rank Fusion

&#x20;         |

&#x20;         v

&#x20;     Cross-Encoder

&#x20;      Reranking

&#x20;         |

&#x20;         v

&#x20;   Relevant Passages

&#x20;         |

&#x20;         v

&#x20;      Groq LLM

&#x20;         |

&#x20;         v

&#x20;  Answer with Sources

```



\## Tech Stack



\*\*Backend\*\*

\- Python

\- FastAPI

\- LangGraph

\- Groq API



\*\*Retrieval \& Machine Learning\*\*

\- Sentence Transformers

\- FAISS

\- BM25

\- Cross-Encoder Reranking

\- PyTorch

\- NumPy



\*\*Frontend\*\*

\- React

\- Vite

\- Tailwind CSS

\- Lucide React



\*\*Infrastructure\*\*

\- Docker

\- Docker Compose

\- Git and GitHub



\## Project Structure



```text

InsureIQ/

├── backend/

│   ├── app/

│   │   ├── agent/

│   │   │   └── agent.py

│   │   ├── ingestion/

│   │   │   ├── pdf\_parser.py

│   │   │   ├── chunker.py

│   │   │   ├── generate\_embeddings.py

│   │   │   ├── semantic\_search.py

│   │   │   ├── faiss\_search.py

│   │   │   ├── bm25\_search.py

│   │   │   ├── hybrid\_search.py

│   │   │   ├── reranker.py

│   │   │   ├── rag\_pipeline.py

│   │   │   ├── evaluation\_dataset.py

│   │   │   └── evaluate\_rag.py

│   │   └── main.py

│   ├── requirements.txt

│   └── Dockerfile

├── frontend/

│   ├── src/

│   ├── package.json

│   └── Dockerfile

├── data/

├── docker-compose.yml

├── .dockerignore

└── README.md

```



\## Setup and Installation



\### Prerequisites



\- Python 3.11

\- Node.js and npm

\- Docker Desktop

\- A Groq API key



\### 1. Clone the repository



```bash

git clone https://github.com/YOUR\_USERNAME/InsureIQ.git

cd InsureIQ

```



\### 2. Configure the API key



Create a `.env` file inside the `backend/` directory:



```env

GROQ\_API\_KEY=your\_groq\_api\_key

```



Never commit your `.env` file or expose your API key publicly.



\### 3. Add policy documents



Place your own supported insurance policy PDF in:



```text

data/sample\_documents/

```



Generate the corresponding embeddings using the provided ingestion scripts before starting the backend. The generated embeddings should be saved in:



```text

data/processed/

```



The policy PDF and generated embeddings are intentionally excluded from this repository.



\### 4. Run using Docker



From the project root:



```bash

docker compose build

docker compose up

```



Access the application:



| Service | URL |

|---|---|

| Frontend | http://localhost:5173 |

| Backend API | http://localhost:8000 |

| API Documentation | http://localhost:8000/docs |



\## Retrieval Evaluation



The RAG retrieval pipeline was evaluated using a manually labelled dataset of 12 questions.



| Metric | Result |

|---|---:|

| Recall@3 | 0.667 |

| Mean Reciprocal Rank (MRR) | 0.667 |

| Successful retrieval cases | 8/12 |



These results represent an exploratory baseline on a small evaluation dataset, not a comprehensive benchmark.



\## Current Limitations



\- The current implementation is a prototype intended for experimentation and demonstration.

\- Policy summaries and generated answers may contain unsupported information and should be verified against the original policy wording.

\- Policy comparison is not yet implemented.

\- The current ingestion and retrieval setup is designed around the supplied policy data and requires embeddings to be regenerated for a different document.

\- The system does not replace professional insurance or legal advice.



\## Future Scope



\- Implement structured policy comparison.

\- Improve answer faithfulness and citation validation.

\- Expand the evaluation dataset and retrieval metrics.

\- Support multiple policies and document collections.



\## Author



\*\*Oindrila Singha\*\*



B.S. Mathematics and Computing  

Indian Institute of Technology Kharagpur

