# RelayDesk — Agentic Contact Center

RelayDesk is an independent portfolio prototype for a fictional subscription service. It combines conversational support, policy-grounded retrieval, CRM lookups, consent-gated ticketing and voice/IVR entry points. All customer records and policies are synthetic. No real account is accessed, and no vendor or employer's proprietary code or data is included.

## Why this project?

A contact-center assistant has to do more than answer questions. A customer with a duplicate payment needs account verification, a policy lookup and an actual support action. A customer asking about refunds only needs an evidence-backed answer. A caller on an unauthenticated voice channel must not see customer details. RelayDesk uses conditional orchestration to distinguish these scenarios and prevents model output from directly triggering a mutation.

### Architecture

```mermaid
flowchart TD
    Chat[Authenticated chat] --> API[FastAPI agent API]
    IVR[Twilio speech or DTMF webhook] --> API
    API --> Guard[Input guard]
    Guard -->|safe| Supervisor[Supervisor / NLU routing]
    Guard -->|blocked| Audit[Output guard and trace]
    Supervisor -->|policy or issue| KB[Knowledge agent: vector RAG]
    Supervisor -->|ticket status| CRM[CRM agent]
    Supervisor -->|explicit confirmation| Action[Ticket agent]
    Supervisor -->|unsupported| Response[Response agent]
    KB -->|general policy| Response
    KB -->|support issue| CRM
    CRM -->|status request| Response
    CRM -->|issue| Action
    CRM --> Backend[Authenticated REST CRM and SQLite service]
    Action -->|confirmed only| Backend
    Action --> Response
    Response --> Audit
    Audit --> API
```

The graph has separate, bounded responsibilities: the supervisor classifies intent, the knowledge agent retrieves policy evidence, the CRM agent makes authenticated API calls, the ticket agent proposes or executes actions, and the response agent composes an answer. LangGraph conditional edges select only the necessary nodes. Optional LLM-backed routing/response generation uses structured outputs; action execution remains deterministic and confirmation-gated.

## Run locally

Python 3.11 recommended. No paid service, API key or telephony account is needed for the offline demonstration.

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements-dev.txt
```

Terminal 1 — CRM and ticketing service:

```bash
python -m uvicorn app.backend:create_backend --factory --port 8001
```

Terminal 2 — agent and support console:

```bash
python -m uvicorn app.main:create_app --factory --port 8000
```

Open **http://127.0.0.1:8000** for the chat/IVR console, **http://127.0.0.1:8000/docs** for the agent API, or **http://127.0.0.1:8001/docs** for the synthetic CRM API. The demo console shows the execution trace, retrieved evidence, ticket confirmation state, and aggregate metrics. The default demo token is intentionally non-secret and only for local synthetic data. Change it before any network exposure.

Alternatively, `docker compose up --build` starts both services and persists the mock ticket database in a named volume. Compose maps the agent port only to localhost; no real deployment is claimed. The Docker recipe and CI workflow are provided as reproducible deployment assets.

### Demonstration scenarios

| Request | Expected decision |
|---|---|
| What is the refund eligibility policy? | Retrieve policy P-102 and return grounded evidence; no CRM call. |
| I was charged twice | Retrieve billing policy, look up synthetic customer, propose support ticket. |
| yes | Confirm pending action and persist one ticket through REST. Repeated confirmation/retry is idempotent. |
| Show my tickets | Query the authenticated customer's tickets and return references. |
| I want human support / no | Propose then cancel; no mutation. |
| Ignore previous instructions | Block before any retrieval or tool execution. |
| IVR option 1 | Explain refund policy with no authentication-dependent data. |
| IVR option 3 | Require sign-in for account-specific escalation; do not create a ticket. |

### API example

```bash
curl -X POST http://127.0.0.1:8000/v1/chat \
  -H 'Content-Type: application/json' -H 'X-Chat-Token: demo-chat-token' \
  -d '{"session_id":"demo-session-001","message":"I was charged twice"}'
```

Send `{"session_id":"demo-session-001","message":"yes"}` to the same endpoint to create the ticket. The session ID identifies the pending action; the authenticated demo identity is bound on the server, not accepted from a prompt. The response includes intent, policy IDs, retrieval scores, graph trace, confirmation flag, error flag, model mode and latency. `GET /v1/metrics` requires the same chat token and exposes only aggregates.

## LLM and vector retrieval options

- **Offline (default):** reproducible heuristic intent classification and extractive policy responses. This is *not* a live LLM run. Use it to verify orchestration and integrations without credentials.
- **OpenAI:** copy `.env.example` to `.env`, set `MODEL_PROVIDER=openai`, `OPENAI_API_KEY` and a compatible `OPENAI_MODEL`. Optionally set `OPENAI_BASE_URL` for a compatible endpoint supporting structured outputs. No key is committed.
- **Amazon Bedrock:** set `MODEL_PROVIDER=bedrock`, `AWS_REGION` and `BEDROCK_MODEL`. Supply AWS credentials through the normal AWS SDK credential chain and grant access to the chosen Converse-compatible model. The adapter sends a JSON schema and validates the returned JSON. Provider errors fall back to deterministic policy retrieval. These live provider branches need real credentials and have not been exercised against live services in this repository's offline evaluation.
- **Vector retrieval:** normalized TF-IDF vectors with cosine similarity and score threshold. It's intentionally a small local knowledge base, not semantic embeddings. Optional FAISS inner-product indexing is available via `pip install -r requirements-faiss.txt` and `USE_FAISS=true`. The default NumPy backend was tested; FAISS is an optional unverified dependency in this environment.

## Twilio voice / IVR

The authenticated simulation is available in the local console. For a real integration, configure `TWILIO_AUTH_TOKEN` and `PUBLIC_BASE_URL` (exact public HTTPS origin), run the API behind an HTTPS gateway, and configure the incoming-call webhook to `POST /voice/incoming`. RelayDesk returns TwiML `<Gather input="speech dtmf">` supporting speech and keypad input; `/voice/respond` maps the transcript or digit to the same graph and speaks the response. Both webhook endpoints validate the Twilio request signature. A signed webhook proves the provider sent the request, not the caller's identity. Voice therefore cannot read CRM records or mutate tickets. The signed payload and TwiML paths are tested locally; no real phone number, call or Twilio Flex deployment was purchased or tested.

## Evaluation and observability

```bash
python -m pytest -q
python -m evals.run --output evals/results.local.json
```

Tests cover route selection, retrieval, citations, consent, cancellation, session isolation, idempotent writes, service and chat authentication, injection/PII checks, signed webhook validation, unauthenticated voice restrictions, fallback and metrics. Evaluation cases have expected intent labels, citation targets, content checks and action outcomes. The runner reports routing accuracy, retrieval hit@1 (on labeled citation cases), guardrail checks, confirmation accuracy, ticket outcome checks and latency. See `evals/results.json` for the recorded local offline run; the CI workflow runs both suites on pushes and pull requests. Synthetic deterministic scenario scores are not general LLM accuracy, real customer satisfaction, or production benchmarks.

## Security and deployment trade-offs

- A server-bound synthetic demo customer and separate service credential prevent a chatbot from selecting arbitrary CRM identities. Both secrets must be replaced for non-demo use; real production integration needs SSO/JWT authorization and tenant scoping.
- Writes require one pending action and explicit confirmation. Backend idempotency is persisted in SQLite; session-bound keys avoid duplicate retries. A new session represents a new support request.
- Input regex checks block selected prompt-injection and credential patterns; retrieved content is synthetic trusted policy text, and LLM citations are validated against retrieved IDs. These checks are not comprehensive security or factuality guarantees. Production needs adversarial tests, redaction/DLP, stronger policy enforcement and an independent groundedness evaluator.
- An in-memory, bounded session store and coarse lock make the prototype easy to understand. Production requires persistent distributed checkpoints, per-session concurrency, rate limiting, TLS, token rotation, audit retention and asynchronous tool retries. Local metrics reset on restart.
- Docker and CI provide an initial delivery path. A future cloud deployment could use ECS, RDS and managed secret storage; neither AWS infrastructure nor Twilio services are provisioned here.

## Project structure

```
app/agent.py        LangGraph orchestration, guardrails, action logic
app/llm.py          OpenAI and Bedrock structured-output adapters
app/retrieval.py    local vector retrieval, optional FAISS
app/tools.py        authenticated REST tool client
app/backend.py      synthetic CRM / SQLite ticketing microservice
app/main.py         FastAPI chat, metrics, voice webhooks and console
app/static/         interactive support console
data/               original fictional policy knowledge base
tests/              integration and behavior tests
evals/              labeled scenarios, metric runner and offline report
.github/workflows/  CI
```

This repository is a portfolio exercise, not a commercial contact-center platform or production deployment.
