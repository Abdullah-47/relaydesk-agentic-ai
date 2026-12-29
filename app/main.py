"""FastAPI chat, authenticated webhook and voice/IVR entry points."""
import hmac
import logging
from pathlib import Path
from threading import Lock
from time import monotonic
from uuid import uuid4

from fastapi import FastAPI, Header, HTTPException, Request, Depends
from fastapi.responses import HTMLResponse, Response
from pydantic import BaseModel, Field
from twilio.request_validator import RequestValidator
from twilio.twiml.voice_response import VoiceResponse, Gather

from app.agent import make_graph, run_turn
from app.config import settings, ROOT
from app.tools import CRMTools

log = logging.getLogger("relaydesk")
MENU = {"1":"What is the refund policy?", "2":"How can I reset my password?", "3":"I want human support"}


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=1200)
    session_id: str = Field(default_factory=lambda:uuid4().hex, pattern=r"^[a-zA-Z0-9_-]{8,80}$")


def create_app(tools=None, graph=None, config=settings):
    graph = graph or make_graph(tools or CRMTools())
    api = FastAPI(title="RelayDesk Agentic Support", version="0.1.0")
    lock = Lock()
    sessions = {}
    created_ticket_ids = set()
    counters = {"turns":0, "blocked":0, "tool_errors":0, "tickets_created":0, "llm_turns":0, "total_latency_ms":0.0}

    def auth(x_chat_token: str = Header(default="")):
        if not hmac.compare_digest(x_chat_token, config.chat_token):
            raise HTTPException(401,"Invalid chat credentials")
        # Portfolio demo uses a single synthetic customer. Production must bind customer identity to SSO/JWT.
        return "C1001"

    if not config.demo_mode and (config.chat_token == "demo-chat-token" or config.backend_token == "demo-service-token"):
        raise ValueError("Set non-default service/chat tokens before disabling demo mode")

    def execute(message, sid, customer):
        key = (customer, sid)
        # Demo uses bounded, in-memory session state and sequential action execution.
        with lock:
            now = monotonic()
            for old in [k for k,v in sessions.items() if now-v["ts"] > 1800]:
                del sessions[old]
            if key not in sessions and len(sessions) >= 500:
                del sessions[min(sessions,key=lambda k:sessions[k]["ts"])]
            previous = sessions.get(key, {}).get("pending")
            state = run_turn(graph, message, customer, sid, previous)
            sessions[key] = {"pending":state.get("pending"),"ts":now}
            counters["turns"] += 1
            counters["blocked"] += int(state.get("blocked",False))
            counters["tool_errors"] += int(state.get("error",False))
            if state.get("ticket"):
                created_ticket_ids.add(state["ticket"]["ticket_id"])
                counters["tickets_created"] = len(created_ticket_ids)
            counters["llm_turns"] += int(state.get("model_used",False))
            counters["total_latency_ms"] += state["latency_ms"]
        log.info("support_turn intent=%s blocked=%s latency_ms=%s trace=%s", state.get("intent","blocked"), state.get("blocked",False), state["latency_ms"], state["trace"])
        return {"session_id":sid,"answer":state["reply"],"intent":state.get("intent","blocked"),
                "citations":state.get("citations",[]),"sources":[{k:d[k] for k in ("id","title","score")} for d in state.get("evidence",[])],
                "trace":state["trace"],"requires_confirmation":bool(state.get("pending")),"ticket":state.get("ticket"),
                "blocked":state.get("blocked",False),"error":state.get("error",False),"model_used":state.get("model_used",False),"latency_ms":state["latency_ms"]}

    @api.get("/health")
    def health(): return {"status":"ok","model_provider":config.model_provider,"demo_mode":config.demo_mode}

    @api.get("/", response_class=HTMLResponse)
    def home():
        if not config.demo_mode:
            return HTMLResponse("<h1>RelayDesk API</h1><p>Demo console disabled. See /docs.</p>")
        return (ROOT/"app"/"static"/"index.html").read_text(encoding="utf-8")

    @api.post("/v1/chat")
    def chat(req: ChatRequest, customer=Depends(auth)):
        return execute(req.message,req.session_id,customer)

    @api.get("/v1/metrics", dependencies=[Depends(auth)])
    def metrics():
        with lock:
            copy = dict(counters)
        copy["average_latency_ms"] = round(copy.pop("total_latency_ms")/max(copy["turns"],1),2)
        return copy

    @api.post("/v1/demo/ivr", dependencies=[Depends(auth)])
    def demo_ivr(req:ChatRequest):
        if not config.demo_mode: raise HTTPException(404)
        return execute(MENU.get(req.message,req.message),"ivr_"+req.session_id,None)

    async def voice_params(request):
        if not config.twilio_token or not config.public_base_url:
            raise HTTPException(503,"Twilio integration not configured")
        params = dict(await request.form())
        signature = request.headers.get("X-Twilio-Signature", "")
        url = config.public_base_url.rstrip("/") + request.url.path
        if request.url.query: url += "?" + request.url.query
        if not RequestValidator(config.twilio_token).validate(url,params,signature):
            raise HTTPException(403,"Invalid webhook signature")
        return params

    def twiml_menu():
        response = VoiceResponse()
        gather = Gather(input="speech dtmf", num_digits=1, timeout=5, speech_timeout="auto", action="/voice/respond", method="POST")
        gather.say("Welcome to RelayDesk. Press one for refunds, two for account reset, or three for human support. You can also say your question.")
        response.append(gather)
        response.say("No input received. Please use our support portal or call again.")
        return Response(str(response),media_type="application/xml")

    @api.post("/voice/incoming")
    async def incoming(request:Request):
        await voice_params(request)
        return twiml_menu()

    @api.post("/voice/respond")
    async def voice_respond(request:Request):
        params = await voice_params(request)
        text = MENU.get(params.get("Digits",""), str(params.get("SpeechResult","")))[:1200]
        # Caller ID is not authentication: no CRM access or ticket creation on this channel.
        response = VoiceResponse()
        if not text:
            response.say("I did not hear a supported request. Please try again.")
        else:
            result=execute(text,"voice_"+str(params.get("CallSid",uuid4().hex)),None)
            response.say(result["answer"][:900])
        response.say("For personal account support, sign in to the support portal. Thank you.")
        return Response(str(response),media_type="application/xml")

    return api
