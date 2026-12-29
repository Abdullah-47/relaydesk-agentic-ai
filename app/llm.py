"""Optional real LLM provider. Offline routing is explicit, not a simulated LLM call."""
import json
from typing import Literal

from pydantic import BaseModel
from app.config import settings

Intent = Literal["knowledge", "billing", "account", "technical", "human", "ticket_status", "unknown"]


class Route(BaseModel):
    intent: Intent


class GroundedReply(BaseModel):
    answer: str
    citations: list[str]


class Model:
    def __init__(self, provider=None):
        self.provider = provider or settings.model_provider
        if self.provider not in {"offline", "openai", "bedrock"}:
            raise ValueError("MODEL_PROVIDER must be offline, openai or bedrock")

    def structured(self, schema, system, prompt):
        if self.provider == "offline":
            raise RuntimeError("No LLM configured")
        if self.provider == "openai":
            from langchain_openai import ChatOpenAI
            from langchain_core.messages import HumanMessage, SystemMessage
            options = {"base_url":settings.openai_base_url} if settings.openai_base_url else {}
            result = ChatOpenAI(model=settings.openai_model, temperature=0, timeout=20, max_retries=1, **options).with_structured_output(schema).invoke([
                SystemMessage(content=system), HumanMessage(content=prompt)])
            return result
        import boto3
        from botocore.config import Config
        client = boto3.client("bedrock-runtime", region_name=settings.aws_region,
                              config=Config(connect_timeout=5, read_timeout=20, retries={"max_attempts":1}))
        response = client.converse(modelId=settings.bedrock_model,
            system=[{"text":system + " Return only JSON matching this schema: " + json.dumps(schema.model_json_schema())}],
            messages=[{"role":"user", "content":[{"text":prompt}]}],
            inferenceConfig={"temperature":0, "maxTokens":500})
        answer = "".join(p.get("text", "") for p in response["output"]["message"]["content"])
        return schema.model_validate_json(answer)
