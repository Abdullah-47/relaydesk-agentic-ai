import os
from pathlib import Path
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()
ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Settings:
    backend_url: str = os.getenv("BACKEND_URL", "http://127.0.0.1:8001")
    backend_token: str = os.getenv("BACKEND_TOKEN", "demo-service-token")
    chat_token: str = os.getenv("CHAT_TOKEN", "demo-chat-token")
    model_provider: str = os.getenv("MODEL_PROVIDER", "offline")
    openai_model: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    openai_base_url: str = os.getenv("OPENAI_BASE_URL", "")
    use_faiss: bool = os.getenv("USE_FAISS", "false").lower() == "true"
    bedrock_model: str = os.getenv("BEDROCK_MODEL", "anthropic.claude-3-haiku-20240307-v1:0")
    aws_region: str = os.getenv("AWS_REGION", "us-east-1")
    twilio_token: str = os.getenv("TWILIO_AUTH_TOKEN", "")
    public_base_url: str = os.getenv("PUBLIC_BASE_URL", "")
    db_path: str = os.getenv("CRM_DB", str(ROOT / "relaydesk.sqlite3"))
    demo_mode: bool = os.getenv("DEMO_MODE", "true").lower() == "true"


settings = Settings()
