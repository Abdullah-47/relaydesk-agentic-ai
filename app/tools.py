"""Backend integration boundary: never expose service credentials to agent prompts."""
import httpx
from app.config import settings


class CRMTools:
    def __init__(self, client=None, base_url=None, token=None):
        # The demo service is local/explicitly configured, so don't inherit system proxies.
        self.client = client or httpx.Client(timeout=httpx.Timeout(5.0), trust_env=False)
        self.base_url = (base_url or settings.backend_url).rstrip("/")
        self.headers = {"X-Service-Token": token or settings.backend_token}

    def _call(self, method, path, **kwargs):
        response = self.client.request(method, self.base_url + path, headers=self.headers, **kwargs)
        response.raise_for_status()
        return response.json()

    def customer(self, customer_id):
        return self._call("GET", f"/customers/{customer_id}")

    def list_tickets(self, customer_id):
        return self._call("GET", f"/tickets/{customer_id}")

    def create_ticket(self, customer_id, category, summary, key):
        return self._call("POST", "/tickets", json={"customer_id":customer_id,
            "category":category, "summary":summary[:500], "idempotency_key":key})
