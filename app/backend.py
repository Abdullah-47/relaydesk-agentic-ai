"""Synthetic CRM and ticketing service with authenticated REST and SQLite."""
import hmac
import sqlite3
from contextlib import closing
from fastapi import FastAPI, Header, HTTPException, Depends
from pydantic import BaseModel, Field
from app.config import settings


CUSTOMERS = {
    "C1001": {"name":"Demo Customer A", "plan":"Pro", "status":"active", "latest_charge":"INR 799", "duplicate_charge":True},
    "C1002": {"name":"Demo Customer B", "plan":"Basic", "status":"active", "latest_charge":"INR 299", "duplicate_charge":False},
}


class TicketRequest(BaseModel):
    customer_id: str
    category: str = Field(pattern=r"^(billing|account|technical|human)$")
    summary: str = Field(min_length=1, max_length=500)
    idempotency_key: str = Field(min_length=8, max_length=100)


def create_backend(db_path=None, token=None):
    db_path = db_path or settings.db_path
    token = token or settings.backend_token
    api = FastAPI(title="RelayDesk CRM + Ticketing")

    def connect():
        db = sqlite3.connect(db_path, timeout=5)
        db.row_factory = sqlite3.Row
        return db

    with closing(connect()) as db:
        db.execute("""CREATE TABLE IF NOT EXISTS tickets (
            id INTEGER PRIMARY KEY AUTOINCREMENT, customer_id TEXT, category TEXT,
            summary TEXT, idempotency_key TEXT UNIQUE, status TEXT DEFAULT 'open')""")
        db.commit()

    def authenticate(x_service_token: str = Header(default="")):
        if not hmac.compare_digest(x_service_token, token):
            raise HTTPException(401, "Invalid service credentials")

    @api.get("/health")
    def health():
        return {"status":"ok"}

    @api.get("/customers/{customer_id}", dependencies=[Depends(authenticate)])
    def customer(customer_id: str):
        if customer_id not in CUSTOMERS:
            raise HTTPException(404, "Customer not found")
        return {"customer_id":customer_id, **CUSTOMERS[customer_id]}

    @api.get("/tickets/{customer_id}", dependencies=[Depends(authenticate)])
    def tickets(customer_id: str):
        with closing(connect()) as db:
            return [dict(r) for r in db.execute("SELECT id, category, summary, status FROM tickets WHERE customer_id=?", (customer_id,))]

    @api.post("/tickets", dependencies=[Depends(authenticate)])
    def create_ticket(ticket: TicketRequest):
        if ticket.customer_id not in CUSTOMERS:
            raise HTTPException(404, "Customer not found")
        with closing(connect()) as db:
            db.execute("INSERT OR IGNORE INTO tickets(customer_id,category,summary,idempotency_key) VALUES (?,?,?,?)",
                       (ticket.customer_id, ticket.category, ticket.summary, ticket.idempotency_key))
            row = db.execute("SELECT * FROM tickets WHERE idempotency_key=?", (ticket.idempotency_key,)).fetchone()
            if row["customer_id"] != ticket.customer_id or row["category"] != ticket.category:
                raise HTTPException(409, "Idempotency key conflict")
            db.commit()
            return {"ticket_id":f"RD-{row['id']:05d}", "status":row["status"], "category":row["category"]}

    return api


# Uvicorn factory mode avoids creating the demo database during import.
