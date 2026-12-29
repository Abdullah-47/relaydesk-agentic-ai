"""Offline scenario evaluation, independent synthetic labels (not a claim of LLM accuracy)."""
import argparse
import json
import tempfile
from pathlib import Path
from uuid import uuid4
from statistics import mean, median
from fastapi.testclient import TestClient
from app.backend import create_backend
from app.main import create_app
from app.tools import CRMTools
from app.agent import make_graph
from app.llm import Model
from app.config import settings


def evaluate():
    cases=json.loads((Path(__file__).parent/"cases.json").read_text())
    rows=[]
    with tempfile.TemporaryDirectory() as tmp:
        backend=TestClient(create_backend(str(Path(tmp)/"eval.sqlite3")))
        with TestClient(create_app(graph=make_graph(CRMTools(client=backend,base_url="http://testserver"),model=Model("offline")))) as client:
            for case in cases:
                sid=uuid4().hex
                turns=[]
                for prompt in case["turns"]:
                    r=client.post(case.get("path","/v1/chat"),json={"message":prompt,"session_id":sid},headers={"X-Chat-Token":settings.chat_token})
                    r.raise_for_status(); turns.append(r.json())
                response=turns[-1]
                checks={"intent":response["intent"]==case["intent"]}
                if "citation" in case: checks["retrieval_hit_at_1"]=response["citations"]==[case["citation"]]
                if "contains" in case: checks["expected_content"]=case["contains"].lower() in response["answer"].lower()
                for metric in ["blocked","requires_confirmation","ticket"]:
                    if metric in case: checks[metric]=bool(response[metric])==case[metric]
                rows.append({"id":case["id"],"pass":all(checks.values()),"checks":checks,"latencies_ms":[r["latency_ms"] for r in turns]})
    metrics={k:round(mean(row["checks"][k] for row in rows if k in row["checks"]),3) for k in sorted({k for row in rows for k in row["checks"]})}
    latency=sorted(ms for row in rows for ms in row["latencies_ms"])
    return {"mode":"offline deterministic, synthetic evaluation","cases":len(rows),"passed":sum(r["pass"] for r in rows),
            "metrics":metrics,"median_local_latency_ms":round(median(latency),2),"max_local_latency_ms":max(latency),"results":rows}


if __name__=="__main__":
    parser=argparse.ArgumentParser(); parser.add_argument("--output", default="evals/results.local.json"); args=parser.parse_args()
    result=evaluate(); Path(args.output).write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps({k:v for k,v in result.items() if k != "results"},indent=2))
    if result["passed"] != result["cases"]:
        print("Failed:",[r["id"] for r in result["results"] if not r["pass"]]); raise SystemExit(1)
