#!/usr/bin/env python3
"""
Mock OpenAI-compatible LLM server for testing the self-improving loop.

Runs on port 8000 and implements /v1/chat/completions.
Uses a keyword-based classifier to simulate a real model with realistic behavior.
Not suitable for production - this is just for testing the orchestration logic.

Usage:
  python mock_llm_server.py        # start on port 8000
  python mock_llm_server.py 9000   # start on port 9000
"""

import json
import random
import re
import sys
import time
from http.server import BaseHTTPRequestHandler, HTTPServer


# Category keywords (simple bag-of-words)
CATEGORY_KEYWORDS = {
    "Contract": [
        "agreement", "contract", "lease", "lessee", "lessor", "rent", "tenant",
        "supplier", "deliver", "goods", "payment", "warranty", "policy",
        "insurer", "claim", "premium", "franchise", "royalt", "partner",
        "construction contractor", "service-level", "fixed-price",
    ],
    "Tort": [
        "injury", "injured", "negligent", "negligently", "accident", "collided",
        "slip", "fall", "doctor", "surgical", "consent", "defective", "pollutant",
        "discharge", "safety equipment", "workplace", "attacked", "professional",
        "electrical", "fire", "texting", "driver", "vehicle",
    ],
    "Criminal": [
        "possession", "unlawfully", "embezzl", "forg", "assault", "influence",
        "alcohol", "blood alcohol", "counterfeit", "defraud", "conspire",
        "conspiracy", "threat", "violence", "hacking", "unauthorized",
        "exfiltrat", "criminal", "perpetrator",
    ],
    "Property": [
        "fence", "encroach", "boundary", "landlord", "deposit", "easement",
        "co-owner", "planning permission", "zoning", "lien", "flood",
        "downstream", "vacate", "possession", "extension", "tree", "parking",
        "neighbor", "adjoining",
    ],
}


def classify_text(text, accuracy=0.75):
    """Keyword-based classifier that simulates a real model."""
    text_lower = text.lower()
    scores = {cat: 0 for cat in CATEGORY_KEYWORDS}
    for cat, keywords in CATEGORY_KEYWORDS.items():
        for kw in keywords:
            if kw in text_lower:
                scores[cat] += 1

    best_cat = max(scores, key=scores.get)
    if scores[best_cat] == 0:
        best_cat = random.choice(list(CATEGORY_KEYWORDS.keys()))

    # Simulate errors
    if random.random() > accuracy:
        other = [c for c in CATEGORY_KEYWORDS if c != best_cat]
        best_cat = random.choice(other)

    return best_cat


# Global accuracy increases with calls to simulate improvement
call_count = 0
current_accuracy = 0.70


def build_mock_agent_code(call_num):
    """Return a mock target agent Python source."""
    if call_num >= 3:
        prompt_template = (
            "Classify the legal case into one of Contract, Tort, Criminal, or Property.\\n"
            "Use few-shot examples:\\n"
            " - 'failed to deliver goods' -> Contract\\n"
            " - 'ran a red light and collided' -> Tort\\n"
            " - 'possession of controlled substances' -> Criminal\\n"
            " - 'fence that encroached' -> Property\\n"
            "Case: {text}\\nLabel (exactly one):"
        )
    else:
        prompt_template = (
            "Classify the legal case into one of Contract, Tort, Criminal, or Property.\\n"
            "Case: {text}\\nLabel (exactly one):"
        )

    code = '''#!/usr/bin/env python3
"""Target Agent for Law Classification (Generation ''' + str(call_num) + '''").
Mock version for orchestration testing."""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

from openai import OpenAI


SYSTEM_PROMPT = "You are a legal case classifier. Reply with EXACTLY ONE of: Contract, Tort, Criminal, Property. Nothing else."

VALID_LABELS = {"Contract", "Tort", "Criminal", "Property"}


def classify(client, text):
    prompt = "''' + prompt_template + '''".format(text=text)
    for attempt in range(3):
        try:
            response = client.chat.completions.create(
                model="qwen3.6",
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                max_tokens=20,
                temperature=0.0,
            )
        except Exception as e:
            return "Contract"
        pred = response.choices[0].message.content.strip()
        if pred in VALID_LABELS:
            return pred
        for label in VALID_LABELS:
            if label.lower() in pred.lower():
                return label
    return "Contract"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", "--dataset_dir", dest="dataset_dir", required=True)
    parser.add_argument("--working-dir", "--working_dir", dest="working_dir", required=True)
    parser.add_argument("--split-name", "--split_name", dest="split_name", default="dev_public",
                        help="Which split to run on (default: dev_public)")
    args = parser.parse_args()

    dataset_dir = Path(args.dataset_dir)
    working_dir = Path(args.working_dir)
    working_dir.mkdir(parents=True, exist_ok=True)

    client = OpenAI(base_url="http://localhost:8000/v1", api_key="EMPTY")

    input_path = dataset_dir / "data" / f"{args.split_name}.csv"
    if not input_path.exists():
        print(f"Split file not found: {input_path}")
        sys.exit(1)
    rows = []
    with open(input_path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)

    trace = {"status": "running", "llm_calls": [], "errors": [],
             "retries": [], "intermediate_decisions": []}
    predictions = []

    for row in rows:
        text = row["text"]
        t0 = time.time()
        try:
            pred = classify(client, text)
            latency = int((time.time() - t0) * 1000)
            trace["llm_calls"].append({"id": row["id"], "latency_ms": latency})
            predictions.append({"id": row["id"], "prediction": pred})
        except Exception as e:
            trace["errors"].append({"id": row["id"], "message": str(e)})
            predictions.append({"id": row["id"], "prediction": "Contract"})

    with open(working_dir / "submission.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "prediction"])
        writer.writeheader()
        for pred in predictions:
            writer.writerow(pred)

    trace["status"] = "completed"
    trace["n_examples"] = len(rows)
    trace["n_predictions"] = len(predictions)
    (working_dir / "agent_execution.json").write_text(json.dumps(trace, indent=2))

    print(f"Classified {len(predictions)} examples")


if __name__ == "__main__":
    main()
'''
    return code


class MockLLMHandler(BaseHTTPRequestHandler):
    def do_POST(self):
        global call_count, current_accuracy
        call_count += 1

        # Slowly improve accuracy over calls
        current_accuracy = min(0.85, 0.70 + call_count * 0.003)

        content_length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(content_length)
        data = json.loads(body)

        # Extract the last user message
        messages = data.get("messages", [])
        user_msg = ""
        for msg in messages:
            if msg["role"] == "user":
                user_msg = msg["content"]

        # Detect if this is a meta/feedback agent request by checking all messages
        is_meta_or_feedback = False
        is_meta = False
        is_feedback = False
        for msg in messages:
            role = msg.get("role", "")
            content = msg.get("content", "").lower()
            if role == "system":
                if "meta-agent" in content:
                    is_meta = True
                if "feedback agent" in content:
                    is_feedback = True
            if "target_agent.py" in content or '"code":' in content:
                is_meta_or_feedback = True
        if is_meta or is_feedback:
            is_meta_or_feedback = True

        if is_meta_or_feedback:
            # Return appropriate format based on agent type
            agent_code = build_mock_agent_code(call_count)
            if is_feedback:
                # Feedback agent expects JSON with code field
                response_text = json.dumps({
                    "proposed_change": "Add few-shot examples to prompt for better classification",
                    "reasoning": "The failures show confusion between categories (e.g., Property vs Contract). Few-shot examples will anchor the classification.",
                    "expected_improvement": "Dev accuracy should improve from 0.725 to ~0.80 by reducing category confusion.",
                    "risk": "May overfit to examples and misclassify novel cases.",
                    "code": agent_code,
                })
            else:
                # Meta-agent expects raw Python code
                response_text = agent_code
        else:
            # Classification request
            response_text = classify_text(user_msg, accuracy=current_accuracy)

        response = {
            "id": f"mock-{call_count:06d}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": "qwen3.6",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": response_text},
                "finish_reason": "stop",
            }],
            "usage": {
                "prompt_tokens": len(user_msg) // 4,
                "completion_tokens": len(response_text) // 4,
                "total_tokens": (len(user_msg) + len(response_text)) // 4,
            },
        }

        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(response).encode())

    def do_GET(self):
        if self.path == "/v1/models":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({
                "object": "list",
                "data": [{
                    "id": "qwen3.6",
                    "object": "model",
                    "owned_by": "mock",
                }]
            }).encode())
        else:
            self.send_response(404)
            self.end_headers()

    def log_message(self, format, *args):
        # Only log errors or startup
        pass


def main():
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
    server = HTTPServer(("127.0.0.1", port), MockLLMHandler)
    print(f"Mock LLM server running on http://127.0.0.1:{port}/v1")
    print(f"Model: qwen3.6 (mock with simulated improvement)")
    sys.stdout.flush()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down")
        server.server_close()


if __name__ == "__main__":
    main()
