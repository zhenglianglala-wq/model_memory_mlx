"""Loopback HTTP adapter for a locally run Coze workflow."""
import argparse
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from lab import FIELDS, ROUTE_MAPPING, ROUTE_SYSTEM, ROUTES, Memory, ask, load_generator

ROUTING_PAIRS = {(queue, priority) for queue, priority, _ in ROUTES.values()}


class DeliveryHandler(BaseHTTPRequestHandler):
    def respond(self, status, payload):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self.respond(200, {"status": "ready"})
        else:
            self.respond(404, {"error": "unknown endpoint"})

    def do_POST(self):
        required = {
            "/ask": ("customer", "question"),
            "/remember": ("customer", "field", "value"),
            "/forget": ("customer", "field"),
            "/route": ("ticket",),
        }
        if self.path not in required:
            self.respond(404, {"error": "unknown endpoint"})
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 16384:
                raise ValueError("invalid body size")
            fields = json.loads(self.rfile.read(size))
            if not isinstance(fields, dict) or any(
                not isinstance(fields.get(key), str) or not fields[key].strip()
                for key in required[self.path]
            ):
                raise ValueError("required nonempty fields: " + ", ".join(required[self.path]))
            if "field" in required[self.path] and fields["field"] not in FIELDS:
                raise ValueError("unknown memory field")
        except (ValueError, UnicodeError) as error:
            self.respond(400, {"error": str(error)})
            return

        try:
            self.respond(200, self.dispatch(fields))
        except OSError:
            self.respond(502, {"error": "model backend unavailable"})
        except (ValueError, TypeError):
            self.respond(502, {"error": "invalid model output"})

    def dispatch(self, fields):
        if self.path == "/route":
            response = self.server.generate([
                {"role": "system", "content": ROUTE_SYSTEM + ROUTE_MAPPING},
                {"role": "user", "content": fields["ticket"]},
            ])
            result = json.loads(response)
            if (not isinstance(result, dict) or result.keys() != {"queue", "priority"}
                    or any(not isinstance(value, str) for value in result.values())
                    or (result["queue"], result["priority"]) not in ROUTING_PAIRS):
                raise ValueError("invalid routing result")
            return result

        customer = fields["customer"]
        if self.path == "/ask":
            question = fields["question"]
            facts = self.server.memory.search(customer, question)
            return {"answer": ask(self.server.generate, question, facts)}
        self.server.memory.change(
            customer, fields["field"], fields["value"] if self.path == "/remember" else None,
        )
        return {"ok": True}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=("mlx", "ollama"), default="mlx")
    parser.add_argument("--model")
    parser.add_argument("--adapter")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--db", type=Path, default=Path("runs/service.sqlite"))
    args = parser.parse_args()
    if args.adapter and args.backend == "ollama":
        parser.error("--adapter 仅支持 MLX")
    args.db.parent.mkdir(parents=True, exist_ok=True)

    with HTTPServer(("127.0.0.1", args.port), DeliveryHandler) as server:
        server.memory = Memory(args.db)
        server.generate = load_generator(args)
        print(f"http://127.0.0.1:{server.server_port}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
