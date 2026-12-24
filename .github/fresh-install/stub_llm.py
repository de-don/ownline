"""A stand-in OpenAI-compatible server for the fresh-install check: no key, no model, one fixed reply."""
import json
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        messages = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["messages"]
        russian = re.search("[а-яё]", messages[-1]["content"], re.IGNORECASE)
        reply = "Хорошо, спасибо." if russian else "All right, thank you."
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        event = {"choices": [{"delta": {"content": reply}}]}
        self.wfile.write(f"data: {json.dumps(event)}\n\ndata: [DONE]\n\n".encode())


ThreadingHTTPServer(("127.0.0.1", 8765), Handler).serve_forever()
