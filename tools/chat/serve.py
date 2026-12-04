"""Serve the chat page and forward /v1/* to the local vLLM server, so the browser sees one origin.

vLLM 0.34 does not send CORS headers by default, so a page on another port cannot call it directly.
Usage: .venv\\Scripts\\python.exe tools\\chat\\serve.py   then open http://127.0.0.1:8090
"""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import sys
from urllib.error import HTTPError
from urllib.request import Request, urlopen

PAGE = Path(__file__).with_name("index.html")
UPSTREAM = "http://127.0.0.1:8000"
PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8090


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"  # close after each response, so streamed bodies need no length

    def log_message(self, fmt, *args):
        pass

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            body = PAGE.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path.startswith("/v1/"):
            self.forward()
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path.startswith("/v1/"):
            self.forward()
        else:
            self.send_error(404)

    def forward(self):
        length = int(self.headers.get("Content-Length") or 0)
        data = self.rfile.read(length) if length else None
        request = Request(UPSTREAM + self.path, data=data, method=self.command,
                          headers={"Content-Type": self.headers.get("Content-Type", "application/json")})
        try:
            upstream = urlopen(request, timeout=600)
        except HTTPError as error:
            upstream = error
        except OSError as error:
            self.send_error(502, f"vLLM not reachable: {error}")
            return
        with upstream:
            self.send_response(upstream.status if hasattr(upstream, "status") else upstream.code)
            self.send_header("Content-Type", upstream.headers.get("Content-Type", "application/json"))
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            try:
                while chunk := upstream.read1(65536) if hasattr(upstream, "read1") else upstream.read(65536):
                    self.wfile.write(chunk)
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass  # browser pressed "stop"


print(f"Chat page: http://127.0.0.1:{PORT}  (forwarding /v1 to {UPSTREAM})", flush=True)
ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
