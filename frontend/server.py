"""
Small web page for trying out hermes. Tokenizes here, the engine (serve.cpp) only sees token ids.

    .venv/bin/python frontend/server.py
    then open http://localhost:8000
"""
import argparse
import json
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BLOCK_SIZE = 1024  # the most tokens GPT-2 can see, prompt included
END_OF_TEXT = 50256


class Engine:
    """Runs serve in the background so that the weights are only loaded once"""

    def __init__(self, binary, weights, device):
        self.lock = threading.Lock()  # one generation at a time
        self.process = subprocess.Popen([binary, weights, device], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        if self.process.stdout.readline().strip() != b"ready":
            raise RuntimeError("the engine failed to start")

    def generate(self, tokens, count, temperature):
        """Yields each new token id as the engine prints it"""
        with self.lock:
            max_length = min(len(tokens) + count, BLOCK_SIZE)
            self.process.stdin.write(f"{temperature:.3f} {max_length} {' '.join(map(str, tokens))}\n".encode())
            self.process.stdin.flush()

            finished = False
            try:
                number = b""
                while True:
                    char = self.process.stdout.read(1)
                    if char == b"":
                        finished = True
                        raise RuntimeError("the engine stopped, check the terminal")
                    if char == b"\n":
                        finished = True
                        return
                    if char == b",":
                        yield int(number)
                        number = b""
                    else:
                        number += char
            finally:
                # the caller can stop early, but the engine still prints the rest of this answer
                if not finished:
                    self.process.stdout.readline()


def stream(engine, tokenizer, prompt, count, temperature):
    """Yields the messages sent to the page"""
    tokens = tokenizer.encode(prompt)
    if not tokens:
        yield {"error": "Type something first."}
        return
    if len(tokens) >= BLOCK_SIZE:
        yield {"error": f"That prompt is {len(tokens)} tokens, GPT-2 needs fewer than {BLOCK_SIZE}."}
        return

    generated = []
    sent = 0
    seconds = 0.0
    start = time.perf_counter()
    for token in engine.generate(tokens, count, temperature):
        seconds = time.perf_counter() - start
        if token == END_OF_TEXT:
            break
        generated.append(token)
        text = tokenizer.decode(generated)
        # a character can be split over several tokens, wait for the rest of it
        if not text.endswith("\ufffd"):
            yield {"text": text[sent:]}
            sent = len(text)
    yield {"done": True, "tokens": len(generated), "seconds": seconds}


def make_handler(engine, tokenizer):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path != "/":
                self.send_error(404)
                return
            page = (ROOT / "frontend" / "index.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(page)))
            self.end_headers()
            self.wfile.write(page)

        def do_POST(self):
            if self.path != "/generate":
                self.send_error(404)
                return
            try:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                prompt = str(body["prompt"])
                count = max(1, min(int(body["count"]), BLOCK_SIZE))
                temperature = max(0.0, min(float(body["temperature"]), 2.0))
            except (KeyError, TypeError, ValueError):
                self.send_error(400)
                return

            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.end_headers()
            messages = stream(engine, tokenizer, prompt, count, temperature)
            try:
                for message in messages:
                    self.send(message)
            except (BrokenPipeError, ConnectionResetError):
                pass  # the page was closed
            except RuntimeError as e:
                self.send({"error": str(e)})
            finally:
                messages.close()

        def send(self, message):
            self.wfile.write(json.dumps(message).encode() + b"\n")
            self.wfile.flush()

        def log_message(self, *args):
            pass

    return Handler


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", default=str(ROOT / "build" / "serve"))
    parser.add_argument("--weights", default=str(ROOT / "weights" / "weights.bin"))
    parser.add_argument("--device", default="cuda", choices=["cpu", "metal", "cuda"])
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    from transformers import AutoTokenizer  # slow to import, so not needed for --help
    tokenizer = AutoTokenizer.from_pretrained("gpt2")  # downloads the vocab the first time

    print("loading the model...")
    engine = Engine(args.binary, args.weights, args.device)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(engine, tokenizer))
    print(f"open http://localhost:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        engine.process.terminate()


if __name__ == "__main__":
    main()
