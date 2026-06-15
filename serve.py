"""
serve.py
========
Launcher for the QPUF-Persona browser console.

Serves this folder over http://localhost:<port> and opens the console in your
browser. Use this instead of double-clicking the .html file: opening via file://
makes the browser block the connection to Ollama (so CHAT won't work), while
serving over http://localhost does not.

Usage (Windows / macOS / Linux):
    python serve.py
    python serve.py --port 8000      # use a different port
    python serve.py --no-browser     # don't open the browser automatically

For CHAT you also need Ollama running:
    ollama serve
If CHAT won't connect, start Ollama with cross-origin requests allowed:
    (Windows)  set OLLAMA_ORIGINS=*
               ollama serve
"""

import argparse
import http.server
import socketserver
import threading
import webbrowser
from functools import partial
from pathlib import Path

CONSOLE = "qpuf_persona_console.html"
DEFAULT_PORT = 8742


def main():
    ap = argparse.ArgumentParser(
        description="Serve the QPUF-Persona console and open it in a browser.")
    ap.add_argument("--port", type=int, default=DEFAULT_PORT,
                    help=f"Port to serve on (default {DEFAULT_PORT})")
    ap.add_argument("--no-browser", action="store_true",
                    help="Do not open the browser automatically")
    args = ap.parse_args()

    root = Path(__file__).parent.resolve()
    if not (root / CONSOLE).exists():
        print(f"[ERROR] {CONSOLE} not found next to serve.py ({root}).")
        return

    url = f"http://localhost:{args.port}/{CONSOLE}"
    handler = partial(http.server.SimpleHTTPRequestHandler, directory=str(root))

    try:
        httpd = socketserver.TCPServer(("127.0.0.1", args.port), handler)
    except OSError as e:
        print(f"[ERROR] Could not bind port {args.port}: {e}")
        print(f"        Try another port:  python serve.py --port 8000")
        return

    print("=" * 58)
    print("  QPUF-Persona console")
    print(f"  Serving : {root}")
    print(f"  URL     : {url}")
    print("  CHAT requires Ollama  (run: ollama serve)")
    print("  Ctrl+C to stop")
    print("=" * 58)

    if not args.no_browser:
        threading.Timer(0.7, lambda: webbrowser.open(url)).start()

    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
