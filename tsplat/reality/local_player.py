"""Serve this offline replay on an ephemeral loopback port using only Python's standard library."""

import sys
import webbrowser
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


class Handler(SimpleHTTPRequestHandler):
    def send_head(self):
        path = Path(self.translate_path(self.path))
        root = Path(self.directory)
        if path == root:
            self.path = "/index.html"
        elif not path.resolve().is_relative_to(root) or not path.is_file():
            self.send_error(404)
            return None
        return super().send_head()

    def log_message(self, *_):
        pass


class Server(ThreadingHTTPServer):
    request_queue_size = 32

    def handle_error(self, request, client_address):
        if not isinstance(sys.exc_info()[1], (BrokenPipeError, ConnectionResetError, ConnectionAbortedError)):
            super().handle_error(request, client_address)


def main():
    directory = Path(__file__).resolve().parent
    with Server(("127.0.0.1", 0), partial(Handler, directory=str(directory))) as server:
        url = f"http://127.0.0.1:{server.server_port}/"
        print(f"Reality View  •  {url}\nKeep this window open. Press Control-C to close.", flush=True)
        if "--no-browser" not in sys.argv:
            webbrowser.open(url)
        server.serve_forever()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nViewer stopped.")
