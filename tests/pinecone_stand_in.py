"""A local HTTP server that behaves like a Pinecone serverless index, for the real Pinecone SDK.

It follows https://docs.pinecone.io/guides/index-data/check-data-freshness: every write gets a log
sequence number (LSN), searches see a write only after a delay, and every search reports the newest
LSN it includes. It is simpler than the real service: for example, all searches agree on how far the
index is, which the documentation doesn't promise.
"""
import json
import threading
import time
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

from pinecone import Pinecone

from app.services.pinecone_writes import POOL_THREADS

_MAX_REQUEST_BYTES = 2 * 1024 * 1024
_IDS_PER_PAGE = 5


def _matches(metadata, condition):
    for key, wanted in condition.items():
        if key == "$and":
            ok = all(_matches(metadata, c) for c in wanted)
        elif key == "$or":
            ok = any(_matches(metadata, c) for c in wanted)
        else:
            operators = wanted if isinstance(wanted, dict) else {"$eq": wanted}
            ok = all(_compare(metadata.get(key), operator, value) for operator, value in operators.items())
        if not ok:
            return False
    return True


def _compare(actual, operator, value):
    if operator == "$exists":
        return (actual is not None) == value
    if actual is None:  # not documented for $nin, so assume the harder case
        return False
    return {"$eq": lambda: actual == value, "$in": lambda: actual in value, "$nin": lambda: actual not in value}[
        operator]()


class PineconeStandIn:
    def __init__(self):
        self.delay = 0.0  # seconds until the next writes are visible
        self.send_lsn = True
        self.failing_queries = 0
        self.error_status = 500
        self.hold = None  # requests whose body contains this text wait until `released` is set
        self.holding = threading.Event()
        self.released = threading.Event()
        self.queries = 0
        self._log = []  # (visible from, id, record or None if deleted); the LSN is the position, from 1
        self._lock = threading.Lock()

    def _write(self, changes):
        with self._lock:
            # Writes become visible in order, so one that was visible never disappears again.
            visible_from = max(time.monotonic() + self.delay, self._log[-1][0] if self._log else 0.0)
            self._log += [(visible_from, chunk_id, record) for chunk_id, record in changes]
            return {"x-pinecone-request-lsn": str(len(self._log))}

    def _visible(self):
        with self._lock:
            done = [entry for entry in self._log if entry[0] <= time.monotonic()]
        records = {chunk_id: record for _, chunk_id, record in done}
        return {i: r for i, r in records.items() if r is not None}, {"x-pinecone-max-indexed-lsn": str(len(done))}

    def catch_up(self):
        """Make everything visible now."""
        with self._lock:
            self._log = [(0.0, chunk_id, record) for _, chunk_id, record in self._log]

    def stored(self):
        """The text of everything written and not deleted, including what isn't visible yet."""
        records = {chunk_id: record for _, chunk_id, record in self._log}
        return sorted(r["metadata"]["text"] for r in records.values() if r is not None)

    def handle(self, path, query, raw):
        if len(raw) > _MAX_REQUEST_BYTES:
            return 400, {"code": 11, "message": "request too large", "details": []}, {}
        if self.hold and self.hold in raw.decode():
            self.holding.set()
            self.released.wait(timeout=30)
        body = json.loads(raw or "{}")
        if body.get("namespace") or query.get("namespace", [""])[0]:
            return 400, {"code": 3, "message": "the engine only uses the default namespace", "details": []}, {}
        if path == "/vectors/upsert":
            headers = self._write([(v["id"], v) for v in body["vectors"]])
            return 200, {"upsertedCount": len(body["vectors"])}, headers
        if path == "/vectors/delete":
            return 200, {}, self._write([(chunk_id, None) for chunk_id in body["ids"]])
        records, headers = self._visible()
        if path == "/vectors/list":
            ids = sorted(i for i in records if i.startswith(query["prefix"][0]))
            start = int(query.get("paginationToken", ["0"])[0])
            page = {"vectors": [{"id": i} for i in ids[start:start + _IDS_PER_PAGE]], "namespace": ""}
            if start + _IDS_PER_PAGE < len(ids):
                page["pagination"] = {"next": str(start + _IDS_PER_PAGE)}
            return 200, page, {}
        if path == "/query":
            self.queries += 1
            if self.failing_queries:
                self.failing_queries -= 1
                return self.error_status, {"code": 3, "message": "not now", "details": []}, {}
            found = [(sum(a * b for a, b in zip(r["values"], body["vector"])), i, r) for i, r in records.items()
                     if _matches(r["metadata"], body.get("filter") or {})]
            found.sort(key=lambda match: (-match[0], match[1]))
            matches = [{"id": i, "score": score, **({"metadata": r["metadata"]} if body.get("includeMetadata") else {})}
                       for score, i, r in found[:body["topK"]]]
            return 200, {"matches": matches, "namespace": ""}, headers
        return 404, {}, {}


@contextmanager
def pinecone_stand_in():
    """Yields the stand-in, and an index client from the real SDK that talks to it."""
    stand_in = PineconeStandIn()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _answer(self):
            url = urlsplit(self.path)
            raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            status, answer, headers = stand_in.handle(url.path, parse_qs(url.query), raw)
            payload = json.dumps(answer).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            for name, value in headers.items() if stand_in.send_lsn else ():
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(payload)

        do_GET = do_POST = _answer

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield stand_in, Pinecone(api_key="test").Index(host=f"http://127.0.0.1:{server.server_port}",
                                                       pool_threads=POOL_THREADS)
    finally:
        stand_in.released.set()
        server.shutdown()
        server.server_close()
