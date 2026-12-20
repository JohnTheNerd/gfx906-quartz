"""Opt-in Brave search. The inference server and loopback API share one quota."""
import hmac
import http.client
import json
import os
import re
import threading
import time
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit
from uuid import uuid4


class SearchError(Exception):
    """A public tool error code. Never pass through upstream error bodies."""


def domains(values):
    if not isinstance(values, list) or len(values) > 100:
        raise ValueError("expected a list of up to 100 domains")
    out = []
    for value in values:
        if not isinstance(value, str) or not re.fullmatch(r"[a-zA-Z0-9.-]+(?:/[^\s?#]*)?", value):
            raise ValueError("expected a bare domain with an optional path")
        host, _, path = value.partition("/")
        if any(not label for label in host.split(".")):
            raise ValueError("invalid domain")
        out.append((host.lower(), "/" + path))
    return out


class Brave:
    def __init__(self, key, limit=8, count=8, rpm=60, context=False):
        if not 1 <= limit <= 100 or not 1 <= count <= 20 or rpm < 1:
            raise ValueError("expected QZ_SEARCH_MAX_USES 1..100, QZ_SEARCH_RESULTS 1..20 and positive QZ_SEARCH_RPM")
        self.key, self.limit, self.count, self.rpm = key, limit, count, rpm
        self.context = context
        self.lock = threading.Lock()
        self.requests = self.failures = 0
        self.elapsed = 0.0
        self.recent = []
        self.history = OrderedDict()

    @classmethod
    def configured(cls):
        if os.getenv("QZ_WEB_SEARCH", "0") in ("", "0"):
            return None
        if os.getenv("QZ_SEARCH_PROVIDER", "brave") != "brave":
            raise ValueError("only QZ_SEARCH_PROVIDER=brave is supported")
        path = os.getenv("QZ_BRAVE_API_KEY_FILE")
        if path:
            with open(path, encoding="ascii") as f:
                key = f.readline().strip()
        else:
            key = os.getenv("BRAVE_API_KEY", "").strip()
        if not key or not key.isascii() or not key.isprintable():
            raise ValueError("set QZ_BRAVE_API_KEY_FILE or BRAVE_API_KEY to enable web search")
        return cls(key, int(os.getenv("QZ_SEARCH_MAX_USES", "8")), int(os.getenv("QZ_SEARCH_RESULTS", "8")),
                   int(os.getenv("QZ_SEARCH_RPM", "60")), os.getenv("QZ_SEARCH_CONTEXT") == "1")

    def stats(self):
        with self.lock:
            return dict(requests=self.requests, failures=self.failures, total_seconds=round(self.elapsed, 3))

    def _post(self, params, context):
        # Fixed origin, no redirects and no client-supplied headers.
        conn = http.client.HTTPSConnection("api.search.brave.com", timeout=12)
        try:
            path = "/res/v1/llm/context" if context else "/res/v1/web/search"
            conn.request("POST", path, json.dumps(params), {"Content-Type": "application/json",
                         "Accept": "application/json", "X-Subscription-Token": self.key})
            response = conn.getresponse()
            if response.status != 200:
                raise SearchError("unavailable")
            return json.loads(response.read(4 << 20))
        finally:
            conn.close()

    def search(self, query, allowed=(), blocked=(), country=None, context=None):
        if not isinstance(query, str) or not query.strip():
            raise SearchError("invalid_tool_input")
        if len(query) > 400:
            raise SearchError("query_too_long")
        if allowed and blocked:
            raise ValueError("choose either allowed_domains or blocked_domains")
        if context is None:
            context = self.context
        params = {"q": query.strip()}
        if country:
            if not isinstance(country, str) or not re.fullmatch("[A-Za-z]{2}", country):
                raise ValueError("country must be a two-letter code")
            params["country"] = country.upper()
        if context:
            params["maximum_number_of_tokens"] = 8192
        else:
            params.update(count=20 if allowed or blocked else self.count, text_decorations=False,
                          extra_snippets=True)
        start = time.monotonic()
        with self.lock:
            self.recent = [t for t in self.recent if t > start - 60]
            if len(self.recent) >= self.rpm:
                raise SearchError("unavailable")
            self.recent.append(start)
            self.requests += 1
        try:
            data = self._post(params, context)
            items = data.get("grounding", {}).get("generic", []) if context else data.get("web", {}).get("results", [])
            if not isinstance(items, list):
                raise SearchError("unavailable")
            return self._results(items, allowed, blocked, context)
        except (OSError, http.client.HTTPException, ValueError, AttributeError, TypeError, SearchError):
            with self.lock:
                self.failures += 1
            raise SearchError("unavailable") from None
        finally:
            with self.lock:
                self.elapsed += time.monotonic() - start

    def _results(self, items, allowed, blocked, context):
        out = []
        for item in items:
            url = item.get("url", "")
            if not isinstance(url, str) or len(url) > 4096 or re.search(r"[\s\\]", url):
                continue
            u = urlsplit(url)
            if u.scheme not in ("http", "https") or not u.hostname or u.username is not None:
                continue
            host = u.hostname.rstrip(".")
            def matches(filters):
                return any((host == d or host.endswith("." + d)) and (u.path or "/").startswith(path)
                           for d, path in filters)
            if (allowed and not matches(allowed)) or matches(blocked):
                continue
            parts = item.get("snippets", []) if context else [item.get("description")] + (item.get("extra_snippets") or [])
            snippet = "\n".join(p for p in parts if isinstance(p, str))[:4000]
            out.append(dict(url=url, title=str(item.get("title") or host)[:300], snippet=snippet))
            if len(out) >= self.count:
                break
        return out

    def remember(self, result):
        # Local, bounded references for conversation replay. No Brave key in the response.
        ref = "qz_" + uuid4().hex
        with self.lock:
            self.history[ref] = result
            if len(self.history) > 1024:
                self.history.popitem(last=False)
        return ref

    def recall(self, ref):
        with self.lock:
            return self.history.get(ref) if isinstance(ref, str) else None


def listener(provider, key, port):
    """Optional local API for other clients. No access logging of queries or secrets."""
    class SearchHandler(BaseHTTPRequestHandler):
        timeout = 15

        def log_message(self, *args):
            pass

        def reply(self, status, data):
            body = json.dumps(data).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def authorized(self):
            return not key or hmac.compare_digest(self.headers.get("Authorization", "").encode(),
                                                  ("Bearer " + key).encode())

        def do_GET(self):
            if self.path == "/health":
                return self.reply(200, {"status": "ok"})
            if not self.authorized():
                return self.reply(401, {"error": "unauthorized"})
            if self.path == "/stats":
                return self.reply(200, provider.stats())
            self.reply(404, {"error": "not found"})

        def do_POST(self):
            if not self.authorized():
                return self.reply(401, {"error": "unauthorized"})
            if self.path not in ("/search", "/context"):
                return self.reply(404, {"error": "not found"})
            try:
                n = int(self.headers.get("Content-Length", "0"))
                if not 0 < n <= 65536 or self.headers.get_content_type() != "application/json":
                    raise ValueError
                req = json.loads(self.rfile.read(n))
                hits = provider.search(req.get("query"), domains(req.get("allowed_domains", [])),
                                       domains(req.get("blocked_domains", [])), req.get("country"),
                                       context=self.path == "/context")
                self.reply(200, {"results": hits})
            except (ValueError, AttributeError):
                self.reply(400, {"error": "invalid request"})
            except SearchError as e:
                self.reply(503 if str(e) == "unavailable" else 400, {"error": str(e)})

    return ThreadingHTTPServer(("127.0.0.1", port), SearchHandler)
