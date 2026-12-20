"""Exercise the local TP3 chat endpoint with synthetic PNGs. Print only stats."""
import base64
import json
import os
import struct
import time
import urllib.request
import zlib

BASE_URL = os.environ.get("QZ_TEST_URL", "http://127.0.0.1:8090").rstrip("/")


def png_part(rgb, size):
    def chunk(tag, payload):
        return (struct.pack(">I", len(payload)) + tag + payload
                + struct.pack(">I", zlib.crc32(tag + payload)))
    header = struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0)
    data = zlib.compress((b"\0" + bytes(rgb) * size) * size)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", data) + chunk(b"IEND", b"")
    url = "data:image/png;base64," + base64.b64encode(png).decode()
    return {"type": "image_url", "image_url": {"url": url}}


def request(path, body=None):
    data = json.dumps(body).encode() if body else None
    req = urllib.request.Request(BASE_URL + path, data,
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=180) as response:
        return json.load(response)


def main():
    red = png_part((255, 0, 0), 224)
    blue = png_part((0, 0, 255), 700)
    one = "What color fills this image? Answer with one English color word."
    both = "What color fills each image? List the two English color words in input order."
    for pictures, question, expected in [([red], one, ["red"]), ([blue], one, ["blue"]),
                                         ([blue, red], both, ["blue", "red"])]:
        stats = request("/stats")
        assert stats["model"]["vision"] and stats["model"]["mtp"]
        if stats["in_flight"] or stats["queued"]:
            raise SystemExit("Server busy")
        content = pictures + [{"type": "text", "text": question}]
        start = time.monotonic()
        reply = request("/v1/chat/completions", {
            "messages": [{"role": "user", "content": content}],
            "max_tokens": 192, "reasoning_effort": "low", "temperature": 0,
        })
        answer = (reply["choices"][0]["message"]["content"] or "").lower()
        for color in expected:
            assert color in answer, "Unexpected image classification"
            answer = answer.split(color, 1)[1]
        t = reply["timings"]
        print(f"PASS {len(pictures)} image(s), {t['prompt_n']} new prompt tokens, "
              f"{t['cache_n']} cached, {time.monotonic() - start:.2f}s", flush=True)


if __name__ == "__main__":
    main()
