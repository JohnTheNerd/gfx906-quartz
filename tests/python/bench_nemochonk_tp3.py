"""Time synthetic requests on the local TP3 server. Prints counts and rates only."""
import json
import os
import urllib.request

BASE_URL = os.environ.get("QZ_TEST_URL", "http://127.0.0.1:8090").rstrip("/")


def request(path, body=None):
    data = json.dumps(body).encode() if body else None
    req = urllib.request.Request(BASE_URL + path, data,
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=240) as response:
        return json.load(response)


def main():
    if request("/health")["cards"] != 3:
        raise SystemExit("Expected a three-card server")
    print("  prompt   cached   prefill/s  generated  decode/s  tok/round")
    for repeats in (1400, 0, 300, 1400):
        stats = request("/stats")
        if stats["in_flight"] or stats["queued"]:
            raise SystemExit("Server is busy")
        prompt = ("The waves run up the sand and return to the sea. The wind has changed. "
                  * repeats + "Write a story about a lighthouse and a lost ship. Include lots of dialogue.")
        response = request("/v1/chat/completions", {
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 128, "ignore_eos": True, "temperature": 0, "return_tokens": True,
        })
        t = response["timings"]
        print(f"{t['prompt_n']:8d} {t['cache_n']:8d} {t['prompt_per_second']:11.1f} "
              f"{t['predicted_n']:10d} {t['predicted_per_second']:9.1f} {t['tokens_per_cycle']:10.2f}", flush=True)
        if len(response["tokens"]) != 128:
            raise SystemExit("Short generation")


if __name__ == "__main__":
    main()
