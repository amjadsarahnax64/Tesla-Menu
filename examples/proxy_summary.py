#!/usr/bin/env python3
"""Summarize text with an OpenAI-compatible Tesla proxy."""

import argparse
import json
import sys
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    parser.add_argument("--model", required=True)
    parser.add_argument("text")
    args = parser.parse_args()

    endpoint = f"{args.base_url.rstrip('/')}/chat/completions"
    payload = {
        "model": args.model,
        "messages": [{"role": "user", "content": f"Summarize this text in one sentence:\n\n{args.text}"}],
        "max_tokens": 256,
        "stream": False,
    }
    request = Request(endpoint, json.dumps(payload).encode(), {"Content-Type": "application/json"})
    client = build_opener(ProxyHandler({}))
    try:
        with client.open(request, timeout=75) as response:
            data = json.load(response)
            reply = data["choices"][0]["message"]["content"]
            if not isinstance(reply, str) or not reply.strip():
                raise ValueError("The model did not return visible text.")
            print(f"HTTP {response.status} · {args.model}")
            print(reply.strip())
    except HTTPError as error:
        print(f"HTTP {error.code} from {endpoint}", file=sys.stderr)
        return 1
    except (OSError, ValueError, KeyError, TypeError, IndexError, URLError) as error:
        print(f"Request failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
