"""Print the public web URL of the deployed secure-backends vLLM server."""
import os
import sys

import modal

APP_NAME = os.environ.get("SERVE_APP_NAME", "secure-backends-vllm-serve")

try:
    fn = modal.Function.from_name(APP_NAME, "serve")
    url = fn.get_web_url() if hasattr(fn, "get_web_url") else getattr(fn, "web_url", None)
    if url:
        print(url)
        sys.exit(0)
except Exception as e:
    print(f"lookup failed: {e}", file=sys.stderr)
sys.exit(1)
