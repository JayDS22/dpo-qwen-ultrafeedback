"""
Serve the merged DPO checkpoint via vLLM's OpenAI-compatible server.

Usage:
    python src/serve_vllm.py --model out/qwen15b-dpo-merged
    curl http://localhost:8000/v1/chat/completions \\
        -H "Content-Type: application/json" \\
        -d '{"model": "qwen-dpo", "messages":[{"role":"user","content":"Hi"}]}'
"""
from __future__ import annotations

import argparse
import subprocess
import sys


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="path to merged HF checkpoint")
    ap.add_argument("--served-name", default="qwen-dpo")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--gpu-mem", type=float, default=0.90)
    ap.add_argument("--dtype", default="bfloat16")
    args = ap.parse_args()

    cmd = [
        sys.executable, "-m", "vllm.entrypoints.openai.api_server",
        "--model", args.model,
        "--served-model-name", args.served_name,
        "--host", args.host,
        "--port", str(args.port),
        "--max-model-len", str(args.max_model_len),
        "--gpu-memory-utilization", str(args.gpu_mem),
        "--dtype", args.dtype,
        "--enable-prefix-caching",
    ]
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
