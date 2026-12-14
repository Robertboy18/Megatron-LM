# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""MoE routing replay across a prefill/decode split, checked against one engine.

Runs ``examples/inference/launch_inference_server.py`` twice on one 8-GPU node
with the DeepSeek 16B MoE checkpoint and ``--moe-enable-routing-replay``:

1. Reference: no split. Two TP4/EP4 engines serve every request end to end.
2. P/D: ``--inference-shards`` splits the node into a TP4/EP4 prefill engine
   and a TP4/EP4 decode engine. The decode engine runs none of the prompt
   forward, so the prompt's routing must come from the prefill engine through
   the KV handoff.

Both runs get the same greedy requests, sent one at a time so each engine sees
the same batches. A few distinct prompts, then one prompt repeated so the
decode engine also imports into blocks it already has in its prefix cache.

The P/D run passes when every request succeeds and returns ``moe_topk_indices``
with one row per forwarded token (prompt + generated - 1) of the reference's
layer and top-k width, the prompt rows match the reference, the repeated
prompt routes the same way each time, and no engine warns that it registered
a handoff without prompt routing. Generated tokens and generated-token routing
are compared and reported; prompt-row agreement below ``--min-prompt-match``
fails the test.

No golden values: the two runs are compared with each other.
"""

import argparse
import json
import os
import platform
import signal
import subprocess
import sys
import threading
import time
import urllib.request

import numpy as np

READINESS_MARKER = "Running on http"
READINESS_TIMEOUT_S = 1200
REQUEST_TIMEOUT_S = 300
SHUTDOWN_TIMEOUT_S = 120
SERVER_PORT = 5000
MISSING_ROUTING_WARNING = "Registering a prefill handoff without prompt routing"

PD_SHARDS = "tp=4,ep=4,role=prefill+tp=4,ep=4,role=decode"
NUM_TOKENS_TO_GENERATE = 30
REPEATS = 4
PROMPTS = [
    "Time travel to 2008, and go to a bar or a club or one of the myriad disco-basements on "
    "the Lower East Side that does not quite know which of those it is.",
    "The old lighthouse keeper climbed the spiral stairs one last time before the storm",
    "Explain, step by step, why the sum of the angles of a triangle is 180 degrees.",
    "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n",
    "Write a short letter to a neighbour asking them to water your plants while you travel.",
    "The three most important ideas in thermodynamics are",
    "Translate into French: The library opens at nine and closes at six on weekdays.",
    "Once upon a time, in a village at the edge of a great forest, there lived",
]
REPEATED_PROMPT = (
    "Dance awkwardly in a room full of other glittered-up nerds, and wait for something to "
    "happen, buoyed on the feeling that this is the big swollen heart of life."
)


def build_server_cmd(
    checkpoint_dir: str, tokenizer_model: str, server_log_dir: str | None, inference_shards: str
) -> list[str]:
    """``launch_inference_server.py`` for DeepSeek 16B with routing replay on."""
    log_args = ["--log-dir", server_log_dir, "--tee", "3"] if server_log_dir else []
    disagg_args = []
    if inference_shards:
        disagg_args = [
            "--inference-shards",
            inference_shards,
            "--disagg-kv-transport-backend",
            "nccl",
        ]
    return [
        sys.executable,
        "-m",
        "torch.distributed.run",
        *log_args,
        *(["--numa-binding", "node"] if platform.machine() == "aarch64" else []),
        "--nproc-per-node=8",
        "-m",
        "examples.inference.launch_inference_server",
        "--load",
        checkpoint_dir,
        "--tokenizer-model",
        tokenizer_model,
        "--tokenizer-type",
        "TikTokenizer",
        "--tiktoken-pattern",
        "v2",
        "--use-checkpoint-args",
        "--no-use-tokenizer-model-from-checkpoint-args",
        "--no-load-optim",
        "--ckpt-format",
        "torch_dist",
        "--dist-ckpt-strictness",
        "log_unexpected",
        "--use-mcore-models",
        "--transformer-impl",
        "transformer_engine",
        "--attention-backend",
        "flash",
        "--distributed-backend",
        "nccl",
        "--bf16",
        "--deterministic-mode",
        "--micro-batch-size",
        "1",
        "--tensor-model-parallel-size",
        "4",
        "--pipeline-model-parallel-size",
        "1",
        "--expert-model-parallel-size",
        "4",
        "--expert-tensor-parallel-size",
        "1",
        "--sequence-parallel",
        "--moe-token-dispatcher-type",
        "alltoall",
        "--moe-grouped-gemm",
        "--num-experts",
        "64",
        "--moe-router-topk",
        "6",
        "--moe-router-score-function",
        "sigmoid",
        "--moe-router-load-balancing-type",
        "seq_aux_loss",
        "--moe-enable-routing-replay",
        "--untie-embeddings-and-output-weights",
        "--disable-bias-linear",
        "--position-embedding-type",
        "rope",
        "--rotary-base",
        "1000000",
        "--rotary-percent",
        "1.0",
        "--num-layers",
        "27",
        "--hidden-size",
        "2048",
        "--moe-ffn-hidden-size",
        "1408",
        "--moe-shared-expert-intermediate-size",
        "2816",
        "--ffn-hidden-size",
        "10944",
        "--num-attention-heads",
        "16",
        "--kv-channels",
        "128",
        "--normalization",
        "RMSNorm",
        "--swiglu",
        "--seq-length",
        "4096",
        "--max-position-embeddings",
        "4096",
        "--inference-max-seq-length",
        "4096",
        "--max-tokens-to-oom",
        "3600000",
        "--inference-dynamic-batching-buffer-size-gb",
        "20",
        "--inference-dynamic-batching-prefix-caching",
        *disagg_args,
        "--port",
        str(SERVER_PORT),
        "--host",
        "0.0.0.0",
    ]


def cleaned_env() -> dict:
    """Drop the caller's torchrun variables so the server starts its own job."""
    env = os.environ.copy()
    for name in (
        "RANK",
        "LOCAL_RANK",
        "WORLD_SIZE",
        "LOCAL_WORLD_SIZE",
        "MASTER_ADDR",
        "MASTER_PORT",
        "TORCHELASTIC_RUN_ID",
        "TORCHELASTIC_RESTART_COUNT",
        "TORCHELASTIC_MAX_RESTARTS",
        "TORCHELASTIC_USE_AGENT_STORE",
        "TORCH_NCCL_ASYNC_ERROR_HANDLING",
    ):
        env.pop(name, None)
    env["CUDA_DEVICE_MAX_CONNECTIONS"] = "1"
    env["NCCL_ALGO"] = "Ring"
    env["NVTE_ALLOW_NONDETERMINISTIC_ALGO"] = "0"
    env["NVTE_ALLOW_UNSAFE_PICKLE_EXTRA_STATE"] = "1"
    env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    return env


def post_completion(prompt: str) -> dict:
    """One greedy ``/v1/completions`` request; returns its only choice."""
    body = json.dumps(
        {
            "model": "EMPTY",
            "prompt": prompt,
            "max_tokens": NUM_TOKENS_TO_GENERATE,
            "temperature": 0.0,
        }
    ).encode()
    request = urllib.request.Request(
        f"http://localhost:{SERVER_PORT}/v1/completions",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_S) as response:
        if response.status != 200:
            raise AssertionError(f"server returned status {response.status}")
        choices = json.loads(response.read()).get("choices") or []
    if len(choices) != 1:
        raise AssertionError(f"expected one choice, got {len(choices)}")
    return choices[0]


def run_server(name: str, cmd: list[str], prompts: list[str]) -> tuple[list[dict], list[str]]:
    """Start a server, send ``prompts`` one at a time, stop it.

    Returns:
        tuple[list[dict], list[str]]: One choice per prompt, and the server's output lines.
    """
    print(f"[{name}] spawning server: {' '.join(cmd)}", flush=True)
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=cleaned_env(),
    )
    ready = threading.Event()
    lines: list[str] = []

    def watch():
        for line in proc.stdout:
            lines.append(line)
            print(f"[{name} server] {line}", end="", flush=True)
            if READINESS_MARKER in line:
                ready.set()

    watcher = threading.Thread(target=watch, daemon=True)
    watcher.start()
    try:
        if not ready.wait(READINESS_TIMEOUT_S):
            raise AssertionError(f"{name}: readiness banner not seen in {READINESS_TIMEOUT_S}s")
        time.sleep(2)
        choices = []
        for index, prompt in enumerate(prompts):
            choices.append(post_completion(prompt))
            print(f"[{name}] request {index} done", flush=True)
        return choices, lines
    finally:
        if proc.poll() is None:
            proc.send_signal(signal.SIGTERM)
            try:
                proc.wait(timeout=SHUTDOWN_TIMEOUT_S)
            except subprocess.TimeoutExpired:
                print(f"[{name}] server did not exit on SIGTERM; SIGKILL", flush=True)
                proc.kill()
                proc.wait()
        watcher.join(timeout=10)


def routing_of(choice: dict, name: str, index: int) -> np.ndarray:
    """The choice's ``[forwarded tokens, layers, topk]`` routing, with its row count checked."""
    routing = choice.get("moe_topk_indices")
    if routing is None:
        raise AssertionError(f"{name} request {index}: response has no moe_topk_indices")
    routing = np.asarray(routing)
    if routing.ndim != 3:
        raise AssertionError(f"{name} request {index}: routing has shape {routing.shape}")
    forwarded = len(choice["prompt_token_ids"]) + len(choice["generation_token_ids"]) - 1
    if routing.shape[0] != forwarded:
        raise AssertionError(
            f"{name} request {index}: {routing.shape[0]} routing rows for "
            f"{forwarded} forwarded tokens"
        )
    return routing


def compare(reference: list[dict], pd: list[dict], num_distinct: int, min_prompt_match: float):
    """Check the P/D replies against the reference replies; raise on a failed check."""
    prompt_rows = prompt_matches = 0
    for index, (ref_choice, pd_choice) in enumerate(zip(reference, pd)):
        ref_routing = routing_of(ref_choice, "reference", index)
        pd_routing = routing_of(pd_choice, "pd", index)
        if pd_routing.shape[1:] != ref_routing.shape[1:]:
            raise AssertionError(
                f"request {index}: P/D routing is {pd_routing.shape[1:]} (layers, topk); "
                f"reference is {ref_routing.shape[1:]}"
            )
        if pd_choice["prompt_token_ids"] != ref_choice["prompt_token_ids"]:
            raise AssertionError(f"request {index}: prompt tokens differ between runs")
        prompt_len = len(pd_choice["prompt_token_ids"])
        same_rows = np.all(pd_routing[:prompt_len] == ref_routing[:prompt_len], axis=(1, 2))
        prompt_rows += prompt_len
        prompt_matches += int(same_rows.sum())

        same_tokens = pd_choice["generation_token_ids"] == ref_choice["generation_token_ids"]
        generated_rows = "n/a"
        if same_tokens:
            generated_rows = (
                f"{int(np.all(pd_routing[prompt_len:] == ref_routing[prompt_len:], axis=(1, 2)).sum())}"
                f"/{pd_routing.shape[0] - prompt_len}"
            )
        print(
            f"[compare] request {index}: prompt rows {int(same_rows.sum())}/{prompt_len} match, "
            f"generated tokens {'match' if same_tokens else 'DIFFER'}, "
            f"generated rows match {generated_rows}",
            flush=True,
        )

    first_repeat = pd[num_distinct]
    first_routing = routing_of(first_repeat, "pd", num_distinct)
    for index in range(num_distinct + 1, len(pd)):
        routing = routing_of(pd[index], "pd", index)
        if pd[index]["generation_token_ids"] != first_repeat["generation_token_ids"]:
            raise AssertionError(f"request {index}: repeated prompt generated different tokens")
        if not np.array_equal(routing, first_routing):
            raise AssertionError(f"request {index}: repeated prompt routed differently")

    match_fraction = prompt_matches / prompt_rows
    print(f"[compare] prompt routing rows matching the reference: {match_fraction:.4f}", flush=True)
    if match_fraction < min_prompt_match:
        raise AssertionError(
            f"prompt routing agreement {match_fraction:.4f} is below {min_prompt_match}"
        )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-dir", required=True)
    parser.add_argument("--tokenizer-model", required=True)
    parser.add_argument("--server-log-dir", default=None)
    parser.add_argument(
        "--min-prompt-match",
        type=float,
        default=1.0,
        help="Least fraction of prompt routing rows that must equal the reference's.",
    )
    args = parser.parse_args()

    prompts = PROMPTS + [REPEATED_PROMPT] * REPEATS
    log_dir = args.server_log_dir
    reference, _ = run_server(
        "reference",
        build_server_cmd(
            args.checkpoint_dir,
            args.tokenizer_model,
            os.path.join(log_dir, "reference") if log_dir else None,
            "",
        ),
        prompts,
    )
    pd, pd_lines = run_server(
        "pd",
        build_server_cmd(
            args.checkpoint_dir,
            args.tokenizer_model,
            os.path.join(log_dir, "pd") if log_dir else None,
            PD_SHARDS,
        ),
        prompts,
    )

    warnings = [line for line in pd_lines if MISSING_ROUTING_WARNING in line]
    if warnings:
        raise AssertionError(f"P/D engines registered handoffs without routing: {warnings[:3]}")
    compare(reference, pd, len(PROMPTS), args.min_prompt_match)
    print("[pd-routing] PASS", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
