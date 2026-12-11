#!/usr/bin/env python3
"""
Interleaved-conversation check for the qwen4_fast_iq prefix cache (`--prefix-cache-ram-gib`).

Talks to a RUNNING server (tools/serve.py, or anything that speaks the OpenAI chat API) so the same script can be
pointed at two builds or two configurations. With temperature 0 and a fixed seed it runs two conversations, A and B
(each a long fixed text plus a question), in the order

    A1, B1, A2, B2, T, A3, B3

where turn n+1 appends the assistant's previous reply and a new question, and T is a short "title" request. For each
request it records the reply text, its SHA-256, the time to the first streamed token, and `usage`.

  Record:   eval_prefix_cache_interleave.py --base-url http://127.0.0.1:8080 --record out.json
  Compare:  eval_prefix_cache_interleave.py --compare reference.json other.json [more.json ...]

Compare prints PASS only if every reply is byte-identical to the first file's, and shows the TTFTs side by side.

Intended use, three recordings against the same weights, KV mode and --max-seq (the default 66K-token conversation
needs --max-seq 131072 or more):
  1. server started with --no-prefix-cache          : the reference, every request read from its first token
  2. server started with --prefix-cache-ram-gib 0   : one conversation; after interleaving A2 and later MISS
  3. server started with --prefix-cache-ram-gib 8   : A2, B2, A3, B3 HIT; TTFT near one re-read chunk
Replies must be identical in all three. Start the server with QWEN4_LOG_CACHE=1 to see a HIT / MISS line per request
on the engine's stderr.

Standard library only.
"""
import argparse
import hashlib
import json
import sys
import time
import urllib.error
import urllib.request

FORMAT_VERSION = 1
DEFAULT_TOKENS_A = 8000
DEFAULT_TOKENS_B = 66000
DEFAULT_MAX_TOKENS = 96
DEFAULT_TITLE_MAX_TOKENS = 24
DEFAULT_SEED = 1234
DEFAULT_TIMEOUT_S = 3600
TITLE_PROMPT_TOKEN_LIMIT = 64          # the engine does not checkpoint or resume prompts this short
PROBE_SHORT_CHARS = 2000               # two probes of different length cancel the chat template's fixed overhead
PROBE_LONG_CHARS = 6000
LCG_MULTIPLIER = 6364136223846793005   # Knuth MMIX; our own generator so the text never depends on Python's `random`
LCG_INCREMENT = 1442695040888963407
LCG_MASK = (1 << 64) - 1
LCG_SHIFT = 33
REQUEST_ORDER = ["A1", "B1", "A2", "B2", "T", "A3", "B3"]

PARAGRAPHS = [
    "In distributed storage engines, write-ahead logging ensures crash consistency by persisting sequential mutation records before updating in-place B-tree pages. Group commit amortizes fsync latency across concurrent transactions while maintaining strict serializability.",
    "Modern GPU memory hierarchies balance high-bandwidth memory channels against multi-megabyte on-chip caches and per-core shared memory. Achieving peak utilization requires coalesced transactions and hiding global memory latency behind the compute pipeline.",
    "Hybrid recurrent-attention architectures combine linear-time state-space layers with periodic full attention layers. The state-space layers compress local dependencies into fixed-size states, while attention provides sharp recall over arbitrarily distant tokens.",
    "Compiler register allocation colors live ranges to minimize spills to local memory. When occupancy drops below hardware scheduling thresholds, instruction-level parallelism and asynchronous copies become critical to hide stall cycles.",
    "Speculative decoding accelerates autoregressive generation without altering the output of the target model. A lightweight draft network proposes candidate continuations that the target verifies in a single batched pass, accepting all matching prefix tokens.",
    "Networking stacks achieve line-rate packet processing by bypassing the kernel via user-space ring buffers, zero-copy descriptors, and poll-mode drivers. Lock-free single-producer single-consumer queues avoid cache-line bouncing across sockets.",
    "Numerical linear algebra routines rely on blocked reflections and panel factorizations to recast memory-bound updates into compute-bound matrix multiplications that run near peak hardware throughput.",
    "Tide tables for the estuary are compiled from harmonic constituents measured over nineteen years. Pilots add a margin for wind setup and river discharge before committing a deep-draught vessel to the dredged channel.",
]

QUESTIONS = {
    "A": [
        "In two sentences, what is the archive above mostly about?",
        "Name one topic from the archive that concerns storage, in one sentence.",
        "Now name one topic from the archive that concerns networking, in one sentence.",
    ],
    "B": [
        "List three distinct subjects covered by the archive above, as a short bulleted list.",
        "Which of those three subjects is the most hardware-specific? Answer in one sentence.",
        "Give a one-sentence summary of the subject you just picked.",
    ],
}
TITLE_QUESTION = "Write a three-word title for a chat about tea."


def sha256_hex(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def build_archive(tag, n_chars, seed):
    """A fixed pseudo-random text of exactly n_chars characters, different for each conversation tag from its first line."""
    state = (seed * LCG_MULTIPLIER + sum(ord(c) for c in tag) + LCG_INCREMENT) & LCG_MASK
    parts = [f"ARCHIVE {tag}. Read it, then answer the question that follows.\n\n"]
    size = len(parts[0])
    record = 0
    while size < n_chars:
        state = (state * LCG_MULTIPLIER + LCG_INCREMENT) & LCG_MASK
        para = PARAGRAPHS[(state >> LCG_SHIFT) % len(PARAGRAPHS)]
        piece = f"[{tag}-{record:06d}] {para}\n\n"
        parts.append(piece)
        size += len(piece)
        record += 1
    return "".join(parts)[:n_chars]


def http_json(url, api_key, body=None, timeout=DEFAULT_TIMEOUT_S):
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if body is not None else "GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def resolve_model(base_url, api_key, model):
    if model:
        return model
    listing = http_json(f"{base_url}/v1/models", api_key)
    models = listing.get("data") or []
    if not models:
        sys.exit("ERROR: the server lists no models; pass --model")
    return models[0]["id"]


def request_body(model, messages, max_tokens, args, stream):
    body = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0,
        "seed": args.seed,
        "stream": stream,
    }
    if args.reasoning_effort != "server-default":
        body["reasoning_effort"] = args.reasoning_effort
    if stream:
        body["stream_options"] = {"include_usage": True}
    return body


def probe_chars_per_token(base_url, api_key, model, args):
    """Characters per token of the archive text, from the server's own count: two sizes cancel the template overhead."""
    counts = []
    for n_chars in (PROBE_SHORT_CHARS, PROBE_LONG_CHARS):
        text = build_archive("P", n_chars, args.seed)
        resp = http_json(f"{base_url}/v1/chat/completions", api_key,
                         request_body(model, [{"role": "user", "content": text}], 1, args, stream=False),
                         timeout=args.timeout)
        counts.append(int(resp["usage"]["prompt_tokens"]))
    d_tok = counts[1] - counts[0]
    if d_tok <= 0:
        sys.exit(f"ERROR: could not calibrate tokens per character (prompt_tokens {counts[0]} then {counts[1]}); "
                 "pass --chars-per-token")
    return (PROBE_LONG_CHARS - PROBE_SHORT_CHARS) / d_tok


def stream_chat(base_url, api_key, body, timeout):
    """POST a streaming chat completion. Returns reply text, reasoning text, TTFT, total time, usage, timings, finish."""
    headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(f"{base_url}/v1/chat/completions", data=json.dumps(body).encode("utf-8"),
                                 headers=headers, method="POST")
    content, reasoning = [], []
    usage, timings, finish = None, None, None
    ttft = None
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8").rstrip("\r\n")
            if not line.startswith("data:"):
                continue
            payload = line[len("data:"):].strip()
            if not payload or payload == "[DONE]":
                continue
            chunk = json.loads(payload)
            if chunk.get("error"):
                raise RuntimeError(f"server error: {chunk['error']}")
            if chunk.get("usage"):
                usage = chunk["usage"]
            if chunk.get("timings"):
                timings = chunk["timings"]
            for choice in chunk.get("choices") or []:
                delta = choice.get("delta") or {}
                piece = delta.get("content") or ""
                think = delta.get("reasoning_content") or ""
                if (piece or think or delta.get("tool_calls")) and ttft is None:
                    ttft = time.perf_counter() - t0
                if piece:
                    content.append(piece)
                if think:
                    reasoning.append(think)
                if choice.get("finish_reason"):
                    finish = choice["finish_reason"]
    total = time.perf_counter() - t0
    return "".join(content), "".join(reasoning), ttft, total, usage, timings, finish


def record(args):
    base_url = args.base_url.rstrip("/")
    model = resolve_model(base_url, args.api_key, args.model)
    cpt = args.chars_per_token
    if cpt is None:
        cpt = probe_chars_per_token(base_url, args.api_key, model, args)
    print(f"[setup] server={base_url} model={model} chars/token={cpt:.4f} seed={args.seed} "
          f"reasoning_effort={args.reasoning_effort}", flush=True)

    archives = {
        "A": build_archive("A", int(round(args.tokens_a * cpt)), args.seed),
        "B": build_archive("B", int(round(args.tokens_b * cpt)), args.seed),
    }
    history = {
        tag: [{"role": "user", "content": archives[tag] + "\n\nQuestion: " + QUESTIONS[tag][0]}] for tag in archives
    }
    turn = {"A": 0, "B": 0}
    results = []
    for name in REQUEST_ORDER:
        if name == "T":
            messages = [{"role": "user", "content": TITLE_QUESTION}]
            max_tokens = args.title_max_tokens
        else:
            tag = name[0]
            if turn[tag] > 0:
                history[tag].append({"role": "user", "content": QUESTIONS[tag][turn[tag]]})
            messages = history[tag]
            max_tokens = args.max_tokens
        body = request_body(model, messages, max_tokens, args, stream=True)
        prompt_sha = sha256_hex(json.dumps(messages, sort_keys=True, ensure_ascii=False))
        try:
            reply, reasoning, ttft, total, usage, timings, finish = stream_chat(base_url, args.api_key, body, args.timeout)
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace")[:500]
            sys.exit(f"ERROR: request {name} failed: HTTP {e.code} {detail}\n"
                     "(a 66K-token conversation needs the server started with --max-seq 131072 or more)")
        if name != "T":
            history[tag].append({"role": "assistant", "content": reply})
            turn[tag] += 1
        prompt_tokens = (usage or {}).get("prompt_tokens")
        if name == "T" and prompt_tokens is not None and prompt_tokens >= TITLE_PROMPT_TOKEN_LIMIT:
            print(f"[warn] the title request is {prompt_tokens} prompt tokens, not under {TITLE_PROMPT_TOKEN_LIMIT}: "
                  "it can take a checkpoint slot of its own", flush=True)
        results.append({
            "name": name,
            "prompt_sha256": prompt_sha,
            "reply": reply,
            "reply_sha256": sha256_hex(reply),
            "reasoning": reasoning,
            "reasoning_sha256": sha256_hex(reasoning),
            "ttft_s": ttft,
            "total_s": total,
            "finish_reason": finish,
            "usage": usage,
            "timings": timings,
        })
        ttft_txt = f"{ttft:8.3f}s" if ttft is not None else "    none"
        print(f"[{name:>2}] prompt_tokens={prompt_tokens} ttft={ttft_txt} total={total:8.3f}s "
              f"finish={finish} sha256={sha256_hex(reply)[:16]} reply={reply[:60]!r}", flush=True)

    out = {
        "format_version": FORMAT_VERSION,
        "label": args.label or args.record,
        "base_url": base_url,
        "model": model,
        "seed": args.seed,
        "reasoning_effort": args.reasoning_effort,
        "tokens_a": args.tokens_a,
        "tokens_b": args.tokens_b,
        "max_tokens": args.max_tokens,
        "title_max_tokens": args.title_max_tokens,
        "chars_per_token": cpt,
        "order": REQUEST_ORDER,
        "requests": results,
    }
    with open(args.record, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
        f.write("\n")
    empty = [r["name"] for r in results if not r["reply"] and not r["reasoning"]]
    if empty:
        print(f"[warn] empty replies: {', '.join(empty)}", flush=True)
    print(f"[done] wrote {args.record}", flush=True)
    return 0


def load_recording(path):
    with open(path, "r", encoding="utf-8") as f:
        rec = json.load(f)
    if rec.get("format_version") != FORMAT_VERSION:
        sys.exit(f"ERROR: {path} has format_version {rec.get('format_version')}, expected {FORMAT_VERSION}")
    return rec


def compare(paths):
    recs = [load_recording(p) for p in paths]
    ref = recs[0]
    labels = [str(r.get("label") or p) for r, p in zip(recs, paths)]
    print("Reference: " + labels[0])
    for i, lab in enumerate(labels[1:], start=1):
        print(f"Other {i}:   {lab}")
    failures = []
    for i, rec in enumerate(recs[1:], start=1):
        if [r["name"] for r in rec["requests"]] != [r["name"] for r in ref["requests"]]:
            failures.append(f"{labels[i]}: the request list differs from the reference")
    if failures:
        for f in failures:
            print("FAIL: " + f)
        print("RESULT: FAIL")
        return 1

    def fmt_ttft(v):
        return f"{v:9.3f}" if isinstance(v, (int, float)) else "     none"

    header = f"{'req':>3} {'prompt_tok':>10} " + " ".join(f"{('ttft[' + str(i) + ']'):>9}" for i in range(len(recs)))
    header += "  replies"
    print(header)
    for k, ref_req in enumerate(ref["requests"]):
        row = [rec["requests"][k] for rec in recs]
        verdicts = []
        for i, req in enumerate(row[1:], start=1):
            name = req["name"]
            if req["prompt_sha256"] != ref_req["prompt_sha256"]:
                # A different prompt at turn n+1 follows from a different reply at turn n; report it either way.
                failures.append(f"{labels[i]} {name}: the prompt differs from the reference")
                verdicts.append("PROMPT-DIFF")
            elif (req["reply"].encode("utf-8") != ref_req["reply"].encode("utf-8")
                  or req.get("reasoning", "").encode("utf-8") != ref_req.get("reasoning", "").encode("utf-8")):
                failures.append(f"{labels[i]} {name}: the reply differs from the reference "
                                f"({req['reply_sha256'][:16]} vs {ref_req['reply_sha256'][:16]})")
                verdicts.append("DIFF")
            else:
                verdicts.append("same")
        prompt_tokens = (ref_req.get("usage") or {}).get("prompt_tokens")
        print(f"{ref_req['name']:>3} {str(prompt_tokens):>10} " + " ".join(fmt_ttft(r.get("ttft_s")) for r in row)
              + "  " + " ".join(verdicts))
    for rec, lab in zip(recs, labels):
        empty = [r["name"] for r in rec["requests"] if not r["reply"] and not r.get("reasoning")]
        if empty:
            failures.append(f"{lab}: empty replies ({', '.join(empty)}); identical empty replies prove nothing")
    if failures:
        for f in failures:
            print("FAIL: " + f)
        print("RESULT: FAIL")
        return 1
    print(f"RESULT: PASS ({len(ref['requests'])} requests byte-identical across {len(recs)} recordings)")
    return 0


def main():
    ap = argparse.ArgumentParser(description="Interleaved-conversation check for the prefix cache, over the OpenAI HTTP API")
    ap.add_argument("--base-url", default="http://127.0.0.1:8080", help="Running server (default: http://127.0.0.1:8080)")
    ap.add_argument("--api-key", default="", help="Bearer token, if the server wants one")
    ap.add_argument("--model", default=None, help="Model id (default: the first one the server lists)")
    ap.add_argument("--record", metavar="OUT.json", default=None, help="Run the sequence and write the results here")
    ap.add_argument("--compare", metavar="FILE.json", nargs="+", default=None,
                    help="Compare two or more recordings; the first is the reference")
    ap.add_argument("--label", default=None, help="Name stored in the recording (default: the output path)")
    ap.add_argument("--tokens-a", type=int, default=DEFAULT_TOKENS_A, help=f"Approximate prompt tokens of conversation A (default: {DEFAULT_TOKENS_A})")
    ap.add_argument("--tokens-b", type=int, default=DEFAULT_TOKENS_B, help=f"Approximate prompt tokens of conversation B (default: {DEFAULT_TOKENS_B})")
    ap.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS, help=f"Reply length cap per turn (default: {DEFAULT_MAX_TOKENS})")
    ap.add_argument("--title-max-tokens", type=int, default=DEFAULT_TITLE_MAX_TOKENS, help=f"Reply length cap of the title request (default: {DEFAULT_TITLE_MAX_TOKENS})")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED, help=f"Seed sent with every request and used to build the texts (default: {DEFAULT_SEED})")
    ap.add_argument("--reasoning-effort", default="off", choices=["off", "low", "high", "xhigh", "server-default"],
                    help="Sent as reasoning_effort (default: off, so replies are short and are all content)")
    ap.add_argument("--chars-per-token", type=float, default=None,
                    help="Skip the two calibration requests and size the texts with this ratio. Use the same value for every recording you compare")
    ap.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT_S, help=f"Per-request timeout in seconds (default: {DEFAULT_TIMEOUT_S})")
    args = ap.parse_args()

    if (args.record is None) == (args.compare is None):
        ap.error("give exactly one of --record OUT.json or --compare A.json B.json")
    if args.compare is not None:
        if len(args.compare) < 2:
            ap.error("--compare needs at least two recordings")
        sys.exit(compare(args.compare))
    sys.exit(record(args))


if __name__ == "__main__":
    main()
