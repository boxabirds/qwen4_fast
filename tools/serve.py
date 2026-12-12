#!/usr/bin/env python3
"""
qwen4_fast OpenAI-compatible HTTP/SSE server (OpenCode / Cursor / OpenAI SDK ready).

Wraps the persistent `--serve-stdin` native C++/CUDA engine (`./qwen4_fast` or `./qwen4_fast_iq`)
using Python's stdlib ThreadingHTTPServer + Qwen4's exact Hugging Face tokenizer & Jinja chat template.
Zero extra dependencies beyond `transformers` / `tokenizers` / `jinja2` already installed by deploy.sh.

Supports:
  - GET  /health
  - GET  /v1/telemetry (and /metrics.json)
  - GET  /v1/models
  - POST /v1/chat/completions (streaming SSE + non-streaming JSON)
  - POST /v1/messages (Anthropic Messages API, streaming + non-streaming)
  - POST /v1/responses (OpenAI Responses API, streaming + non-streaming)
  - POST /v1/search (optional privacy-first web search for the chat UI; stdlib DuckDuckGo HTML, opt-in only)
  - Qwen4 <think>...</think> -> OpenAI `reasoning_content` / Anthropic `thinking`
  - Qwen4 <tool_call><function=...><parameter=...> -> OpenAI `tool_calls` (multi-turn safe)
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
import uuid
import urllib.error
import urllib.parse
import urllib.request
import webbrowser
from html.parser import HTMLParser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple


STOP_TOKEN_IM_END = 248046      # <|im_end|>
STOP_TOKEN_EOS = 248044         # <|endoftext|>
TOK_TOOL_CALL_START = 248058    # <tool_call>
TOK_TOOL_CALL_END = 248059      # </tool_call>
TOK_THINK_START = 248068        # <think>
TOK_THINK_END = 248069          # </think>

DEFAULT_MODEL_ID = "qwen4-35b-a3b"
VALID_DECODE_MODES = ("hybrid", "dflash2", "nospec")


def binary_supports_sampling(bin_path: Any) -> bool:
    """Instant (<5 ms), zero-subprocess check for GEN_S lossless sampling support in native engine binary."""
    try:
        p = Path(bin_path)
        if not p.is_file():
            resolved = shutil.which(str(bin_path))
            if not resolved:
                return False
            p = Path(resolved)
        overlap = b""
        with open(p, "rb") as f:
            while True:
                chunk = f.read(4 * 1024 * 1024)
                if not chunk:
                    break
                buf = overlap + chunk
                if b"GEN_S" in buf:
                    return True
                overlap = buf[-16:]
        return False
    except OSError:
        return False


def probe_gpu_memory() -> Dict[str, Any]:
    """Query live GPU VRAM (CUDA via nvidia-smi) or Unified Memory (macOS via vm_stat/sysctl)."""
    if sys.platform == "darwin":
        try:
            mem_bytes = int(subprocess.check_output(
                ["sysctl", "-n", "hw.memsize"],
                text=True, stderr=subprocess.DEVNULL, timeout=2,
            ).strip())
            total_mb = mem_bytes // (1024 * 1024)
            vm_out = subprocess.check_output(["vm_stat"], text=True, stderr=subprocess.DEVNULL, timeout=2)
            page_sz = 16384
            m_ps = re.search(r"page size of (\d+) bytes", vm_out)
            if m_ps:
                page_sz = int(m_ps.group(1))
            pages = 0
            for key in ("Pages active", "Pages wired down", "Pages occupied by compressor"):
                m = re.search(rf"{re.escape(key)}:\s+(\d+)", vm_out)
                if m:
                    pages += int(m.group(1))
            used_mb = (pages * page_sz) // (1024 * 1024)
            chip, _ = detect_apple_silicon()
            return {
                "gpu_name": chip or "Apple Silicon",
                "gpu_vram_used_mb": used_mb,
                "gpu_vram_total_mb": total_mb,
                "memory_type": "unified",
            }
        except Exception:
            return {}
    try:
        lines = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.used,memory.total,utilization.gpu,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=2,
        ).strip().splitlines()
        gpus = []
        for ln in lines:
            parts = [p.strip() for p in ln.split(",")]
            if len(parts) >= 4:
                def _opt_int(val: str) -> Optional[int]:
                    try:
                        return int(float(val))
                    except Exception:
                        return None
                gpus.append((
                    parts[0],
                    parts[1],
                    _opt_int(parts[2]),
                    _opt_int(parts[3]),
                    _opt_int(parts[4]) if len(parts) > 4 else None,
                    _opt_int(parts[5]) if len(parts) > 5 else None,
                ))
        if not gpus:
            return {}
        cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
        pick = None
        if cvd and cvd not in ("all", "-1"):
            first_id = cvd.split(",")[0].strip()
            pick = next((g for g in gpus if g[0] == first_id), None)
        if pick is None:
            pick = max(gpus, key=lambda g: (g[3] or 0))
        return {
            "gpu_name": pick[1],
            "gpu_vram_used_mb": pick[2],
            "gpu_vram_total_mb": pick[3],
            "gpu_util_pct": pick[4],
            "gpu_temp_c": pick[5],
            "memory_type": "vram",
        }
    except Exception:
        return {}


def detect_nvidia_gpu() -> Tuple[str, int, int]:
    """Return (gpu_name, vram_mb, sm_major) respecting CUDA_VISIBLE_DEVICES (or highest-VRAM GPU)."""
    try:
        lines = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.total,compute_cap",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip().splitlines()
        gpus = []
        for ln in lines:
            parts = [p.strip() for p in ln.split(",")]
            if len(parts) >= 4:
                gpus.append((parts[0], parts[1], int(float(parts[2])), int(parts[3].split(".")[0])))
        if not gpus:
            return "", 0, 0
        cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
        if cvd and cvd not in ("all", "-1"):
            first_id = cvd.split(",")[0].strip()
            for idx, name, vram, cc in gpus:
                if idx == first_id:
                    return name, vram, cc
        # Pick highest-VRAM GPU (preferring newer SM on tie)
        best = max(gpus, key=lambda g: (g[2], g[3]))
        if not cvd and len(gpus) > 1 and best[0] != "0":
            os.environ["CUDA_VISIBLE_DEVICES"] = best[0]
        return best[1], best[2], best[3]
    except Exception:
        return "", 0, 0


def detect_apple_silicon() -> Tuple[str, int]:
    """Return (chip_name, mem_gb) on macOS Apple Silicon, or ('', 0) elsewhere."""
    if sys.platform != "darwin":
        return "", 0
    try:
        chip = subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"],
            text=True, stderr=subprocess.DEVNULL,
        ).strip() or "Apple Silicon"
    except Exception:
        chip = "Apple Silicon"
    try:
        mem_bytes = int(subprocess.check_output(
            ["sysctl", "-n", "hw.memsize"],
            text=True, stderr=subprocess.DEVNULL,
        ).strip())
        mem_gb = mem_bytes // (1024 ** 3)
    except Exception:
        mem_gb = 16
    return chip, mem_gb


def _exe(path: Path) -> Path:
    if os.name == "nt":
        win_p = path.with_suffix(".exe")
        if win_p.exists():
            return win_p
    return path


def prefix_cache_flags(
    prefix_cache_ram_gib: Optional[float],
    prefix_cache_slots: Optional[int],
    no_prefix_cache: bool,
) -> List[str]:
    """Engine flags for the prefix cache. Empty unless the user asked for something, so default commands are unchanged."""
    flags: List[str] = []
    if no_prefix_cache:
        return ["--no-prefix-cache"]
    if prefix_cache_slots is not None:
        flags.extend(["--prefix-cache-slots", str(int(prefix_cache_slots))])
    if prefix_cache_ram_gib is not None:
        flags.extend(["--prefix-cache-ram-gib", f"{float(prefix_cache_ram_gib):g}"])
    return flags


def build_default_engine_cmd(
    repo_root: Path,
    models_dir: Path,
    track: str,
    prec_flag: str,
    max_seq: Optional[int],
    kv_mode: Optional[str],
    expert_profile: Optional[str],
    prefix_cache_ram_gib: Optional[float] = None,
    prefix_cache_slots: Optional[int] = None,
    no_prefix_cache: bool = False,
) -> Tuple[List[str], str]:
    """Auto-detect binary, weights, KV precision, and 12 GB / 16 GB expert profile."""
    if sys.platform == "darwin" or track == "metal":
        chip, mem_gb = detect_apple_silicon()
        metal_bin = repo_root / "qwen4_fast_metal"
        if not metal_bin.exists():
            raise FileNotFoundError(f"Metal engine binary not found: {metal_bin}. Run `bash deploy.sh` first.")
        seq = max_seq or (65536 if mem_gb >= 24 else 16384)
        kv = kv_mode or ("bf16" if mem_gb >= 32 else "int8")
        cmd = [
            str(metal_bin),
            "--model", str(models_dir / "iq3_xxs" / "qwen4_iq.q4iq"),
            "--ple-gguf", str(models_dir / "iq3_xxs" / "Qwen4-35B-A3B-ngram-IQ4_NL.gguf"),
            "--dflash", str(models_dir / "iq3_xxs" / "dflash2_q4.q4iq"),
            "--max-seq", str(seq),
            "--kv", kv,
            "--serve-stdin",
        ]
        # Only qwen4_fast_metal has a prefix cache today; the CUDA engines are not given these flags.
        cmd.extend(prefix_cache_flags(prefix_cache_ram_gib, prefix_cache_slots, no_prefix_cache))
        prof = expert_profile
        if not prof:
            cand_a = repo_root / "profiles" / "expert_profile_q4ep.bin"
            cand_b = models_dir / "iq3_xxs" / "expert_profile_q4ep.bin"
            if cand_a.exists():
                prof = str(cand_a)
            elif cand_b.exists():
                prof = str(cand_b)
        if prof:
            cmd.extend(["--expert-profile", prof])
        desc = f"metal iq3_xxs (kv={kv}, max_seq={seq}, chip={chip} {mem_gb} GB)"
        return cmd, desc

    gpu_name, vram_mb, cc_major = detect_nvidia_gpu()
    nvfp4_bin = _exe(repo_root / "qwen4_fast")
    iq_bin = _exe(repo_root / "qwen4_fast_iq")

    if track == "auto":
        nvfp4_weights = models_dir / "nvfp4" / "qwen4_gpu.q4b"
        ud_iq4_weights = models_dir / "ud_iq4_xs" / "qwen4_ud_iq4xs.q4iq"
        iq_weights = models_dir / "iq3_xxs" / "qwen4_iq.q4iq"
        if cc_major >= 12 and vram_mb >= 28000 and nvfp4_bin.exists() and nvfp4_weights.exists():
            track = "nvfp4"
        elif vram_mb >= 22000 and iq_bin.exists() and ud_iq4_weights.exists():
            track = "ud_iq4_xs"
        elif iq_bin.exists() and iq_weights.exists():
            track = "iq3_xxs"
        elif iq_bin.exists() and ud_iq4_weights.exists():
            track = "ud_iq4_xs"
        elif nvfp4_bin.exists() and nvfp4_weights.exists():
            track = "nvfp4"
        else:
            track = "ud_iq4_xs" if vram_mb >= 22000 else "iq3_xxs"

    if track == "nvfp4":
        binary = nvfp4_bin
        if not binary.exists():
            raise FileNotFoundError(f"Engine binary not found: {binary}. Run deploy.sh / deploy.ps1 first.")
        seq = max_seq or 262144
        kv = kv_mode or "fp8"
        cmd = [
            str(binary),
            "--model", str(models_dir / "nvfp4" / "qwen4_gpu.q4b"),
            "--dflash", str(models_dir / "nvfp4" / "dflash2.q4b"),
            "--ple-dir", str(models_dir / "nvfp4" / "ple_fp8"),
            prec_flag,
            "--max-seq", str(seq),
            "--kv", kv,
            "--serve-stdin",
        ]
        desc = f"nvfp4 ({prec_flag}, kv={kv}, max_seq={seq}, gpu={gpu_name or 'CUDA'})"
        return cmd, desc

    binary = iq_bin
    if not binary.exists():
        raise FileNotFoundError(f"Engine binary not found: {binary}. Run deploy.sh / deploy.ps1 first.")
    is_ud_iq4 = (track == "ud_iq4_xs")
    seq = max_seq or (32768 if (0 < vram_mb < 11000) else 65536)
    if kv_mode:
        kv = kv_mode
    elif is_ud_iq4:
        # 4-bit UD-IQ4_XS fits 100% of 10,240 experts in 24 GB VRAM (20.77 / 23.56 GiB) with INT8 KV!
        kv = "bf16" if vram_mb >= 32000 else "int8"
    elif vram_mb >= 22000:
        kv = "bf16"
    else:
        kv = "int8"

    model_path = (
        models_dir / "ud_iq4_xs" / "qwen4_ud_iq4xs.q4iq"
        if is_ud_iq4
        else models_dir / "iq3_xxs" / "qwen4_iq.q4iq"
    )
    cmd = [
        str(binary),
        "--model", str(model_path),
        "--ple-gguf", str(models_dir / "iq3_xxs" / "Qwen4-35B-A3B-ngram-IQ4_NL.gguf"),
        "--dflash", str(models_dir / "iq3_xxs" / "dflash2_q4.q4iq"),
        "--max-seq", str(seq),
        "--kv", kv,
        "--serve-stdin",
    ]
    prof = expert_profile
    if not prof and 0 < vram_mb < (22000 if is_ud_iq4 else 15000):
        cand_a = repo_root / "profiles" / "expert_profile_q4ep.bin"
        cand_b = models_dir / "iq3_xxs" / "expert_profile_q4ep.bin"
        if cand_a.exists():
            prof = str(cand_a)
        elif cand_b.exists():
            prof = str(cand_b)
    if prof:
        cmd.extend(["--expert-profile", prof])
    desc = f"{'ud_iq4_xs' if is_ud_iq4 else 'iq3_xxs'} (kv={kv}, max_seq={seq}, gpu={gpu_name or 'CUDA'})"
    return cmd, desc


def normalize_messages_for_qwen4(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Normalize OpenAI messages so Qwen4's chat_template.jinja never trips on JSON-string tool args."""
    out: List[Dict[str, Any]] = []
    for raw in messages:
        msg = dict(raw)
        if msg.get("content") is None:
            msg["content"] = ""
        if msg.get("role") == "assistant" and msg.get("tool_calls"):
            fixed_calls = []
            for tc in msg["tool_calls"]:
                tc_copy = dict(tc)
                fn = dict(tc_copy.get("function") or {})
                args = fn.get("arguments")
                if isinstance(args, str):
                    s = args.strip()
                    if not s:
                        fn["arguments"] = {}
                    else:
                        try:
                            parsed = json.loads(s)
                            fn["arguments"] = parsed if isinstance(parsed, dict) else {"value": parsed}
                        except Exception:
                            fn["arguments"] = {"raw": s}
                elif args is None:
                    fn["arguments"] = {}
                tc_copy["function"] = fn
                fixed_calls.append(tc_copy)
            msg["tool_calls"] = fixed_calls
        out.append(msg)
    return out


def coerce_param_value(raw_val: str, schema: Optional[Dict[str, Any]]) -> Any:
    """Coerce XML parameter string according to the declared tool JSON schema when present."""
    val = raw_val
    ptype = (schema or {}).get("type")
    if ptype == "string":
        return val
    stripped = val.strip()
    if ptype == "boolean":
        if stripped.lower() == "true":
            return True
        if stripped.lower() == "false":
            return False
    if ptype == "integer":
        try:
            return int(stripped)
        except ValueError:
            pass
    if ptype == "number":
        try:
            parsed = json.loads(stripped)
            if isinstance(parsed, (int, float)) and not isinstance(parsed, bool):
                return parsed
        except Exception:
            try:
                return float(stripped)
            except ValueError:
                pass
    if ptype in ("array", "object") or ptype is None:
        if stripped and stripped[0] in "[{\"0123456789-tfn":
            try:
                parsed = json.loads(stripped)
                if ptype is None and isinstance(parsed, (dict, list, bool, int, float)):
                    return parsed
                if ptype == "array" and isinstance(parsed, list):
                    return parsed
                if ptype == "object" and isinstance(parsed, dict):
                    return parsed
            except Exception:
                pass
    return val


def parse_qwen4_tool_call(body: str, tools: Optional[List[Dict[str, Any]]] = None) -> Optional[Dict[str, Any]]:
    """Parse a single Qwen4 <tool_call>...</tool_call> inner body into an OpenAI function call dict."""
    text = body.strip()
    if not text:
        return None

    # Build schema lookup by function name -> property schemas
    prop_schemas: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for t in (tools or []):
        fn = t.get("function") if isinstance(t, dict) and "function" in t else t
        if isinstance(fn, dict) and fn.get("name"):
            params = fn.get("parameters") or {}
            props = params.get("properties") if isinstance(params, dict) else {}
            prop_schemas[fn["name"]] = props if isinstance(props, dict) else {}

    # Primary Qwen4 format: <function=name><parameter=k>v</parameter></function>
    m_fn = re.search(r"<function=([^>\s]+)>([\s\S]*?)(?:</function>|$)", text)
    if m_fn:
        fn_name = m_fn.group(1).strip()
        fn_body = m_fn.group(2)
        fn_props = prop_schemas.get(fn_name, {})
        args: Dict[str, Any] = {}
        for pm in re.finditer(r"<parameter=([^>\s]+)>\r?\n?([\s\S]*?)\r?\n?</parameter>", fn_body):
            k = pm.group(1).strip()
            v = pm.group(2)
            args[k] = coerce_param_value(v, fn_props.get(k))
        return {
            "id": f"call_{uuid.uuid4().hex[:24]}",
            "type": "function",
            "function": {
                "name": fn_name,
                "arguments": json.dumps(args, ensure_ascii=False),
            },
        }

    # Fallback JSON format: {"name": "...", "arguments": {...}}
    try:
        obj = json.loads(text)
        if isinstance(obj, dict) and obj.get("name"):
            args = obj.get("arguments", {})
            if not isinstance(args, str):
                args = json.dumps(args, ensure_ascii=False)
            return {
                "id": f"call_{uuid.uuid4().hex[:24]}",
                "type": "function",
                "function": {"name": str(obj["name"]), "arguments": args},
            }
    except Exception:
        pass
    return None


class IncrementalDecoder:
    """Safe O(1) streaming BPE decoder that avoids splitting multi-byte UTF-8 characters."""

    def __init__(self, tokenizer: Any):
        self.tokenizer = tokenizer
        self.ids: List[int] = []

    def reset(self) -> None:
        self.ids.clear()

    def push_many(self, token_ids: List[int]) -> str:
        if not token_ids:
            return ""
        self.ids.extend(token_ids)
        text = self.tokenizer.decode(self.ids, skip_special_tokens=False)
        # Hold back incomplete trailing UTF-8 sequence (replacement char), capping buffer at 8 tokens
        if text.endswith("\ufffd") and len(self.ids) < 8:
            return ""
        self.ids.clear()
        return text

    def push(self, token_id: int) -> str:
        self.ids.append(token_id)
        text = self.tokenizer.decode(self.ids, skip_special_tokens=False)
        if text.endswith("\ufffd") and len(self.ids) < 8:
            return ""
        self.ids.clear()
        return text

    def flush(self) -> str:
        if not self.ids:
            return ""
        text = self.tokenizer.decode(self.ids, skip_special_tokens=False)
        self.ids.clear()
        return text


class EngineWorker:
    """Thread-safe manager around the persistent `--serve-stdin` CUDA engine process."""

    def __init__(self, cmd: List[str], default_mode: str = "hybrid", sampling_enabled: bool = False):
        self.cmd = cmd
        self.default_mode = default_mode
        self.sampling_enabled = sampling_enabled
        self.proc: Optional[subprocess.Popen[str]] = None
        self.lock = threading.Lock()
        self.start()

    def start(self) -> None:
        self.stop()
        env = os.environ.copy()
        if sys.platform.startswith("linux"):
            # Expose pip-installed nvidia-cublas-cu12 / nvidia-cuda-runtime-cu12 libs if present
            import site
            extra_libs: List[str] = []
            for sp in site.getsitepackages() + [site.getusersitepackages()]:
                nv = Path(sp) / "nvidia"
                if nv.is_dir():
                    for lib_dir in nv.glob("*/lib"):
                        if lib_dir.is_dir():
                            extra_libs.append(str(lib_dir))
            if extra_libs:
                cur_ld = env.get("LD_LIBRARY_PATH", "")
                env["LD_LIBRARY_PATH"] = ":".join(extra_libs + ([cur_ld] if cur_ld else []))
        print(f"[serve] Starting engine: {' '.join(shlex.quote(c) for c in self.cmd)}", flush=True)
        self.proc = subprocess.Popen(
            self.cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=sys.stderr,
            text=True,
            bufsize=1,
            env=env,
        )
        assert self.proc.stdout is not None
        while True:
            line = self.proc.stdout.readline()
            if not line:
                rc = self.proc.wait()
                raise RuntimeError(f"Engine exited before READY (rc={rc})")
            s = line.strip()
            if s == "READY":
                print("[serve] Engine READY (weights resident in VRAM).", flush=True)
                return
            if s:
                print(f"[engine] {s}", flush=True)

    def stop(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            try:
                assert self.proc.stdin is not None
                self.proc.stdin.write("QUIT\n")
                self.proc.stdin.flush()
                self.proc.wait(timeout=5)
            except Exception:
                self.proc.kill()
        self.proc = None

    def stream_tokens(
        self,
        prompt_ids: List[int],
        max_new: int,
        stop_ids: List[int],
        mode: Optional[str] = None,
        temperature: float = 0.0,
        top_p: float = 1.0,
        top_k: int = 0,
        seed: Optional[int] = None,
    ) -> Iterable[Tuple[str, Any]]:
        """
        Yield ('tokens', [id, ...]) as each speculative verify step completes,
        ending with ('done', stats_dict) or raising RuntimeError on ERR.
        """
        use_mode = mode or self.default_mode
        stops_csv = ",".join(str(x) for x in stop_ids) if stop_ids else "-"
        prompt_csv = ",".join(str(x) for x in prompt_ids)
        if self.sampling_enabled:
            eff_seed = int(seed) if seed is not None else (int.from_bytes(os.urandom(8), "little") & ((1 << 63) - 1))
            req_line = (
                f"GEN_S {use_mode} {max_new} {float(temperature):.6g} {float(top_p):.6g} "
                f"{int(top_k)} {eff_seed} {stops_csv} {prompt_csv}\n"
            )
        else:
            req_line = f"GEN {use_mode} {max_new} {stops_csv} {prompt_csv}\n"

        with self.lock:
            if self.proc is None or self.proc.poll() is not None:
                self.start()
            assert self.proc is not None and self.proc.stdin is not None and self.proc.stdout is not None
            try:
                self.proc.stdin.write(req_line)
                self.proc.stdin.flush()
            except BrokenPipeError:
                self.start()
                assert self.proc is not None and self.proc.stdin is not None and self.proc.stdout is not None
                self.proc.stdin.write(req_line)
                self.proc.stdin.flush()

            finished = False
            try:
                while True:
                    line = self.proc.stdout.readline()
                    if not line:
                        rc = self.proc.wait()
                        self.proc = None
                        finished = True
                        raise RuntimeError(f"Engine process crashed mid-generation (rc={rc})")
                    s = line.strip()
                    if not s:
                        continue
                    if s.startswith("T "):
                        ids = [int(x) for x in s[2:].split(",") if x]
                        yield ("tokens", ids)
                    elif s.startswith("DONE "):
                        finished = True
                        parts = s.split()
                        stats = {
                            "completion_tokens": int(parts[1]) if len(parts) > 1 else 0,
                            "prefill_tps": float(parts[2]) if len(parts) > 2 else 0.0,
                            "decode_tps": float(parts[3]) if len(parts) > 3 else 0.0,
                            "avg_accept": float(parts[4]) if len(parts) > 4 else 1.0,
                        }
                        yield ("done", stats)
                        return
                    elif s.startswith("ERR "):
                        finished = True
                        raise ValueError(s[4:])
            finally:
                # If client cancelled/disconnected mid-stream (e.g. Esc in OpenCode or Stop in UI),
                # drain remaining engine output until DONE/ERR before releasing lock so protocol never desyncs!
                if not finished and self.proc is not None and self.proc.stdout is not None:
                    while True:
                        dline = self.proc.stdout.readline()
                        if not dline:
                            self.proc = None
                            break
                        ds = dline.strip()
                        if ds.startswith("DONE ") or ds.startswith("ERR "):
                            break


class ServerContext:
    def __init__(
        self,
        worker: EngineWorker,
        tokenizer: Any,
        model_id: str,
        default_reasoning_effort: str,
        default_max_tokens: int,
        backend_desc: str,
        max_seq: int = 65536,
        track: str = "auto",
        api_key: str = "",
        default_temp: Optional[float] = None,
        default_top_p: float = 0.95,
        default_top_k: int = 20,
    ):
        self.worker = worker
        self.tokenizer = tokenizer
        self.model_id = model_id
        self.default_reasoning_effort = default_reasoning_effort
        self.default_max_tokens = default_max_tokens
        self.backend_desc = backend_desc
        self.max_seq = max_seq
        self.track = track
        self.api_key = api_key
        self._temp_explicit = default_temp is not None
        if default_temp is not None:
            self.default_temp = max(0.0, float(default_temp))
        else:
            self.default_temp = 1.0 if getattr(worker, "sampling_enabled", False) else 0.0
        self.default_top_p = float(default_top_p)
        self.default_top_k = int(default_top_k)

        # Live telemetry state
        self.start_time = time.monotonic()
        self._stats_lock = threading.Lock()
        self.requests_total: int = 0
        self.active_requests: int = 0
        self.last_prompt_tokens: int = 0
        self.last_completion_tokens: int = 0
        self.last_prefill_tps: float = 0.0
        self.last_decode_tps: float = 0.0
        self.last_avg_accept: float = 1.0
        self.last_finish_reason: str = ""
        self._mem_cache_ts: float = 0.0
        self._mem_cache: Dict[str, Any] = {}

        # Resolve special token IDs dynamically from tokenizer (with verified Qwen4 fallbacks)
        def tok_id(tok_str: str, fallback: int) -> int:
            v = tokenizer.convert_tokens_to_ids(tok_str)
            return int(v) if isinstance(v, int) and v >= 0 else fallback

        self.id_im_end = tok_id("<|im_end|>", STOP_TOKEN_IM_END)
        self.id_eos = tok_id("<|endoftext|>", STOP_TOKEN_EOS)
        self.id_think_start = tok_id("<think>", TOK_THINK_START)
        self.id_think_end = tok_id("</think>", TOK_THINK_END)
        self.id_tc_start = tok_id("<tool_call>", TOK_TOOL_CALL_START)
        self.id_tc_end = tok_id("</tool_call>", TOK_TOOL_CALL_END)
        self.stop_ids = sorted({self.id_im_end, self.id_eos})

    def begin_request(self) -> None:
        with self._stats_lock:
            self.requests_total += 1
            self.active_requests += 1

    def end_request(
        self,
        prompt_tokens: int = 0,
        stats: Optional[Dict[str, Any]] = None,
        finish_reason: str = "",
    ) -> None:
        with self._stats_lock:
            self.active_requests = max(0, self.active_requests - 1)
            if stats is not None or finish_reason:
                self.last_prompt_tokens = int(prompt_tokens)
                if stats is not None:
                    self.last_completion_tokens = int(stats.get("completion_tokens", 0))
                    self.last_prefill_tps = float(stats.get("prefill_tps", 0.0))
                    self.last_decode_tps = float(stats.get("decode_tps", 0.0))
                    self.last_avg_accept = float(stats.get("avg_accept", 1.0))
                if finish_reason:
                    self.last_finish_reason = finish_reason

    def _get_gpu_memory_cached(self) -> Dict[str, Any]:
        now = time.monotonic()
        with self._stats_lock:
            if self._mem_cache_ts > 0.0 and (now - self._mem_cache_ts) < 2.0:
                return dict(self._mem_cache)
        mem = probe_gpu_memory()
        with self._stats_lock:
            self._mem_cache = mem
            self._mem_cache_ts = time.monotonic()
            return dict(self._mem_cache)

    def get_telemetry(self) -> Dict[str, Any]:
        mem = self._get_gpu_memory_cached()
        with self._stats_lock:
            snap = {
                "requests_total": self.requests_total,
                "active_requests": self.active_requests,
                "last_prompt_tokens": self.last_prompt_tokens,
                "last_completion_tokens": self.last_completion_tokens,
                "last_prefill_tps": round(self.last_prefill_tps, 2),
                "last_decode_tps": round(self.last_decode_tps, 2),
                "last_avg_accept": round(self.last_avg_accept, 2),
                "last_finish_reason": self.last_finish_reason,
            }
        return {
            "status": "ok",
            "service": "qwen4_fast",
            "model": self.model_id,
            "backend": self.backend_desc,
            "track": self.track,
            "max_seq": self.max_seq,
            "mode": getattr(self.worker, "default_mode", "hybrid"),
            "sampling_enabled": bool(getattr(self.worker, "sampling_enabled", False)),
            "default_temp": self.default_temp,
            "default_top_p": self.default_top_p,
            "default_top_k": self.default_top_k,
            "default_reasoning_effort": self.default_reasoning_effort,
            "pid": os.getpid(),
            "uptime_sec": round(time.monotonic() - self.start_time, 1),
            **snap,
            "vram_used_mb": mem.get("gpu_vram_used_mb"),
            "vram_total_mb": mem.get("gpu_vram_total_mb"),
            "gpu_vram_used_mb": mem.get("gpu_vram_used_mb"),
            "gpu_vram_total_mb": mem.get("gpu_vram_total_mb"),
            "gpu_name": mem.get("gpu_name", ""),
            "gpu_util_pct": mem.get("gpu_util_pct"),
            "gpu_temp_c": mem.get("gpu_temp_c"),
            "memory_type": mem.get("memory_type", ""),
        }

    def extract_mode(self, body: Dict[str, Any]) -> Optional[str]:
        raw = body.get("qwen4_mode") if body.get("qwen4_mode") is not None else body.get("mode")
        if isinstance(raw, str):
            m = raw.strip().lower()
            if m in VALID_DECODE_MODES:
                return m
        return None

    def extract_sampling(
        self,
        body: Dict[str, Any],
        starts_in_think: Optional[bool] = None,
    ) -> Tuple[float, float, int, Optional[int]]:
        temp = body.get("temperature")
        if temp is not None:
            temp_f = max(0.0, float(temp))
        elif self._temp_explicit:
            temp_f = self.default_temp
        elif getattr(self.worker, "sampling_enabled", False):
            # Official Qwen4 defaults: Thinking Mode temp=1.0, Non-Thinking temp=0.7
            temp_f = 0.7 if starts_in_think is False else 1.0
        else:
            temp_f = 0.0
        tp = body.get("top_p")
        top_p_f = self.default_top_p if tp is None else max(0.0, min(1.0, float(tp)))
        tk = body.get("top_k")
        top_k_i = self.default_top_k if tk is None else max(0, int(tk))
        sd = body.get("seed")
        seed_i = int(sd) if (sd is not None and sd != "") else None
        return temp_f, top_p_f, top_k_i, seed_i

    def encode_chat(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]],
        body: Dict[str, Any],
    ) -> Tuple[List[int], bool]:
        """Encode OpenAI chat messages using Qwen4's exact Jinja template. Returns (ids, starts_in_think)."""
        norm_msgs = normalize_messages_for_qwen4(messages)
        ctk = body.get("chat_template_kwargs") or {}
        if not isinstance(ctk, dict):
            ctk = {}
        effort = body.get("reasoning_effort") or ctk.get("reasoning_effort")
        if not effort and isinstance(body.get("reasoning"), dict):
            effort = body["reasoning"].get("effort")
        if isinstance(effort, str):
            effort = {
                "none": "off",
                "off": "off",
                "minimal": "low",
                "low": "low",
                "medium": "high",
                "high": "high",
                "xhigh": "xhigh",
            }.get(effort.strip().lower(), effort.strip().lower())
        enable_thinking = ctk.get("enable_thinking")
        preserve_thinking = ctk.get("preserve_thinking")

        kwargs: Dict[str, Any] = {
            "add_generation_prompt": True,
            "tokenize": True,
        }
        if tools:
            kwargs["tools"] = tools
        if preserve_thinking is not None:
            kwargs["preserve_thinking"] = bool(preserve_thinking)

        if enable_thinking is False or effort == "off":
            kwargs["enable_thinking"] = False
            starts_in_think = False
        elif effort in ("xhigh", "high", "low"):
            kwargs["reasoning_effort"] = effort
            starts_in_think = True
        elif enable_thinking is True:
            kwargs["enable_thinking"] = True
            starts_in_think = True
        else:
            if self.default_reasoning_effort == "off":
                kwargs["enable_thinking"] = False
                starts_in_think = False
            else:
                kwargs["reasoning_effort"] = self.default_reasoning_effort
                starts_in_think = True

        encoded = self.tokenizer.apply_chat_template(norm_msgs, **kwargs)
        # Newer transformers may return BatchEncoding or dict with 'input_ids'
        if hasattr(encoded, "get") and "input_ids" in encoded:
            ids = list(encoded["input_ids"])
        elif isinstance(encoded, dict) and "input_ids" in encoded:
            ids = list(encoded["input_ids"])
        else:
            ids = list(encoded)
        return [int(x) for x in ids], starts_in_think


class LightweightQwen4Tokenizer:
    """Zero-transformers fallback using only `tokenizers` + `jinja2`."""

    def __init__(self, tok_dir: Path):
        from tokenizers import Tokenizer
        import jinja2

        self._tok = Tokenizer.from_file(str(tok_dir / "tokenizer.json"))
        tpl_text = (tok_dir / "chat_template.jinja").read_text(encoding="utf-8")
        # Strip HF training-only {% generation %} markers for inference rendering
        tpl_text = re.sub(r"\{%-?\s*(?:end)?generation\s*-?%\}", "", tpl_text)
        env = jinja2.Environment(
            trim_blocks=False,
            lstrip_blocks=False,
            keep_trailing_newline=True,
        )
        env.filters["tojson"] = lambda v: json.dumps(v, ensure_ascii=False)
        env.filters["items"] = lambda d: d.items()
        def _raise(msg: str):
            raise ValueError(msg)
        env.globals["raise_exception"] = _raise
        self._tpl = env.from_string(tpl_text)

    def convert_tokens_to_ids(self, tok_str: str) -> int:
        tid = self._tok.token_to_id(tok_str)
        return int(tid) if tid is not None else -1

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        return [int(x) for x in self._tok.encode(text, add_special_tokens=add_special_tokens).ids]

    def decode(self, ids: List[int], skip_special_tokens: bool = False) -> str:
        return self._tok.decode(ids, skip_special_tokens=skip_special_tokens)

    def apply_chat_template(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        add_generation_prompt: bool = True,
        tokenize: bool = True,
        enable_thinking: Optional[bool] = None,
        reasoning_effort: Optional[str] = None,
        preserve_thinking: Optional[bool] = None,
        **_extra: Any,
    ) -> Any:
        tpl_kwargs: Dict[str, Any] = dict(
            messages=messages,
            tools=tools or [],
            add_generation_prompt=add_generation_prompt,
            enable_thinking=enable_thinking,
            reasoning_effort=reasoning_effort,
        )
        if preserve_thinking is not None:
            tpl_kwargs["preserve_thinking"] = preserve_thinking
        rendered = self._tpl.render(**tpl_kwargs)
        if not tokenize:
            return rendered
        return self._tok.encode(rendered, add_special_tokens=False).ids


def load_qwen4_tokenizer(tok_dir: Path) -> Any:
    if (tok_dir / "tokenizer.json").is_file() and (tok_dir / "chat_template.jinja").is_file():
        try:
            return LightweightQwen4Tokenizer(tok_dir)
        except Exception:
            pass
    try:
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained(str(tok_dir), trust_remote_code=False)
    except ImportError:
        return LightweightQwen4Tokenizer(tok_dir)



# ---------------------------------------------------------------------------
# Optional web search (POST /v1/search) — Python stdlib only, opt-in from the UI.
# The query is sent to DuckDuckGo's HTML endpoint only when the user explicitly
# toggles Web Search on in the chat UI. No cookies, no API keys, no tracking params.
# ---------------------------------------------------------------------------

SEARCH_ENDPOINTS = (
    "https://html.duckduckgo.com/html/",
    "https://lite.duckduckgo.com/lite/",
)
SEARCH_TIMEOUT_SEC = 8.0
SEARCH_MAX_QUERY_CHARS = 500
SEARCH_MAX_RESULTS = 10
SEARCH_USER_AGENT = "Mozilla/5.0 (X11; Linux x86_64) qwen4_fast-local-search/1.0"


def _ddg_unwrap_url(href: str) -> str:
    """Resolve DuckDuckGo redirect links (//duckduckgo.com/l/?uddg=...) to the real target URL."""
    href = (href or "").strip()
    if not href:
        return ""
    if href.startswith("//"):
        href = "https:" + href
    elif href.startswith("/"):
        href = "https://duckduckgo.com" + href
    try:
        u = urllib.parse.urlparse(href)
    except ValueError:
        return ""
    if u.hostname and u.hostname.endswith("duckduckgo.com") and u.path.startswith("/l/"):
        target = urllib.parse.parse_qs(u.query).get("uddg", [""])[0]
        href = target or ""
        try:
            u = urllib.parse.urlparse(href)
        except ValueError:
            return ""
    if u.scheme not in ("http", "https") or not u.hostname:
        return ""
    if u.hostname.endswith("duckduckgo.com") and ("y.js" in u.path or "ad_domain" in u.query):
        return ""  # sponsored result
    return href


class _DDGResultParser(HTMLParser):
    """Extract (title, url, snippet) from DuckDuckGo HTML *or* Lite result pages."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.results: List[Dict[str, str]] = []
        self._cur: Optional[Dict[str, str]] = None
        self._capture: Optional[str] = None  # "title" | "snippet"
        self._capture_tag = ""
        self._depth = 0
        self._buf: List[str] = []

    @staticmethod
    def _classes(attrs: List[Tuple[str, Optional[str]]]) -> List[str]:
        for k, v in attrs:
            if k == "class" and v:
                return v.split()
        return []

    def _start_capture(self, kind: str, tag: str) -> None:
        self._capture = kind
        self._capture_tag = tag
        self._depth = 1
        self._buf = []

    def _end_capture(self) -> None:
        text = re.sub(r"\s+", " ", "".join(self._buf)).strip()
        if self._cur is not None and self._capture:
            if self._capture == "title":
                self._cur["title"] = text
            elif not self._cur.get("snippet"):
                self._cur["snippet"] = text
        self._capture = None
        self._buf = []

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        if self._capture:
            if tag == self._capture_tag:
                self._depth += 1
            return
        cls = self._classes(attrs)
        if tag == "a" and ("result__a" in cls or "result-link" in cls):
            href = dict(attrs).get("href") or ""
            url = _ddg_unwrap_url(href)
            if url:
                self._flush()
                self._cur = {"title": "", "url": url, "snippet": ""}
                self._start_capture("title", tag)
            return
        if self._cur is not None and ("result__snippet" in cls or "result-snippet" in cls):
            self._start_capture("snippet", tag)

    def handle_endtag(self, tag: str) -> None:
        if self._capture and tag == self._capture_tag:
            self._depth -= 1
            if self._depth <= 0:
                self._end_capture()

    def handle_data(self, data: str) -> None:
        if self._capture:
            self._buf.append(data)

    def _flush(self) -> None:
        if self._cur and self._cur.get("url") and self._cur.get("title"):
            if all(r["url"] != self._cur["url"] for r in self.results):
                self.results.append(self._cur)
        self._cur = None

    def close(self) -> None:
        super().close()
        if self._capture:
            self._end_capture()
        self._flush()


def parse_ddg_results(html_text: str, max_results: int = 5) -> List[Dict[str, str]]:
    parser = _DDGResultParser()
    try:
        parser.feed(html_text)
        parser.close()
    except Exception:
        pass
    out: List[Dict[str, str]] = []
    for r in parser.results:
        out.append({
            "title": r["title"][:300],
            "url": r["url"][:2000],
            "snippet": (r.get("snippet") or "")[:600],
        })
        if len(out) >= max_results:
            break
    return out


def web_search_ddg(query: str, max_results: int = 5, timeout: float = SEARCH_TIMEOUT_SEC) -> Dict[str, Any]:
    """Query DuckDuckGo HTML (falling back to Lite). Never raises; returns {query, results[, error]}."""
    query = re.sub(r"\s+", " ", query or "").strip()[:SEARCH_MAX_QUERY_CHARS]
    max_results = max(1, min(SEARCH_MAX_RESULTS, int(max_results or 5)))
    if not query:
        return {"query": "", "results": [], "error": "empty query"}
    last_err = ""
    deadline = time.monotonic() + timeout
    for endpoint in SEARCH_ENDPOINTS:
        remaining = deadline - time.monotonic()
        if remaining <= 0.5:
            break
        data = urllib.parse.urlencode({"q": query, "kl": "wt-wt"}).encode("utf-8")
        req = urllib.request.Request(endpoint, data=data, method="POST", headers={
            "User-Agent": SEARCH_USER_AGENT,
            "Accept": "text/html,application/xhtml+xml",
            "Accept-Language": "en-US,en;q=0.8",
            "Content-Type": "application/x-www-form-urlencoded",
        })
        try:
            with urllib.request.urlopen(req, timeout=remaining) as resp:
                raw = resp.read(2_000_000)
                charset = resp.headers.get_content_charset() or "utf-8"
            results = parse_ddg_results(raw.decode(charset, errors="replace"), max_results)
            if results:
                return {"query": query, "results": results}
            last_err = "no results"
        except urllib.error.HTTPError as e:
            last_err = f"search provider returned HTTP {e.code}"
        except (urllib.error.URLError, OSError, ValueError) as e:
            reason = getattr(e, "reason", e)
            last_err = f"search unavailable (offline?): {reason}"
    return {"query": query, "results": [], "error": last_err or "search timed out"}


def make_handler(ctx: ServerContext):
    class OpenAIHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            sys.stderr.write(f"[http] {self.address_string()} - {fmt % args}\n")

        def _is_allowed_origin(self, origin: str) -> bool:
            if not origin:
                return True
            try:
                from urllib.parse import urlparse
                u = urlparse(origin)
                if u.scheme not in ("http", "https") or not u.hostname:
                    return False
                host_hdr = (self.headers.get("Host") or "").strip().lower()
                origin_host = (u.netloc or "").strip().lower()
                if host_hdr and origin_host == host_hdr:
                    return True
                if u.hostname.lower() in ("127.0.0.1", "localhost", "::1"):
                    return True
                extra = os.environ.get("QWEN4_CORS_ORIGINS", "")
                if extra:
                    allowed = {x.strip().rstrip("/") for x in extra.split(",") if x.strip()}
                    if origin.rstrip("/") in allowed:
                        return True
            except Exception:
                return False
            return False

        def _send_cors(self) -> None:
            origin = (self.headers.get("Origin") or "").strip()
            if origin and self._is_allowed_origin(origin):
                self.send_header("Access-Control-Allow-Origin", origin)
                self.send_header("Vary", "Origin")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header(
                "Access-Control-Allow-Headers",
                "Authorization, Content-Type, X-Requested-With, x-api-key, anthropic-version",
            )

        def _is_loopback(self) -> bool:
            ip = (self.client_address[0] if self.client_address else "") or ""
            return ip in ("127.0.0.1", "::1", "::ffff:127.0.0.1")

        def _check_auth(self) -> bool:
            origin = (self.headers.get("Origin") or "").strip()
            if origin and not self._is_allowed_origin(origin):
                self._send_json(403, {"error": {"message": "Origin not allowed", "type": "forbidden_error"}})
                return False
            if not ctx.api_key or self._is_loopback():
                return True
            auth = self.headers.get("Authorization", "")
            xkey = self.headers.get("x-api-key", "")
            if auth == f"Bearer {ctx.api_key}" or xkey == ctx.api_key:
                return True
            self._send_json(401, {"error": {"message": "Unauthorized — include Authorization: Bearer <token>", "type": "authentication_error"}})
            return False

        def _send_json(self, code: int, payload: Dict[str, Any]) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            try:
                self.send_response(code)
                self._send_cors()
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def do_OPTIONS(self) -> None:
            origin = (self.headers.get("Origin") or "").strip()
            if origin and not self._is_allowed_origin(origin):
                self.send_response(403)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            self.send_response(204)
            self._send_cors()
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path in ("/", "/index.html"):
                ui_path = Path(__file__).resolve().parent / "chat_ui.html"
                if ui_path.exists():
                    raw = ui_path.read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                    return
            if path == "/manifest.webmanifest":
                self._send_json(200, {
                    "name": "qwen4_fast Local Chat",
                    "short_name": "qwen4_fast",
                    "start_url": "/",
                    "display": "standalone",
                    "background_color": "#0a0a0b",
                    "theme_color": "#0a0a0b",
                })
                return
            if path in ("/health", "/v1/health"):
                self._send_json(200, {
                    "status": "ok",
                    "service": "qwen4_fast",
                    "model": ctx.model_id,
                    "max_seq": ctx.max_seq,
                    "track": ctx.track,
                    "backend": ctx.backend_desc,
                    "mode": getattr(ctx.worker, "default_mode", "hybrid"),
                    "sampling_enabled": bool(getattr(ctx.worker, "sampling_enabled", False)),
                    "features": ["search"],
                    "pid": os.getpid(),
                })
                return
            if path in ("/v1/telemetry", "/telemetry", "/metrics.json"):
                if not self._check_auth():
                    return
                self._send_json(200, ctx.get_telemetry())
                return
            if path in ("/v1/models", "/models"):
                if not self._check_auth():
                    return
                now = int(time.time())
                self._send_json(200, {
                    "object": "list",
                    "data": [
                        {
                            "id": ctx.model_id,
                            "object": "model",
                            "created": now,
                            "owned_by": "qwen4_fast",
                        },
                        {
                            "id": "Qwen4-35B-A3B",
                            "object": "model",
                            "created": now,
                            "owned_by": "qwen4_fast",
                        },
                    ],
                })
                return
            self._send_json(404, {"error": {"message": f"Not found: {path}", "type": "invalid_request_error"}})

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            if path in ("/v1/search", "/search"):
                self._handle_search()
                return
            if path not in (
                "/v1/chat/completions", "/chat/completions",
                "/v1/messages", "/messages",
                "/v1/messages/count_tokens", "/messages/count_tokens",
                "/v1/responses", "/responses",
            ):
                self._send_json(404, {"error": {"message": f"Not found: {path}", "type": "invalid_request_error"}})
                return
            if not self._check_auth():
                return

            try:
                clen = int(self.headers.get("Content-Length", "0"))
                raw_body = self.rfile.read(clen)
                body = json.loads(raw_body.decode("utf-8"))
            except Exception as e:
                self._send_json(400, {"error": {"message": f"Invalid JSON body: {e}", "type": "invalid_request_error"}})
                return

            if path in ("/v1/messages/count_tokens", "/messages/count_tokens"):
                self._handle_anthropic_count_tokens(body)
                return
            if path in ("/v1/messages", "/messages"):
                self._handle_anthropic_messages(body)
                return
            if path in ("/v1/responses", "/responses"):
                self._handle_openai_responses(body)
                return

            messages = body.get("messages")
            if not isinstance(messages, list) or not messages:
                self._send_json(400, {"error": {"message": "`messages` must be a non-empty list", "type": "invalid_request_error"}})
                return

            model_name = body.get("model") or ctx.model_id
            tools = body.get("tools")
            stream = bool(body.get("stream", False))
            include_usage = bool((body.get("stream_options") or {}).get("include_usage", False))
            max_tokens = body.get("max_completion_tokens") or body.get("max_tokens") or ctx.default_max_tokens
            try:
                max_tokens = max(1, int(max_tokens))
            except Exception:
                max_tokens = ctx.default_max_tokens

            raw_stops = body.get("stop")
            stop_strings: List[str] = []
            if isinstance(raw_stops, str) and raw_stops:
                stop_strings = [raw_stops]
            elif isinstance(raw_stops, list):
                stop_strings = [s for s in raw_stops if isinstance(s, str) and s]

            try:
                prompt_ids, starts_in_think = ctx.encode_chat(messages, tools, body)
            except Exception as e:
                self._send_json(400, {"error": {"message": f"Chat template encoding failed: {e}", "type": "invalid_request_error"}})
                return

            req_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
            created = int(time.time())
            prompt_tok_count = len(prompt_ids)
            if prompt_tok_count >= ctx.max_seq - 16:
                self._send_json(400, {
                    "error": {
                        "message": f"This model's maximum context length is {ctx.max_seq} tokens. However, your messages resulted in {prompt_tok_count} tokens.",
                        "type": "invalid_request_error",
                        "param": "messages",
                        "code": "context_length_exceeded",
                    }
                })
                return

            max_tokens = min(max_tokens, max(1, ctx.max_seq - prompt_tok_count - 16))
            sampling = ctx.extract_sampling(body, starts_in_think=starts_in_think)
            req_mode = ctx.extract_mode(body)
            if stream:
                self._handle_stream(
                    req_id, created, model_name, prompt_ids, prompt_tok_count,
                    max_tokens, starts_in_think, tools, stop_strings, include_usage,
                    sampling=sampling,
                    req_mode=req_mode,
                )
            else:
                self._handle_non_stream(
                    req_id, created, model_name, prompt_ids, prompt_tok_count,
                    max_tokens, starts_in_think, tools, stop_strings,
                    sampling=sampling,
                    req_mode=req_mode,
                )

        def _handle_search(self) -> None:
            """POST /v1/search {"query": str, "max_results": int} -> {"query", "results": [{title,url,snippet}]}."""
            if not self._check_auth():
                return
            try:
                clen = int(self.headers.get("Content-Length", "0"))
                if clen < 0 or clen > 64 * 1024:
                    raise ValueError("body too large")
                body = json.loads(self.rfile.read(clen).decode("utf-8") or "{}")
                if not isinstance(body, dict):
                    raise ValueError("body must be a JSON object")
            except Exception as e:
                self._send_json(400, {"error": {"message": f"Invalid JSON body: {e}", "type": "invalid_request_error"}})
                return
            query = body.get("query")
            if not isinstance(query, str) or not query.strip():
                self._send_json(400, {"error": {"message": "`query` must be a non-empty string", "type": "invalid_request_error"}})
                return
            try:
                max_results = int(body.get("max_results", 5))
            except (TypeError, ValueError):
                max_results = 5
            result = web_search_ddg(query, max_results=max_results)
            sys.stderr.write(f"[search] results={len(result.get('results', []))}"
                             f"{' error=' + result['error'] if result.get('error') else ''}\n")
            self._send_json(200, result)

        def _send_sse_event(self, event_name: str, obj: Dict[str, Any]) -> bool:
            chunk = f"event: {event_name}\ndata: {json.dumps(obj, ensure_ascii=False)}\n\n".encode("utf-8")
            try:
                self.wfile.write(chunk)
                self.wfile.flush()
                return True
            except (BrokenPipeError, ConnectionResetError):
                return False

        def _handle_anthropic_count_tokens(self, body: Dict[str, Any]) -> None:
            """Native Anthropic POST /v1/messages/count_tokens for Claude Code."""
            raw_msgs = body.get("messages") or []
            oa_msgs: List[Dict[str, Any]] = []
            sys_val = body.get("system")
            if isinstance(sys_val, str) and sys_val:
                oa_msgs.append({"role": "system", "content": sys_val})
            elif isinstance(sys_val, list):
                st = "\n".join(b.get("text", "") for b in sys_val if isinstance(b, dict) and b.get("type") == "text")
                if st:
                    oa_msgs.append({"role": "system", "content": st})
            for m in raw_msgs:
                if not isinstance(m, dict):
                    continue
                c = m.get("content", "")
                if isinstance(c, list):
                    c = "\n".join(b.get("text", "") for b in c if isinstance(b, dict) and b.get("type") == "text")
                oa_msgs.append({"role": m.get("role", "user"), "content": str(c)})
            if not oa_msgs:
                self._send_json(200, {"input_tokens": 0})
                return
            try:
                ids, _ = ctx.encode_chat(oa_msgs, None, {})
                self._send_json(200, {"input_tokens": len(ids)})
            except Exception:
                approx = sum(len(str(m.get("content", ""))) for m in oa_msgs) // 4
                self._send_json(200, {"input_tokens": max(1, approx)})

        def _handle_anthropic_messages(self, body: Dict[str, Any]) -> None:
            """Native Anthropic /v1/messages endpoint for official Claude Code (`claude`)."""
            raw_msgs = body.get("messages")
            if not isinstance(raw_msgs, list) or not raw_msgs:
                self._send_json(400, {"type": "error", "error": {"type": "invalid_request_error", "message": "messages must be a non-empty list"}})
                return

            oa_msgs: List[Dict[str, Any]] = []
            sys_val = body.get("system")
            if isinstance(sys_val, str) and sys_val:
                oa_msgs.append({"role": "system", "content": sys_val})
            elif isinstance(sys_val, list):
                sys_txt = "\n".join(b.get("text", "") for b in sys_val if isinstance(b, dict) and b.get("type") == "text")
                if sys_txt:
                    oa_msgs.append({"role": "system", "content": sys_txt})

            for m in raw_msgs:
                role = m.get("role", "user")
                content = m.get("content", "")
                if isinstance(content, str):
                    oa_msgs.append({"role": role, "content": content})
                    continue
                if not isinstance(content, list):
                    oa_msgs.append({"role": role, "content": str(content)})
                    continue
                text_parts: List[str] = []
                tool_calls: List[Dict[str, Any]] = []
                tool_results: List[Dict[str, Any]] = []
                for blk in content:
                    if not isinstance(blk, dict):
                        continue
                    btype = blk.get("type")
                    if btype == "text":
                        text_parts.append(blk.get("text", ""))
                    elif btype == "tool_use":
                        tool_calls.append({
                            "id": blk.get("id") or f"call_{uuid.uuid4().hex[:12]}",
                            "type": "function",
                            "function": {
                                "name": blk.get("name", ""),
                                "arguments": json.dumps(blk.get("input", {}), ensure_ascii=False),
                            },
                        })
                    elif btype == "tool_result":
                        rc = blk.get("content", "")
                        if isinstance(rc, list):
                            rc = "\n".join(x.get("text", "") for x in rc if isinstance(x, dict) and x.get("type") == "text")
                        tool_results.append({
                            "role": "tool",
                            "tool_call_id": blk.get("tool_use_id", ""),
                            "content": str(rc),
                        })
                if role == "assistant":
                    msg_obj: Dict[str, Any] = {"role": "assistant", "content": "\n".join(text_parts)}
                    if tool_calls:
                        msg_obj["tool_calls"] = tool_calls
                    oa_msgs.append(msg_obj)
                else:
                    for tr in tool_results:
                        oa_msgs.append(tr)
                    if text_parts:
                        oa_msgs.append({"role": "user", "content": "\n".join(text_parts)})

            oa_tools: Optional[List[Dict[str, Any]]] = None
            if isinstance(body.get("tools"), list) and body["tools"]:
                oa_tools = []
                for t in body["tools"]:
                    if isinstance(t, dict) and t.get("name"):
                        oa_tools.append({
                            "type": "function",
                            "function": {
                                "name": t["name"],
                                "description": t.get("description", ""),
                                "parameters": t.get("input_schema") or {"type": "object", "properties": {}},
                            },
                        })

            fake_oa_body: Dict[str, Any] = {}
            th = body.get("thinking")
            if isinstance(th, dict) and th.get("type") == "disabled":
                fake_oa_body["reasoning_effort"] = "off"
            elif isinstance(th, dict) and th.get("type") == "enabled":
                fake_oa_body["reasoning_effort"] = "high"
            elif body.get("reasoning_effort"):
                fake_oa_body["reasoning_effort"] = body["reasoning_effort"]

            model_name = body.get("model") or ctx.model_id
            stream = bool(body.get("stream", False))
            max_tokens = max(1, int(body.get("max_tokens") or ctx.default_max_tokens))

            try:
                prompt_ids, starts_in_think = ctx.encode_chat(oa_msgs, oa_tools, fake_oa_body)
            except Exception as e:
                self._send_json(400, {"type": "error", "error": {"type": "invalid_request_error", "message": str(e)}})
                return

            msg_id = f"msg_{uuid.uuid4().hex[:24]}"
            in_toks = len(prompt_ids)
            if in_toks >= ctx.max_seq - 16:
                self._send_json(400, {
                    "type": "error",
                    "error": {
                        "type": "invalid_request_error",
                        "code": "context_length_exceeded",
                        "message": f"This model's maximum context length is {ctx.max_seq} tokens. However, your messages resulted in {in_toks} tokens.",
                    },
                })
                return

            s_temp, s_top_p, s_top_k, s_seed = ctx.extract_sampling(body, starts_in_think=starts_in_think)
            req_mode = ctx.extract_mode(body)

            if not stream:
                in_think = starts_in_think
                in_tool = False
                think_ids: List[int] = []
                content_ids: List[int] = []
                tool_blocks: List[List[int]] = []
                cur_tool: List[int] = []
                hit_eos = False
                stats: Dict[str, Any] = {"completion_tokens": 0, "prefill_tps": 0.0, "decode_tps": 0.0, "avg_accept": 1.0}
                stop_reason = ""
                ended = False
                ctx.begin_request()
                try:
                    try:
                        for ev_type, payload in ctx.worker.stream_tokens(
                            prompt_ids, max_tokens, ctx.stop_ids,
                            mode=req_mode, temperature=s_temp, top_p=s_top_p, top_k=s_top_k, seed=s_seed,
                        ):
                            if ev_type == "done":
                                stats = payload
                                break
                            for tid in payload:
                                if tid in ctx.stop_ids:
                                    hit_eos = True
                                    continue
                                if in_tool:
                                    if tid == ctx.id_tc_end:
                                        tool_blocks.append(list(cur_tool)); cur_tool.clear(); in_tool = False
                                    else:
                                        cur_tool.append(tid)
                                    continue
                                if tid == ctx.id_think_start:
                                    in_think = True; continue
                                if tid == ctx.id_think_end and in_think:
                                    in_think = False; continue
                                if tid == ctx.id_tc_start:
                                    in_tool = True; cur_tool.clear(); continue
                                (think_ids if in_think else content_ids).append(tid)
                    except ValueError as e:
                        self._send_json(400, {"type": "error", "error": {"type": "invalid_request_error", "message": str(e)}})
                        return
                    except Exception as e:
                        self._send_json(500, {"type": "error", "error": {"type": "api_error", "message": str(e)}})
                        return
                    if cur_tool:
                        tool_blocks.append(cur_tool)
                    blocks: List[Dict[str, Any]] = []
                    if think_ids:
                        blocks.append({"type": "thinking", "thinking": ctx.tokenizer.decode(think_ids, skip_special_tokens=False)})
                    txt = ctx.tokenizer.decode(content_ids, skip_special_tokens=False).lstrip("\n") if think_ids else ctx.tokenizer.decode(content_ids, skip_special_tokens=False)
                    if txt:
                        blocks.append({"type": "text", "text": txt})
                    has_tools = False
                    for tb in tool_blocks:
                        parsed = parse_qwen4_tool_call(ctx.tokenizer.decode(tb, skip_special_tokens=False), oa_tools)
                        if parsed:
                            has_tools = True
                            try:
                                arg_obj = json.loads(parsed["function"]["arguments"])
                            except Exception:
                                arg_obj = {}
                            blocks.append({"type": "tool_use", "id": parsed["id"], "name": parsed["function"]["name"], "input": arg_obj})
                    if not blocks:
                        blocks.append({"type": "text", "text": ""})
                    out_toks = stats.get("completion_tokens", 0)
                    stop_reason = "tool_use" if has_tools else ("end_turn" if (hit_eos or out_toks < max_tokens) else "max_tokens")
                    ctx.end_request(in_toks, stats, stop_reason)
                    ended = True
                finally:
                    if not ended:
                        ctx.end_request()
                self._send_json(200, {
                    "id": msg_id, "type": "message", "role": "assistant", "model": model_name,
                    "content": blocks, "stop_reason": stop_reason, "stop_sequence": None,
                    "usage": {"input_tokens": in_toks, "output_tokens": out_toks},
                })
                sys.stderr.write(
                    f"[gen] anthropic-sync prompt={in_toks} comp={out_toks} "
                    f"prefill={stats.get('prefill_tps', 0):.0f} tok/s decode={stats.get('decode_tps', 0):.1f} tok/s "
                    f"accept={stats.get('avg_accept', 1.0):.2f}x finish={stop_reason}\n"
                )
                return

            # Anthropic SSE Streaming
            self.send_response(200)
            self._send_cors()
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True

            alive = self._send_sse_event("message_start", {
                "type": "message_start",
                "message": {
                    "id": msg_id, "type": "message", "role": "assistant", "model": model_name,
                    "content": [], "stop_reason": None, "stop_sequence": None,
                    "usage": {"input_tokens": in_toks, "output_tokens": 0},
                },
            })
            blk_idx = -1
            cur_blk_type: Optional[str] = None
            in_think = starts_in_think
            in_tool = False
            just_left_think = False
            think_dec = IncrementalDecoder(ctx.tokenizer)
            content_dec = IncrementalDecoder(ctx.tokenizer)
            tool_ids: List[int] = []
            has_tools = False
            hit_eos = False
            stats = {"completion_tokens": 0, "prefill_tps": 0.0, "decode_tps": 0.0, "avg_accept": 1.0}
            stop_reason = ""

            def close_block():
                nonlocal cur_blk_type, alive
                if cur_blk_type is not None and alive:
                    alive = self._send_sse_event("content_block_stop", {"type": "content_block_stop", "index": blk_idx})
                cur_blk_type = None

            def ensure_block(btype: str):
                nonlocal blk_idx, cur_blk_type, alive
                if cur_blk_type == btype:
                    return
                close_block()
                blk_idx += 1
                cur_blk_type = btype
                if alive:
                    init_blk = {"type": "thinking", "thinking": ""} if btype == "thinking" else {"type": "text", "text": ""}
                    alive = self._send_sse_event("content_block_start", {"type": "content_block_start", "index": blk_idx, "content_block": init_blk})

            def emit_tool(parsed: Dict[str, Any]):
                nonlocal blk_idx, has_tools, alive
                close_block()
                has_tools = True
                blk_idx += 1
                if not alive:
                    return
                alive = self._send_sse_event("content_block_start", {
                    "type": "content_block_start", "index": blk_idx,
                    "content_block": {"type": "tool_use", "id": parsed["id"], "name": parsed["function"]["name"], "input": {}},
                })
                if alive:
                    alive = self._send_sse_event("content_block_delta", {
                        "type": "content_block_delta", "index": blk_idx,
                        "delta": {"type": "input_json_delta", "partial_json": parsed["function"]["arguments"]},
                    })
                if alive:
                    alive = self._send_sse_event("content_block_stop", {"type": "content_block_stop", "index": blk_idx})

            ctx.begin_request()
            try:
                for ev_type, payload in ctx.worker.stream_tokens(
                    prompt_ids, max_tokens, ctx.stop_ids,
                    mode=req_mode, temperature=s_temp, top_p=s_top_p, top_k=s_top_k, seed=s_seed,
                ):
                    if ev_type == "done":
                        stats = payload; break
                    for tid in payload:
                        if tid in ctx.stop_ids:
                            hit_eos = True; continue
                        if in_tool:
                            if tid == ctx.id_tc_end:
                                parsed = parse_qwen4_tool_call(ctx.tokenizer.decode(tool_ids, skip_special_tokens=False), oa_tools)
                                tool_ids.clear(); in_tool = False
                                if parsed:
                                    emit_tool(parsed)
                            else:
                                tool_ids.append(tid)
                            continue
                        if tid == ctx.id_think_start:
                            in_think = True; continue
                        if tid == ctx.id_think_end and in_think:
                            rem = think_dec.flush()
                            if rem and alive:
                                ensure_block("thinking")
                                alive = self._send_sse_event("content_block_delta", {"type": "content_block_delta", "index": blk_idx, "delta": {"type": "thinking_delta", "thinking": rem}})
                            think_dec.reset(); in_think = False; just_left_think = True
                            close_block(); continue
                        if tid == ctx.id_tc_start:
                            rem = content_dec.flush()
                            if rem and alive:
                                ensure_block("text")
                                alive = self._send_sse_event("content_block_delta", {"type": "content_block_delta", "index": blk_idx, "delta": {"type": "text_delta", "text": rem}})
                            content_dec.reset(); close_block(); in_tool = True; tool_ids.clear(); continue
                        if in_think:
                            piece = think_dec.push(tid)
                            if piece and alive:
                                ensure_block("thinking")
                                alive = self._send_sse_event("content_block_delta", {"type": "content_block_delta", "index": blk_idx, "delta": {"type": "thinking_delta", "thinking": piece}})
                        else:
                            piece = content_dec.push(tid)
                            if just_left_think and piece:
                                piece = piece.lstrip("\n")
                                if piece:
                                    just_left_think = False
                            if piece and alive:
                                ensure_block("text")
                                alive = self._send_sse_event("content_block_delta", {"type": "content_block_delta", "index": blk_idx, "delta": {"type": "text_delta", "text": piece}})
                if in_think:
                    rem = think_dec.flush()
                    if rem and alive:
                        ensure_block("thinking")
                        alive = self._send_sse_event("content_block_delta", {"type": "content_block_delta", "index": blk_idx, "delta": {"type": "thinking_delta", "thinking": rem}})
                elif in_tool and tool_ids:
                    parsed = parse_qwen4_tool_call(ctx.tokenizer.decode(tool_ids, skip_special_tokens=False), oa_tools)
                    if parsed:
                        emit_tool(parsed)
                else:
                    rem = content_dec.flush()
                    if rem and alive:
                        ensure_block("text")
                        alive = self._send_sse_event("content_block_delta", {"type": "content_block_delta", "index": blk_idx, "delta": {"type": "text_delta", "text": rem}})
                close_block()
                out_toks = stats.get("completion_tokens", 0)
                stop_reason = "tool_use" if has_tools else ("end_turn" if (hit_eos or out_toks < max_tokens) else "max_tokens")
                if alive:
                    self._send_sse_event("message_delta", {"type": "message_delta", "delta": {"stop_reason": stop_reason, "stop_sequence": None}, "usage": {"output_tokens": out_toks}})
                    self._send_sse_event("message_stop", {"type": "message_stop"})
                sys.stderr.write(
                    f"[gen] anthropic-stream prompt={in_toks} comp={out_toks} "
                    f"prefill={stats.get('prefill_tps', 0):.0f} tok/s decode={stats.get('decode_tps', 0):.1f} tok/s "
                    f"accept={stats.get('avg_accept', 1.0):.2f}x finish={stop_reason}\n"
                )
            except Exception as e:
                sys.stderr.write(f"[error] anthropic stream failed: {e}\n")
                if alive:
                    self._send_sse_event("error", {"type": "error", "error": {"type": "api_error", "message": str(e)}})
            finally:
                ctx.end_request(in_toks, stats, stop_reason)

        def _handle_openai_responses(self, body: Dict[str, Any]) -> None:
            """Native OpenAI /v1/responses endpoint for official Codex CLI (`codex`)."""
            oa_msgs: List[Dict[str, Any]] = []
            if body.get("instructions"):
                oa_msgs.append({"role": "system", "content": str(body["instructions"])})
            inp = body.get("input", "")
            if isinstance(inp, str):
                oa_msgs.append({"role": "user", "content": inp})
            elif isinstance(inp, list):
                for item in inp:
                    if not isinstance(item, dict):
                        continue
                    itype = item.get("type", "message")
                    if itype == "function_call":
                        oa_msgs.append({
                            "role": "assistant", "content": "",
                            "tool_calls": [{
                                "id": item.get("call_id") or item.get("id") or f"call_{uuid.uuid4().hex[:12]}",
                                "type": "function",
                                "function": {"name": item.get("name", ""), "arguments": item.get("arguments", "{}")},
                            }],
                        })
                    elif itype == "function_call_output":
                        oa_msgs.append({
                            "role": "tool",
                            "tool_call_id": item.get("call_id", ""),
                            "content": str(item.get("output", "")),
                        })
                    else:
                        role = item.get("role", "user")
                        c = item.get("content", "")
                        if isinstance(c, list):
                            c = "\n".join(x.get("text", "") for x in c if isinstance(x, dict) and "text" in x)
                        oa_msgs.append({"role": role, "content": str(c)})
            if not oa_msgs:
                self._send_json(400, {"error": {"message": "`input` is empty", "type": "invalid_request_error"}})
                return

            oa_tools: Optional[List[Dict[str, Any]]] = None
            if isinstance(body.get("tools"), list) and body["tools"]:
                oa_tools = []
                for t in body["tools"]:
                    if isinstance(t, dict) and t.get("type") == "function":
                        fn = t.get("function") if isinstance(t.get("function"), dict) else t
                        if fn.get("name"):
                            oa_tools.append({
                                "type": "function",
                                "function": {
                                    "name": fn["name"],
                                    "description": fn.get("description", ""),
                                    "parameters": fn.get("parameters") or {"type": "object", "properties": {}},
                                },
                            })

            model_name = body.get("model") or ctx.model_id
            stream = bool(body.get("stream", False))
            max_tokens = max(1, int(body.get("max_output_tokens") or ctx.default_max_tokens))
            try:
                prompt_ids, starts_in_think = ctx.encode_chat(oa_msgs, oa_tools, body)
            except Exception as e:
                self._send_json(400, {"error": {"message": str(e), "type": "invalid_request_error"}})
                return

            resp_id = f"resp_{uuid.uuid4().hex[:24]}"
            msg_item_id = f"msg_{uuid.uuid4().hex[:20]}"
            in_toks = len(prompt_ids)
            created = int(time.time())
            if in_toks >= ctx.max_seq - 16:
                self._send_json(400, {
                    "error": {
                        "message": f"This model's maximum context length is {ctx.max_seq} tokens. However, your input resulted in {in_toks} tokens.",
                        "type": "invalid_request_error",
                        "param": "input",
                        "code": "context_length_exceeded",
                    }
                })
                return

            s_temp, s_top_p, s_top_k, s_seed = ctx.extract_sampling(body, starts_in_think=starts_in_think)
            req_mode = ctx.extract_mode(body)

            if not stream:
                in_think = starts_in_think; in_tool = False
                content_ids: List[int] = []; tool_blocks: List[List[int]] = []; cur_tool: List[int] = []
                stats: Dict[str, Any] = {"completion_tokens": 0, "prefill_tps": 0.0, "decode_tps": 0.0, "avg_accept": 1.0}
                ended = False
                ctx.begin_request()
                try:
                    try:
                        for ev_type, payload in ctx.worker.stream_tokens(
                            prompt_ids, max_tokens, ctx.stop_ids,
                            mode=req_mode, temperature=s_temp, top_p=s_top_p, top_k=s_top_k, seed=s_seed,
                        ):
                            if ev_type == "done":
                                stats = payload; break
                            for tid in payload:
                                if tid in ctx.stop_ids: continue
                                if in_tool:
                                    if tid == ctx.id_tc_end:
                                        tool_blocks.append(list(cur_tool)); cur_tool.clear(); in_tool = False
                                    else:
                                        cur_tool.append(tid)
                                    continue
                                if tid == ctx.id_think_start: in_think = True; continue
                                if tid == ctx.id_think_end and in_think: in_think = False; continue
                                if tid == ctx.id_tc_start: in_tool = True; cur_tool.clear(); continue
                                if not in_think: content_ids.append(tid)
                    except ValueError as e:
                        self._send_json(400, {"error": {"message": str(e), "type": "invalid_request_error"}})
                        return
                    except Exception as e:
                        self._send_json(500, {"error": {"message": str(e), "type": "server_error"}})
                        return
                    if cur_tool: tool_blocks.append(cur_tool)
                    out_text = ctx.tokenizer.decode(content_ids, skip_special_tokens=False).lstrip("\n")
                    output_items: List[Dict[str, Any]] = []
                    if out_text or not tool_blocks:
                        output_items.append({
                            "id": msg_item_id, "type": "message", "role": "assistant", "status": "completed",
                            "content": [{"type": "output_text", "text": out_text, "annotations": []}],
                        })
                    has_tools = False
                    for tb in tool_blocks:
                        parsed = parse_qwen4_tool_call(ctx.tokenizer.decode(tb, skip_special_tokens=False), oa_tools)
                        if parsed:
                            has_tools = True
                            output_items.append({
                                "id": f"fc_{uuid.uuid4().hex[:16]}", "type": "function_call", "status": "completed",
                                "call_id": parsed["id"], "name": parsed["function"]["name"], "arguments": parsed["function"]["arguments"],
                            })
                    out_toks = stats.get("completion_tokens", 0)
                    finish_reason = "tool_calls" if has_tools else "completed"
                    ctx.end_request(in_toks, stats, finish_reason)
                    ended = True
                finally:
                    if not ended:
                        ctx.end_request()
                self._send_json(200, {
                    "id": resp_id, "object": "response", "created_at": created, "status": "completed",
                    "model": model_name, "output": output_items, "output_text": out_text,
                    "usage": {"input_tokens": in_toks, "output_tokens": out_toks, "total_tokens": in_toks + out_toks},
                })
                sys.stderr.write(
                    f"[gen] responses-sync prompt={in_toks} comp={out_toks} "
                    f"prefill={stats.get('prefill_tps', 0):.0f} tok/s decode={stats.get('decode_tps', 0):.1f} tok/s "
                    f"accept={stats.get('avg_accept', 1.0):.2f}x finish={finish_reason}\n"
                )
                return

            # Responses SSE Streaming
            self.send_response(200)
            self._send_cors()
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True

            alive = self._send_sse_event("response.created", {
                "type": "response.created",
                "response": {"id": resp_id, "object": "response", "created_at": created, "status": "in_progress", "model": model_name, "output": []},
            })
            in_think = starts_in_think; in_tool = False; just_left_think = False
            content_dec = IncrementalDecoder(ctx.tokenizer)
            tool_ids: List[int] = []
            output_items: List[Dict[str, Any]] = []
            acc_text = ""
            msg_started = False
            stats = {"completion_tokens": 0, "prefill_tps": 0.0, "decode_tps": 0.0, "avg_accept": 1.0}
            finish_reason = ""

            def ensure_msg_started():
                nonlocal msg_started, alive
                if not msg_started and alive:
                    msg_started = True
                    alive = self._send_sse_event("response.output_item.added", {
                        "type": "response.output_item.added", "output_index": 0,
                        "item": {"id": msg_item_id, "type": "message", "role": "assistant", "status": "in_progress", "content": []},
                    })

            def emit_fc(parsed: Dict[str, Any]):
                nonlocal alive
                fc_item = {
                    "id": f"fc_{uuid.uuid4().hex[:16]}", "type": "function_call", "status": "completed",
                    "call_id": parsed["id"], "name": parsed["function"]["name"], "arguments": parsed["function"]["arguments"],
                }
                out_idx = len(output_items) + (1 if msg_started else 0)
                output_items.append(fc_item)
                if alive:
                    alive = self._send_sse_event("response.output_item.added", {"type": "response.output_item.added", "output_index": out_idx, "item": fc_item})
                    alive = self._send_sse_event("response.function_call_arguments.done", {"type": "response.function_call_arguments.done", "item_id": fc_item["id"], "output_index": out_idx, "arguments": fc_item["arguments"]})
                    alive = self._send_sse_event("response.output_item.done", {"type": "response.output_item.done", "output_index": out_idx, "item": fc_item})

            ctx.begin_request()
            try:
                for ev_type, payload in ctx.worker.stream_tokens(
                    prompt_ids, max_tokens, ctx.stop_ids,
                    mode=req_mode, temperature=s_temp, top_p=s_top_p, top_k=s_top_k, seed=s_seed,
                ):
                    if ev_type == "done":
                        stats = payload; break
                    for tid in payload:
                        if tid in ctx.stop_ids: continue
                        if in_tool:
                            if tid == ctx.id_tc_end:
                                parsed = parse_qwen4_tool_call(ctx.tokenizer.decode(tool_ids, skip_special_tokens=False), oa_tools)
                                tool_ids.clear(); in_tool = False
                                if parsed:
                                    emit_fc(parsed)
                            else:
                                tool_ids.append(tid)
                            continue
                        if tid == ctx.id_think_start: in_think = True; continue
                        if tid == ctx.id_think_end and in_think: in_think = False; just_left_think = True; continue
                        if tid == ctx.id_tc_start:
                            rem = content_dec.flush()
                            if rem and alive:
                                ensure_msg_started(); acc_text += rem
                                alive = self._send_sse_event("response.output_text.delta", {"type": "response.output_text.delta", "item_id": msg_item_id, "output_index": 0, "content_index": 0, "delta": rem})
                            content_dec.reset(); in_tool = True; tool_ids.clear(); continue
                        if not in_think:
                            piece = content_dec.push(tid)
                            if just_left_think and piece:
                                piece = piece.lstrip("\n")
                                if piece: just_left_think = False
                            if piece and alive:
                                ensure_msg_started(); acc_text += piece
                                alive = self._send_sse_event("response.output_text.delta", {"type": "response.output_text.delta", "item_id": msg_item_id, "output_index": 0, "content_index": 0, "delta": piece})

                if in_tool and tool_ids:
                    parsed = parse_qwen4_tool_call(ctx.tokenizer.decode(tool_ids, skip_special_tokens=False), oa_tools)
                    tool_ids.clear()
                    if parsed:
                        emit_fc(parsed)
                rem = content_dec.flush()
                if rem and alive:
                    ensure_msg_started(); acc_text += rem
                    alive = self._send_sse_event("response.output_text.delta", {"type": "response.output_text.delta", "item_id": msg_item_id, "output_index": 0, "content_index": 0, "delta": rem})
                final_items: List[Dict[str, Any]] = []
                if msg_started:
                    msg_done = {"id": msg_item_id, "type": "message", "role": "assistant", "status": "completed", "content": [{"type": "output_text", "text": acc_text, "annotations": []}]}
                    final_items.append(msg_done)
                    if alive:
                        alive = self._send_sse_event("response.output_text.done", {"type": "response.output_text.done", "item_id": msg_item_id, "output_index": 0, "content_index": 0, "text": acc_text})
                        alive = self._send_sse_event("response.output_item.done", {"type": "response.output_item.done", "output_index": 0, "item": msg_done})
                final_items.extend(output_items)
                out_toks = stats.get("completion_tokens", 0)
                finish_reason = "tool_calls" if output_items else "completed"
                if alive:
                    self._send_sse_event("response.completed", {
                        "type": "response.completed",
                        "response": {
                            "id": resp_id, "object": "response", "created_at": created, "status": "completed",
                            "model": model_name, "output": final_items, "output_text": acc_text,
                            "usage": {"input_tokens": in_toks, "output_tokens": out_toks, "total_tokens": in_toks + out_toks},
                        },
                    })
                sys.stderr.write(
                    f"[gen] responses-stream prompt={in_toks} comp={out_toks} "
                    f"prefill={stats.get('prefill_tps', 0):.0f} tok/s decode={stats.get('decode_tps', 0):.1f} tok/s "
                    f"accept={stats.get('avg_accept', 1.0):.2f}x finish={finish_reason}\n"
                )
            except Exception as e:
                sys.stderr.write(f"[error] responses stream failed: {e}\n")
                if alive:
                    self._send_sse_event("error", {"type": "error", "error": {"message": str(e), "type": "server_error"}})
            finally:
                ctx.end_request(in_toks, stats, finish_reason)

        def _send_sse(self, obj: Dict[str, Any]) -> bool:
            chunk = f"data: {json.dumps(obj, ensure_ascii=False)}\n\n".encode("utf-8")
            try:
                self.wfile.write(chunk)
                self.wfile.flush()
                return True
            except (BrokenPipeError, ConnectionResetError):
                return False

        def _handle_stream(
            self,
            req_id: str,
            created: int,
            model_name: str,
            prompt_ids: List[int],
            prompt_tok_count: int,
            max_tokens: int,
            starts_in_think: bool,
            tools: Optional[List[Dict[str, Any]]],
            stop_strings: List[str],
            include_usage: bool,
            sampling: Tuple[float, float, int, Optional[int]] = (0.0, 1.0, 0, None),
            req_mode: Optional[str] = None,
        ) -> None:
            self.send_response(200)
            self._send_cors()
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True

            # Initial role chunk
            client_alive = self._send_sse({
                "id": req_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_name,
                "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}],
            })

            in_think = starts_in_think
            in_tool = False
            just_left_think = False
            think_dec = IncrementalDecoder(ctx.tokenizer)
            content_dec = IncrementalDecoder(ctx.tokenizer)
            tool_ids: List[int] = []
            tool_calls_out: List[Dict[str, Any]] = []
            emitted_content_so_far = ""
            hit_stop_string = False
            hit_eos_token = False
            stats: Dict[str, Any] = {"completion_tokens": 0, "prefill_tps": 0.0, "decode_tps": 0.0, "avg_accept": 1.0}
            finish_reason = ""

            def emit_delta(delta: Dict[str, Any]) -> None:
                nonlocal client_alive
                if not client_alive or not delta:
                    return
                client_alive = self._send_sse({
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_name,
                    "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                })

            ctx.begin_request()
            try:
                s_temp, s_top_p, s_top_k, s_seed = sampling
                for ev_type, payload in ctx.worker.stream_tokens(
                    prompt_ids, max_tokens, ctx.stop_ids,
                    mode=req_mode, temperature=s_temp, top_p=s_top_p, top_k=s_top_k, seed=s_seed,
                ):
                    if ev_type == "done":
                        stats = payload
                        break
                    if hit_stop_string:
                        # Drain remaining engine tokens cleanly so pipe stays synced
                        continue
                    batch_think: List[int] = []
                    batch_content: List[int] = []

                    def flush_batches() -> None:
                        nonlocal just_left_think, emitted_content_so_far, hit_stop_string
                        if batch_think:
                            piece = think_dec.push_many(batch_think)
                            batch_think.clear()
                            if piece:
                                emit_delta({"reasoning_content": piece})
                        if batch_content and not hit_stop_string:
                            piece = content_dec.push_many(batch_content)
                            batch_content.clear()
                            if just_left_think and piece:
                                piece = piece.lstrip("\n")
                                if piece:
                                    just_left_think = False
                            if piece:
                                if stop_strings:
                                    cand = emitted_content_so_far + piece
                                    cut_at = None
                                    for ss in stop_strings:
                                        pos = cand.find(ss)
                                        if pos != -1 and (cut_at is None or pos < cut_at):
                                            cut_at = pos
                                    if cut_at is not None:
                                        safe_tail = cand[len(emitted_content_so_far):cut_at]
                                        if safe_tail:
                                            emit_delta({"content": safe_tail})
                                        hit_stop_string = True
                                        return
                                    emitted_content_so_far = cand
                                emit_delta({"content": piece})

                    for tid in payload:
                        if tid in ctx.stop_ids:
                            flush_batches()
                            hit_eos_token = True
                            continue
                        if in_tool:
                            if tid == ctx.id_tc_end:
                                tc_text = ctx.tokenizer.decode(tool_ids, skip_special_tokens=False)
                                tool_ids.clear()
                                in_tool = False
                                parsed = parse_qwen4_tool_call(tc_text, tools)
                                if parsed:
                                    idx = len(tool_calls_out)
                                    tool_calls_out.append(parsed)
                                    emit_delta({
                                        "tool_calls": [{
                                            "index": idx,
                                            "id": parsed["id"],
                                            "type": "function",
                                            "function": parsed["function"],
                                        }]
                                    })
                            else:
                                tool_ids.append(tid)
                            continue

                        if tid == ctx.id_think_start:
                            flush_batches()
                            in_think = True
                            continue
                        if tid == ctx.id_think_end and in_think:
                            flush_batches()
                            rem = think_dec.flush()
                            if rem:
                                emit_delta({"reasoning_content": rem})
                            think_dec.reset()
                            in_think = False
                            just_left_think = True
                            continue
                        if tid == ctx.id_tc_start:
                            flush_batches()
                            rem = content_dec.flush()
                            if rem:
                                emit_delta({"content": rem})
                            content_dec.reset()
                            in_tool = True
                            tool_ids.clear()
                            continue

                        if in_think:
                            batch_think.append(tid)
                        else:
                            batch_content.append(tid)
                    flush_batches()

                # Flush decoders & unclosed tool call if any
                if in_think:
                    rem = think_dec.flush()
                    if rem:
                        emit_delta({"reasoning_content": rem})
                elif in_tool and tool_ids:
                    tc_text = ctx.tokenizer.decode(tool_ids, skip_special_tokens=False)
                    parsed = parse_qwen4_tool_call(tc_text, tools)
                    if parsed:
                        idx = len(tool_calls_out)
                        tool_calls_out.append(parsed)
                        emit_delta({
                            "tool_calls": [{
                                "index": idx,
                                "id": parsed["id"],
                                "type": "function",
                                "function": parsed["function"],
                            }]
                        })
                elif not hit_stop_string:
                    rem = content_dec.flush()
                    if rem:
                        emit_delta({"content": rem})

                comp_tokens = stats.get("completion_tokens", 0)
                if tool_calls_out:
                    finish_reason = "tool_calls"
                elif hit_eos_token or hit_stop_string or comp_tokens < max_tokens:
                    finish_reason = "stop"
                else:
                    finish_reason = "length"

                if client_alive:
                    final_chunk: Dict[str, Any] = {
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_name,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                        "timings": {
                            "prefill_tokens_per_second": round(float(stats.get("prefill_tps", 0.0)), 2),
                            "decode_tokens_per_second": round(float(stats.get("decode_tps", 0.0)), 2),
                            "spec_avg_accept": round(float(stats.get("avg_accept", 1.0)), 2),
                            "prompt_tokens": prompt_tok_count,
                            "completion_tokens": comp_tokens,
                        },
                    }
                    if include_usage:
                        final_chunk["usage"] = {
                            "prompt_tokens": prompt_tok_count,
                            "completion_tokens": comp_tokens,
                            "total_tokens": prompt_tok_count + comp_tokens,
                        }
                    self._send_sse(final_chunk)
                    try:
                        self.wfile.write(b"data: [DONE]\n\n")
                        self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError):
                        pass

                sys.stderr.write(
                    f"[gen] stream prompt={prompt_tok_count} comp={comp_tokens} "
                    f"prefill={stats.get('prefill_tps', 0):.0f} tok/s decode={stats.get('decode_tps', 0):.1f} tok/s "
                    f"accept={stats.get('avg_accept', 1.0):.2f}x finish={finish_reason}\n"
                )
            except Exception as e:
                sys.stderr.write(f"[error] stream failed: {e}\n")
                if client_alive:
                    self._send_sse({"error": {"message": str(e), "type": "server_error"}})
            finally:
                ctx.end_request(prompt_tok_count, stats, finish_reason)

        def _handle_non_stream(
            self,
            req_id: str,
            created: int,
            model_name: str,
            prompt_ids: List[int],
            prompt_tok_count: int,
            max_tokens: int,
            starts_in_think: bool,
            tools: Optional[List[Dict[str, Any]]],
            stop_strings: List[str],
            sampling: Tuple[float, float, int, Optional[int]] = (0.0, 1.0, 0, None),
            req_mode: Optional[str] = None,
        ) -> None:
            in_think = starts_in_think
            in_tool = False
            think_ids: List[int] = []
            content_ids: List[int] = []
            tool_blocks: List[List[int]] = []
            cur_tool: List[int] = []
            hit_eos_token = False
            stats: Dict[str, Any] = {"completion_tokens": 0, "prefill_tps": 0.0, "decode_tps": 0.0, "avg_accept": 1.0}

            ended = False
            ctx.begin_request()
            try:
                try:
                    s_temp, s_top_p, s_top_k, s_seed = sampling
                    for ev_type, payload in ctx.worker.stream_tokens(
                        prompt_ids, max_tokens, ctx.stop_ids,
                        mode=req_mode, temperature=s_temp, top_p=s_top_p, top_k=s_top_k, seed=s_seed,
                    ):
                        if ev_type == "done":
                            stats = payload
                            break
                        for tid in payload:
                            if tid in ctx.stop_ids:
                                hit_eos_token = True
                                continue
                            if in_tool:
                                if tid == ctx.id_tc_end:
                                    tool_blocks.append(list(cur_tool))
                                    cur_tool.clear()
                                    in_tool = False
                                else:
                                    cur_tool.append(tid)
                                continue
                            if tid == ctx.id_think_start:
                                in_think = True
                                continue
                            if tid == ctx.id_think_end and in_think:
                                in_think = False
                                continue
                            if tid == ctx.id_tc_start:
                                in_tool = True
                                cur_tool.clear()
                                continue
                            if in_think:
                                think_ids.append(tid)
                            else:
                                content_ids.append(tid)
                except ValueError as e:
                    self._send_json(400, {"error": {"message": str(e), "type": "invalid_request_error"}})
                    return
                except Exception as e:
                    self._send_json(500, {"error": {"message": str(e), "type": "server_error"}})
                    return

                if cur_tool:
                    tool_blocks.append(cur_tool)

                reasoning_text = ctx.tokenizer.decode(think_ids, skip_special_tokens=False).strip() if think_ids else ""
                content_text = ctx.tokenizer.decode(content_ids, skip_special_tokens=False) if content_ids else ""
                if reasoning_text:
                    content_text = content_text.lstrip("\n")

                hit_stop_string = False
                for ss in stop_strings:
                    idx = content_text.find(ss)
                    if idx != -1:
                        content_text = content_text[:idx]
                        hit_stop_string = True

                tool_calls = []
                for blk in tool_blocks:
                    parsed = parse_qwen4_tool_call(ctx.tokenizer.decode(blk, skip_special_tokens=False), tools)
                    if parsed:
                        tool_calls.append(parsed)

                comp_tokens = stats.get("completion_tokens", 0)
                if tool_calls:
                    finish_reason = "tool_calls"
                elif hit_eos_token or hit_stop_string or comp_tokens < max_tokens:
                    finish_reason = "stop"
                else:
                    finish_reason = "length"

                ctx.end_request(prompt_tok_count, stats, finish_reason)
                ended = True
            finally:
                if not ended:
                    ctx.end_request()

            msg: Dict[str, Any] = {
                "role": "assistant",
                "content": content_text if (content_text or not tool_calls) else None,
            }
            if reasoning_text:
                msg["reasoning_content"] = reasoning_text
            if tool_calls:
                msg["tool_calls"] = tool_calls

            resp = {
                "id": req_id,
                "object": "chat.completion",
                "created": created,
                "model": model_name,
                "choices": [{"index": 0, "message": msg, "finish_reason": finish_reason}],
                "usage": {
                    "prompt_tokens": prompt_tok_count,
                    "completion_tokens": comp_tokens,
                    "total_tokens": prompt_tok_count + comp_tokens,
                },
                "timings": {
                    "prefill_tokens_per_second": round(float(stats.get("prefill_tps", 0.0)), 2),
                    "decode_tokens_per_second": round(float(stats.get("decode_tps", 0.0)), 2),
                    "spec_avg_accept": round(float(stats.get("avg_accept", 1.0)), 2),
                    "prompt_tokens": prompt_tok_count,
                    "completion_tokens": comp_tokens,
                },
            }
            self._send_json(200, resp)
            sys.stderr.write(
                f"[gen] sync prompt={prompt_tok_count} comp={comp_tokens} "
                f"prefill={stats.get('prefill_tps', 0):.0f} tok/s decode={stats.get('decode_tps', 0):.1f} tok/s "
                f"accept={stats.get('avg_accept', 1.0):.2f}x finish={finish_reason}\n"
            )

    return OpenAIHandler


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description="qwen4_fast OpenAI-compatible HTTP/SSE server (OpenCode ready)")
    ap.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    ap.add_argument("--port", type=int, default=8080, help="Bind port (default: 8080)")
    ap.add_argument("--models-dir", default=None, help="Directory containing downloaded weights & tokenizer-compat (auto-detects ~/.qwen4_fast/models or ./models)")
    ap.add_argument("--tokenizer", default=None, help="Override tokenizer path (default: <models-dir>/tokenizer-compat)")
    ap.add_argument("--track", choices=["auto", "nvfp4", "ud_iq4_xs", "iq3_xxs", "metal"], default="auto", help="Weight track")
    ap.add_argument("--fp6", action="store_true", help="Use --fp6 (Zero-Loss default on Blackwell)")
    ap.add_argument("--fp4", action="store_true", help="Use --fp4 (Max Speed on Blackwell)")
    ap.add_argument("--max-seq", type=int, default=None, help="Context window limit (e.g. 65536, 262144)")
    ap.add_argument("--kv", choices=["bf16", "fp8", "int8", "int4"], default=None, help="KV cache precision")
    ap.add_argument("--expert-profile", default=None, help="Optional 12 GB expert profile (.bin)")
    ap.add_argument("--mode", choices=["hybrid", "dflash2", "nospec"], default="hybrid", help="Decode mode (default: hybrid)")
    ap.add_argument("--reasoning-effort", choices=["xhigh", "high", "low", "off"], default="high", help="Default Qwen4 reasoning effort")
    ap.add_argument("--max-tokens", type=int, default=32768, help="Default max_tokens when omitted by client")
    ap.add_argument("--model-id", default=DEFAULT_MODEL_ID, help="Served OpenAI model ID")
    ap.add_argument("--api-key", default=os.environ.get("QWEN4_API_KEY", ""), help="Optional Bearer token enforced on non-loopback requests")
    ap.add_argument("--auto-port", action="store_true", help="Auto-pick next free port if --port is occupied")
    ap.add_argument("--open", action="store_true", help="Open local browser chat UI automatically")
    ap.add_argument("--allow-sampling", action="store_true", help="Enable exact Qwen4 top-k/top-p/temp lossless speculative sampling (GEN_S; auto-enabled when binary supports it)")
    ap.add_argument("--no-sampling", action="store_true", help="Disable GEN_S sampling even when supported by the native binary (greedy legacy mode)")
    ap.add_argument("--default-temp", type=float, default=None, help="Override default sampling temperature when omitted by client (default: Qwen4 official 1.0 thinking / 0.7 non-thinking)")
    ap.add_argument("--default-top-p", type=float, default=0.95, help="Default top_p when omitted by client (Qwen4 official: 0.95)")
    ap.add_argument("--default-top-k", type=int, default=20, help="Default top_k when omitted by client (Qwen4 official: 20)")
    ap.add_argument("--prefix-cache-ram-gib", type=float, default=None, help="Host RAM (GiB) the prefix cache may use to keep each conversation's attention KV, so several conversations can alternate and each resume from its own checkpoint (qwen4_fast_metal only; capped against unified memory; default: engine default 0 = one conversation)")
    ap.add_argument("--prefix-cache-slots", type=int, default=None, help="Prefix cache checkpoint slots, ~73 MiB host RAM each (qwen4_fast_metal only; default: engine default, 4, or 8 with --prefix-cache-ram-gib)")
    ap.add_argument("--no-prefix-cache", action="store_true", help="Disable the prefix cache (qwen4_fast_metal only): every request is read from its first token")
    ap.add_argument("--engine-cmd", default=None, help="Advanced: override exact engine command (must support --serve-stdin protocol)")
    args = ap.parse_args()

    # Resolve shared models_dir seamlessly (never misses ~/.qwen4_fast/models or ./models)
    if args.models_dir:
        models_dir = Path(os.path.expanduser(args.models_dir)).resolve()
    else:
        if args.track in ("nvfp4", "ud_iq4_xs", "iq3_xxs"):
            cand_tracks = [args.track]
        elif args.track == "metal":
            cand_tracks = ["iq3_xxs"]
        else:
            cand_tracks = ["iq3_xxs"]
            if sys.platform != "darwin":
                _, vm, cm = detect_nvidia_gpu()
                if cm >= 12 and vm >= 28000:
                    cand_tracks = ["nvfp4", "ud_iq4_xs", "iq3_xxs"]
                elif vm >= 22000:
                    cand_tracks = ["ud_iq4_xs", "iq3_xxs"]
        models_dir = (repo_root / "models").resolve()
        found = False
        for ct in cand_tracks:
            for c in (Path.home() / ".qwen4_fast" / "models", repo_root / "models", Path.home() / "qwen4_fast" / "models"):
                if (c / ct).exists() and (c / "tokenizer-compat" / "tokenizer.json").exists():
                    models_dir = c.resolve()
                    found = True
                    break
            if found:
                break

    tok_dir = Path(args.tokenizer) if args.tokenizer else (models_dir / "tokenizer-compat")
    if not tok_dir.exists():
        hint = "deploy.ps1" if os.name == "nt" else "bash deploy.sh"
        sys.exit(f"ERROR: Tokenizer directory not found: {tok_dir}. Run `{hint}` first.")

    if args.engine_cmd:
        cmd = shlex.split(args.engine_cmd)
        backend_desc = f"custom ({cmd[0]})"
    else:
        prec_flag = "--fp4" if args.fp4 else "--fp6"
        cmd, backend_desc = build_default_engine_cmd(
            repo_root=repo_root,
            models_dir=models_dir,
            track=args.track,
            prec_flag=prec_flag,
            max_seq=args.max_seq,
            kv_mode=args.kv,
            expert_profile=args.expert_profile,
            prefix_cache_ram_gib=args.prefix_cache_ram_gib,
            prefix_cache_slots=args.prefix_cache_slots,
            no_prefix_cache=args.no_prefix_cache,
        )

    eff_max_seq = 65536
    if "--max-seq" in cmd:
        try:
            eff_max_seq = int(cmd[cmd.index("--max-seq") + 1])
        except Exception:
            pass
    eff_track = args.track
    if eff_track == "auto":
        bd = backend_desc.lower()
        eff_track = "metal" if "metal" in bd else ("nvfp4" if "nvfp4" in bd else ("ud_iq4_xs" if "ud_iq4_xs" in bd else "iq3_xxs"))

    # Reserve the TCP port BEFORE loading 15-45 GiB weights into VRAM!
    class _ReuseHTTPServer(ThreadingHTTPServer):
        allow_reuse_address = True

    bind_port = args.port
    httpd = None
    max_tries = 16 if args.auto_port else 1
    for attempt in range(max_tries):
        try:
            httpd = _ReuseHTTPServer((args.host, bind_port), BaseHTTPRequestHandler)
            break
        except OSError as e:
            if attempt + 1 < max_tries:
                bind_port += 1
                continue
            sys.exit(f"ERROR: Port {bind_port} on {args.host} is already in use ({e}). Pass --port <num> or --auto-port.")
    assert httpd is not None
    httpd.daemon_threads = True

    print(f"[serve] Reserved http://{args.host}:{bind_port} — loading tokenizer from {tok_dir}...", flush=True)
    tokenizer = load_qwen4_tokenizer(tok_dir)

    bin_has_gen_s = binary_supports_sampling(cmd[0]) if cmd else False
    if args.no_sampling:
        sampling_enabled = False
    elif args.allow_sampling or ("--allow-sampling" in cmd) or ("--temp" in cmd):
        sampling_enabled = True
        if "--allow-sampling" not in cmd and "--temp" not in cmd:
            cmd.append("--allow-sampling")
    elif bin_has_gen_s:
        sampling_enabled = True
        cmd.append("--allow-sampling")
    else:
        sampling_enabled = False

    try:
        worker = EngineWorker(cmd, default_mode=args.mode, sampling_enabled=sampling_enabled)
    except Exception:
        httpd.server_close()
        raise

    ctx = ServerContext(
        worker=worker,
        tokenizer=tokenizer,
        model_id=args.model_id,
        default_reasoning_effort=args.reasoning_effort,
        default_max_tokens=args.max_tokens,
        backend_desc=backend_desc,
        max_seq=eff_max_seq,
        track=eff_track,
        api_key=args.api_key,
        default_temp=args.default_temp,
        default_top_p=args.default_top_p,
        default_top_k=args.default_top_k,
    )
    httpd.RequestHandlerClass = make_handler(ctx)

    def handle_sig(signum: int, _frame: Any) -> None:
        print(f"\n[serve] Shutting down (signal {signum})...", flush=True)
        threading.Thread(target=httpd.shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, handle_sig)
    signal.signal(signal.SIGTERM, handle_sig)

    disp_host = "127.0.0.1" if args.host in ("0.0.0.0", "::") else args.host
    ui_url = f"http://{disp_host}:{bind_port}"
    base_url = f"{ui_url}/v1"
    if sampling_enabled:
        samp_desc = (
            f"GEN_S (default temp={ctx.default_temp:g}, top_p={ctx.default_top_p:g}, top_k={ctx.default_top_k})"
            if ctx._temp_explicit
            else f"GEN_S (Qwen4 default temp=1.0/0.7, top_p={ctx.default_top_p:g}, top_k={ctx.default_top_k})"
        )
    else:
        samp_desc = "greedy (legacy/Metal)"
    print(
        f"\n=== qwen4_fast ready ===\n"
        f"  Chat UI  : {ui_url}\n"
        f"  API / v1 : {base_url}\n"
        f"  Telemetry: {ui_url}/v1/telemetry\n"
        f"  Model ID : {args.model_id}\n"
        f"  Backend  : {backend_desc}\n"
        f"  Context  : {eff_max_seq:,} tok · Mode: {args.mode} · reasoning={args.reasoning_effort}\n"
        f"  Sampling : {samp_desc}\n",
        flush=True,
    )
    if args.open:
        can_open = (sys.platform in ("darwin", "win32")) or bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
        if can_open:
            threading.Timer(0.6, lambda: webbrowser.open(ui_url)).start()
    try:
        httpd.serve_forever()
    finally:
        httpd.server_close()
        worker.stop()


if __name__ == "__main__":
    main()
