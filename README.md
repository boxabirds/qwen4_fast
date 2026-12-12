<div align="center">

# `qwen4_fast`

### Qwen4-35B-A3B, compiled for your machine.

One line installs a native build for your NVIDIA GPU or Mac, tuned to balance speed with quality.

[![Release](https://img.shields.io/github/v/release/chenwainuo/qwen4_fast?label=release&color=0ea5e9)](https://github.com/chenwainuo/qwen4_fast/releases/latest)
[![License](https://img.shields.io/badge/license-Apache%202.0-22c55e)](LICENSE)
[![Platforms](https://img.shields.io/badge/platforms-Linux%20%C2%B7%20Windows%20%C2%B7%20macOS-64748b)](#quickstart)
[![Live Benchmarks](https://img.shields.io/badge/benchmarks-qwen4--fast.vercel.app-0ea5e9)](https://qwen4-fast.vercel.app/#benchmarks)
[![Hugging Face Weights](https://img.shields.io/badge/weights-Hugging%20Face-f59e0b)](https://huggingface.co/chenwainuo/Qwen4-35B-A3B-qwen4_fast)

[Quickstart](#quickstart) · [Speed](#speed) · [Quality & KLD](#quality--kld) · [Coding Tools](#coding-tools) · [Other UIs](#use-with-strata-unsloth-studio--other-uis) · [Hardware](#hardware) · [Docs](#docs) · [中文](docs/lang/README.zh-CN.md)

</div>

---

## Quickstart

**Linux & macOS (Apple Silicon Metal 3.1):**
```bash
curl -fsSL https://raw.githubusercontent.com/chenwainuo/qwen4_fast/main/install.sh | bash
```

**Windows (PowerShell):**
```powershell
irm https://raw.githubusercontent.com/chenwainuo/qwen4_fast/main/deploy.ps1 | iex
```

**Zero PyTorch, zero CUDA Toolkit needed:** auto-detects your GPU or Mac unified memory, fetches **SHA-256 verified** prebuilt native binaries (`12 MiB` Linux fatbin, `0.13 MiB` macOS arm64 binary, or self-contained Windows zip with CUDA DLLs), downloads Apache-2.0 weights via **`hf_xet` direct chunked transfer** with a live aggregate ETA bar into a **shared `~/.qwen4_fast/models` cache** (never downloads twice), and launches **OpenCode** or the built-in browser UI (`http://127.0.0.1:8080`).

### Why `qwen4_fast`?

- **100% Bit-Exact `0`-Diff Speculation:** Native 5-layer `DFlash2` block-diffusion drafting + `SamLookup` Suffix Automaton burst editing (`14.07×` edit accept on Mac, up to `52.8×` on CUDA), plus mathematically exact speculative sampling (`temperature`, `top_p`, `top_k`, `seed`).
- **One Repo, Every Consumer Tier (8 GB to 48 GB + Mac):** Blackwell `sm_120a` `NVFP4+MXFP6` with exact BF16 `lm_head` and Wave 23.4 `cuBLASLt` + `W4A8`/`W4A4` prefill (up to `31.3K–37.7K tok/s` even at `400 W`), **4-bit `Unsloth UD-IQ4_XS`** default on `24–48 GB` cards (`100%` experts in 24 GB VRAM), zero-spill calibrated `GSQ-RCO-IQ3_XXS` on `12–16 GB` and **`8 GB`** GPUs (Wave 12.5 hybrid CPU AVX2+PCIe cold-expert co-execution hitting `154.4–176.4 tok/s` on RTX 3070 8 GB), and Apple Silicon **Metal 3.1** with NVMe-streamed PLE + pre-warmed `1,536`-slot LRU (`16 GB+`).
- **Up to `1M` Context on a Single Card:** Native **QSA Top-2048 Sparse Attention** keeps `30/40` Gated DeltaNet layers fixed-state in FP32 and compresses the `10` KV layers (`BF16` / `FP8` / `INT8` / `INT4`) with 100% 50%-depth Needle-in-a-Haystack retrieval.
- **Built for Daily Local Coding:** `<1s` warm background daemon, localhost-only by default, persistent Bearer auth + Tailscale QR for mobile PWA, and non-destructive setup for OpenCode, Claude Code, Codex CLI, Pi, Hermes, and Cline.

### Day-2 CLI (`qwen4`)

| Command | Action |
|---|---|
| `qwen4` / `qwen4 opencode` | Boot or reuse warm local daemon (`<1s`) and launch OpenCode in your project |
| `qwen4 chat` / `qwen4 --phone` | Open built-in browser chat UI, or expose Tailscale/LAN PWA with Bearer token + QR |
| `qwen4 connect <tool>` / `qwen4 doctor` | Wire Claude Code, Codex, Pi, Hermes, or Cline (`--write` / `--check`); run health check |
| `qwen4 update` / `qwen4 stop` | Pull latest scripts & prebuilt engine binaries; stop background daemon to free VRAM |

---

<p align="center">
  <img src="assets/qwen4_fast_a2a_strata.gif" alt="5-Card Apples-to-Apples vs Official Strata v0.2.29 — Same Weights, Same Machine (v0.3.1)" width="100%" />
</p>

<p align="center">
  <img src="assets/a2a_rtx3090_humaneval164_1x.gif" alt="qwen4_fast vs Strata v0.2.29 — Full 164-Problem HumanEval Suite 1.0x real-time side-by-side race on 1x RTX 3090 (identical UD-IQ4_XS weights: 55.00s vs 102.05s, 1.86x faster, 151/164 exact tie)" width="100%" />
</p>

<p align="center">
  <img src="assets/qwen4_fast_gpu_bars.gif" alt="Qwen4-35B-A3B Home GPU &amp; Apple Silicon Decode Speed vs Stock llama.cpp" width="100%" />
</p>

<details>
<summary><b>Sustained 1.0× real-time engineering races (RTX 3090 · identical <code>UD-IQ4_XS</code> · 24 s to 102 s)</b></summary>

| Serious Task (`1× RTX 3090 350 W`, byte-identical Shard 1 SHA-256 `513d029c8c267ee0...`, `64K` INT8 KV, `temp=0.0`) | `qwen4_fast v0.3.1` (`--mode hybrid`) | `Strata v0.2.29` (`--draft dflash2`) | Speedup & Code Verification | 1.0× Video |
|---|---|---|---|---|
| **21.7K API Gateway Refactor + 4 Bug Fixes** (`21,698` ptok → `~10K` tok, 5 files) | **`24.47 s`** (`487.9 t/s`, TTFT `3.99 s`) | `33.42 s` (`346.0 t/s`, TTFT `4.50 s`) | **`1.37×` faster (`8.94 s` saved)** · `5/5` syntax, **`21/21`** model tests & **`5/5`** hidden bug-fix tests PASS on both | [`refactor_21k_1x.mp4`](assets/a2a_rtx3090_refactor_21k_1x.mp4) |
| **12K-Token Multi-File DAG Workflow Engine** (`12,505` ptok → `12,288` tok, 5 modules) | **`28.17 s`** (`474.9 t/s`, TTFT `2.30 s`) | `37.96 s` (`347.6 t/s`, TTFT `2.61 s`) | **`1.35×` faster (`9.79 s` saved)** · `5/5` syntax & `4/5` hidden functional tests tied on both (both hit 12K cap mid-test-file) | [`repobuild_1x.mp4`](assets/a2a_rtx3090_repobuild_1x.mp4) |
| **Full 164-Problem `HumanEval-164` Suite** (164 real Python tasks, pure inference wall) | **`55.00 s`** (`853.9 t/s`, **`151/164`**) | `102.05 s` (`452.9 t/s`, `151/164`) | **`1.86×` faster (`47.05 s` saved)** · exact **`151/164 (92.07%)`** pass@1 tie | [`humaneval164_1x.mp4`](assets/a2a_rtx3090_humaneval164_1x.mp4) |
| **Combined 3-Task Total** | **`107.64 s` (1m 48s)** | `173.43 s` (2m 53s) | **`1.61×` faster (`65.79 s` saved)** · `4/4 128/128 (0-DIFF PASS)` · `sm_86 STACK: 0` | [`benchmarks/a2a_rtx3090_longtasks/`](benchmarks/a2a_rtx3090_longtasks/) |

</details>

---

## Speed

### 5-Card Apples-to-Apples vs Official `Strata v0.2.29` (Same Quant, Same Machine)

Measured head-to-head on the exact same physical machine, GPU, quantization tier (`GSQ-RCO-IQ3_XXS` on 8/12 GB; `UD-IQ4_XS` on 24/32 GB), context window (`32K` on 8 GB, `64K` on 12–32 GB), and INT8 KV cache. `qwen4_fast_iq` ran `--mode hybrid` (`DFlash2` `df_vocab=98304`, default `df_conf=0.0` + `SamLookup` Suffix Automaton burst verify up to `T=128` on 24–32 GB / `T=8` on 8–12 GB) with **`128/128 (0-DIFF PASS)`** parity on every card; `Strata v0.2.29` (engine `0.1.77`) ran official `--draft dflash2 --draft-fallback none --spec 6 --draft-conf 0.35` (`106,299` draft vocab) with all default per-arch speed switches ON.

#### Official `standard-v1` Protocol (`reasoning_effort=xhigh`, `temp=1.0`, manifest `e75eff8b9fee`)

Both engines tokenized `standard-v1` identically (`48 / 4,064 / 16,358` perf tokens; `53 / 61 / 56 / 42` sanity instruction tokens) and tied **`53/60` vs `53/60`** on sanity across all 5 cards (`20/20` tool calls passed on both).

| GPU *(Power, Host CPU)* | Quant & Ctx | Short Decode (`q4f` vs `Strata`) | Short TTFT | 4K Decode | 16K Decode | 16K Prefill | 16K Total Wall | Sanity | Raw Receipts |
|---|---|---|---:|---|---|---:|---:|:---:|---|
| **RTX 3070 8 GB** *(300 W, EPYC 7302P 16c)* | `IQ3_XXS`, `32K` | **154.4** vs 128.2 (**+20.5%**) | **0.162s** vs 0.410s | **140.2** vs 136.1 (+3.0%) | **142.3** vs 132.0 (+7.8%) | 2,875 vs **3,210** | 9.27s vs **8.96s** | 11/12 vs 11/12 | [`a2a_8gb_rtx3070`](benchmarks/a2a_8gb_rtx3070_iq3xxs/) |
| **RTX 4070 12 GB** *(200 W, EPYC 7F52 16c)* | `IQ3_XXS`, `64K` | **231.7** vs 217.9 (+6.3%) | **0.070s** vs 0.209s | **209.7** vs 209.5 (+0.1%) | **205.0** vs 192.4 (+6.5%) | 4,152 vs **4,433** | 6.45s vs **6.33s** | **10/12** vs 9/12 | [`a2a_12gb_rtx4070`](benchmarks/a2a_12gb_rtx4070_iq3xxs/) |
| **RTX 3090 24 GB** *(335 W, EPYC 7532 32c)* | `UD-IQ4_XS`, `64K` | **380.6** vs 299.7 (**+27.0%**) | **0.029s** vs 0.172s | **308.8** vs 246.7 (**+25.2%**) | **313.9** vs 234.0 (**+34.2%**) | **5,675** vs 4,931 | **4.54s** vs 5.46s | 10/12 vs **11/12** | [`a2a_rtx3090`](benchmarks/a2a_rtx3090_ud_iq4xs/) |
| **RTX 4090 24 GB** *(300 W, EPYC 9654 96c)* | `UD-IQ4_XS`, `64K` | **446.8** vs 399.2 (**+11.9%**) | **0.019s** vs 0.100s | **362.9** vs 337.5 (+7.5%) | **368.9** vs 342.3 (+7.8%) | **11,273** vs 9,209 | **2.84s** vs 3.28s | 11/12 vs 11/12 | [`a2a_rtx4090`](benchmarks/a2a_rtx4090_ud_iq4xs/) |
| **RTX 5090 32 GB** *(450 W, EPYC 7C13 64c)* | `UD-IQ4_XS`, `64K` | 495.7 vs **496.1** (-0.1%) | **0.016s** vs 0.183s | **469.7** vs 443.6 (+5.9%) | **443.2** vs 424.6 (+4.4%) | **14,808** vs 11,539 | **2.26s** vs 2.64s | 11/12 vs 11/12 | [`a2a_rtx5090`](benchmarks/a2a_rtx5090_ud_iq4xs/) |

#### Cold 16-Prompt Apples-to-Apples Suite (`micro` overall, `macro` in parens, `tok/s`)

| GPU | Mode | Overall (`q4f` vs `Strata`) | Prose | Code | JSON | Edit | Long 8K–18K | Long Prefill | VRAM (`q4f` vs `Strata`) |
|---|---|---|---|---|---|---|---|---|---|
| **RTX 3070 8 GB** | Greedy / Sample | **176.4** vs 160.6 (**+9.9%**) · **167.8** vs 149.6 (**+12.2%**) | **142.3** / **135.5** vs 139.7 / 121.1 | **191.1** / **181.1** vs 164.5 / 156.8 | **190.8** / **177.1** vs 174.3 / 165.6 | **242.9** / **241.8** vs 193.2 / 185.8 | **169.7** (+7.2%) · **159.7** (+4.1%) | 2,702 vs **3,131** | 7,791 vs **7,169** MiB |
| **RTX 4070 12 GB** | Greedy / Sample | **271.1** vs 248.8 (**+9.0%**) · **260.1** vs 235.8 (**+10.3%**) | **208.9** / **198.4** vs 194.1 / 177.2 | **293.2** / **264.6** vs 268.4 / 234.1 | **306.5** / **297.3** vs 274.5 / 270.1 | **374.1** / **386.1** vs 341.1 / 335.8 | **271.6** (+9.2%) · **268.9** (+3.0%) | 4,058 vs **4,213** | 11,746 vs **11,282** MiB |
| **RTX 3090 24 GB** | Greedy / Sample | **428.0** vs 313.5 (**+36.5%**) · **416.9** vs 296.5 (**+40.6%**) | **310.1** / **299.6** vs 256.4 / 242.5 | **464.5** / **440.5** vs 316.1 / 297.5 | **482.7** / **462.6** vs 356.9 / 350.7 | **853.8** / **973.8** vs 424.7 / 399.9 | **404.2** (+29.1%) · **391.7** (+33.3%) | **5,558** vs 4,834 | 21,637 vs **21,059** MiB |
| **RTX 4090 24 GB** | Greedy / Sample | **524.7** vs 453.9 (**+15.6%**) · **497.1** vs 419.6 (**+18.5%**) | **379.6** / **370.5** vs 344.5 / 316.1 | **537.2** / **486.4** vs 467.0 / 420.4 | **612.3** / **592.2** vs 549.9 / 522.3 | **1,101.6** / **1,128.0** vs 625.4 / 595.2 | **509.6** (+7.9%) · **470.2** (+6.4%) | **11,112** vs 8,912 | 21,544 vs **21,152** MiB |
| **RTX 5090 32 GB** | Greedy / Sample | **589.7** vs 570.2 (+3.4%) · **565.4** vs 525.4 (+7.6%) | 425.4 / **411.5** vs **445.5** / 400.8 | **575.6** / **598.2** vs 566.2 / 526.5 | 661.7 / 658.6 vs **707.4** / **661.7** | **1,295.6** / **1,084.1** vs 764.5 / 750.2 | **604.0** (+1.2%) · 542.1 (-0.3%) | **14,562** vs 11,344 | 22,486 vs **21,664** MiB |

<details>
<summary><b>Same-card Blackwell comparison: <code>Basalt v0.7.2</code> (<code>NVFP4</code>) vs <code>qwen4_fast</code> Wave 23.4 (<code>sm_120a</code> <code>--fp4</code> / <code>--fp6</code>) on RTX 5090 (400 W host cap) + full disclosures</b></summary>

Measured back-to-back on the exact same **RTX 5090 32 GB (`400 W` host power cap vs `575 W` stock TDP, AMD EPYC 9554, CUDA 13.0 / `V13.0.88`, `64K` context)**. Raw receipts: [`benchmarks/a2a_rtx5090_400w_w23_vs_basalt/SUMMARY.md`](benchmarks/a2a_rtx5090_400w_w23_vs_basalt/SUMMARY.md).

<p align="center">
  <img src="assets/chart_engine_comparison.png" alt="Same-Card 400 W RTX 5090 Benchmark: Basalt v0.7.2 NVFP4 vs qwen4_fast Wave 23.4 --fp4 and --fp6" width="100%" />
</p>

| Metric *(Same 400 W RTX 5090)* | `Basalt v0.7.2` (`NVFP4`, `kv=int8`) | `qwen4_fast --fp4` (`W23.4 W4A8`) | `qwen4_fast --fp4 --pf-moe-w4a4` (Turbo) | `qwen4_fast --fp6` (`W4A8` + BF16 Head) |
|---|---|---|---|---|
| **`standard-v1` Short Decode / TTFT / Wall** | 513.9 / 0.159s / 1.15s | **655.6** (**+27.6%**) / **0.022s** (**7.2×**) / **0.80s** | **625.2** (+21.7%) / **0.020s** (**8.0×**) / **0.84s** | **570.5** (+11.0%) / **0.021s** / **0.92s** |
| **`standard-v1` 4K Decode / Prefill / Wall** | **529.0** / 28,219 / **1.11s** | 421.8 / 27,134 / 1.36s | 410.3 / **30,674** (**+8.7%**) / 1.38s | 378.8 / 25,441 / 1.51s |
| **`standard-v1` 16K Decode / Prefill / Wall** | **502.4** / **31,933** / **1.53s** | 422.5 / 23,493 / 1.91s | 427.1 / 26,109 / 1.82s | 377.6 / 22,236 / 2.09s |
| **`standard-v1` Sanity** | 9/12 | **10/12** | **10/12** | **10/12** |
| **16P Cold Greedy (micro / E2E)** | **713.1** / **566.5** tok/s | 655.2 / 528.0 tok/s | 638.6 / 527.3 tok/s | 633.8 / 509.1 tok/s |
| **16P Cold Sample (micro / E2E)** | **669.5** / **539.9** tok/s | 634.9 / 515.5 tok/s | 631.3 / 523.0 tok/s | 598.6 / 485.9 tok/s |
| **16P Greedy Edit / Sample Edit** | 1,036.5 / 968.5 tok/s | **1,038.5** / **1,163.5** (**+20.1%**) | 1,016.5 / **1,163.8** (**+20.2%**) | 971.0 / **979.9** |
| **Idle Server VRAM** | **20.9 GiB** (`21,378 MiB`) | 26.5 GiB (`27,140 MiB`) | 26.5 GiB (`27,140 MiB`) | 27.1 GiB (`27,750 MiB`) |

- **Honest framing:** On the exact same `400 W`-capped RTX 5090, `qwen4_fast` Wave 23.4 leads on `standard-v1` short decode (**`+27.6%`**), short TTFT (**`7.2×–8.0×`**) & short total latency (**`-30.5%`**), `standard-v1` 4K prefill with opt-in `--pf-moe-w4a4` (**`+8.7%`**, `30,674` vs `28,219`), sampled Edit (**`+20.1%`**, `1,163.5` vs `968.5`), sampled JSON (`938.6` vs `917.0`), and `standard-v1` sanity (**`10/12`** on all three modes vs `9/12`), plus cross-generation `8–48 GB` NVIDIA (`sm_80..sm_120a`) & Apple Silicon Metal 3.1 support. Basalt v0.7.2 (`NVFP4`) leads on overall 16P decode (`713.1 / 669.5` vs `655.2 / 634.9`; E2E `566.5 / 539.9` vs `528.0 / 523.0`), `16K–63K` prefill (`31.9K–28.8K` vs `26.1K–19.4K`), `standard-v1` 4K/16K decode, and lower idle VRAM (`20.9` vs `26.5 GiB`).
- **Wave 23.4 Blackwell `sm_120a` Prefill Upgrade (`cuBLASLt` MXFP8/NVFP4 + `W4A8` MoE):** Wave 23.4 lifts `qwen4_fast` prefill by **`1.7×–2.4×`** with **lower KLD vs BF16** (`0.1339` vs `0.1390` `--fp6`, `0.2379` vs `0.2505` `--fp4`) and **zero decode regression**: default zero-loss `W4A8` hits **`28.5K` peak / `25.0K` 4K / `22.1K` 16K** (`--fp6`, `149/164` HE-164) and **`31.3K` peak / `28.1K` 4K / `24.3K` 16K** (`--fp4`, `152/164` HE-164), while opt-in `--fp4 --pf-moe-w4a4` reaches **`37.7K` peak / `35.1K` 4K / `27.1K` 16K / `13.4K` at `1M` context**. Raw receipts: [`benchmarks/rtx5090_prefill_w23/SUMMARY.md`](benchmarks/rtx5090_prefill_w23/SUMMARY.md).
- **Full methodology disclosures** (Shard 1 SHA-256 hashes, PLE Shard 2 sizes, `ADAPT_FETCH` on Strata ≤16 GB, `--kv-resident`, `RLIMIT_MEMLOCK=0`, `3070` 125 GiB host RAM, `cuobjdump`/`ptxas` spill audit): see **[`docs/BENCHMARKS.md#2-5-card-apples-to-apples-vs-strata-v0229--blackwell-basalt-v072-v031`](docs/BENCHMARKS.md)**.

</details>

### Full Multi-Device Matrix vs Stock `llama.cpp`

Directly measured on physical hardware (single-stream deterministic greedy `temp=0`, **100% `0`-diff** speculative parity vs `nospec`, identical `chenwainuo/Qwen4-35B-A3B-qwen4_fast` weights). Stock `llama.cpp` (`aa16847` CUDA / `9ccc71b` Metal) compiled and run on the exact same machine (`-fa 1`, `-ngl 99` on ≥16 GB, max fitting `-ngl 30` on 12 GB).

| Device | Memory | Quant | Raw `T=1` | Avg Out | Peak | Prefill | vs `llama.cpp` | HE-164 `pass@1` |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **RTX 5090** (`--fp4`) | 32 GB | `NVFP4` | 388 | **1,480** | 1,714 | **28,051\*** *(35.1K W4A4)* | **6.5×** | **92.7%** *(W23)* |
| **RTX 5090** (`--fp6`) | 32 GB | `NVFP4+MXFP6` | 346 | **1,371** | 1,633 | **24,961\*** *(28.5K peak)* | **6.0×** | 90.9% |
| **RTX PRO 4500** (`--fp4` / `--fp6`) | 32 GB | `NVFP4` / `MXFP6` | 247 / 217 | **906** / **838** | 1,051 / 1,000 | 9,022 / 8,239 | **5.8×** / **5.4×** | 90.2% / 90.9% |
| **RTX 4090** | 24 GB | `IQ3_XXS` | 178 | **780** | 1,230 | 12,069 | **5.2×** | 90.2% |
| **RTX 5080** | 16 GB | `IQ3_XXS` | 156 | **653** | 826 | 7,403 | **4.0×** | 90.9% |
| **RTX 5070 Ti** | 16 GB | `IQ3_XXS` | 152 | **617** | 770 | 6,725 | **4.1×** | 92.1% |
| **RTX 4080** | 16 GB | `IQ3_XXS` | 151 | **615** | 780 | 6,974 | **5.5×\*** | 89.6% |
| **RTX 3090** | 24 GB | `IQ3_XXS` | 162 | **564** | 1,042 | 5,444 | **4.3×** | 90.9% |
| **RTX 3090** *(4-bit default)* | 24 GB | `UD-IQ4_XS` | 153 | **560** | 667 | 2,872 | **4.3×** | **95.1%** |
| **RTX 5060 Ti** | 16 GB | `IQ3_XXS` | 106 | **402** | 490 | 3,543 | **4.2×** | 89.0% |
| **RTX 3080 Ti** | 12 GB | `IQ3_XXS` | 114 | **307** | 364 | 1,421 | **30.7×** | 91.5% |
| **RTX 5070** | 12 GB | `IQ3_XXS` | 65 | **221** | 274 | 1,219 | **7.0×** | 92.7% |
| **RTX 4070** *(Wave 12.5 A2A)* | 12 GB | `IQ3_XXS` | 116 | **465** *(271 16P)* | 386 | 4,207 | **1.55×** *(vs Strata HE)* | 91.5% |
| **RTX 3070** *(Wave 12.5 A2A)* | 8 GB | `IQ3_XXS` | 71 | **176** *(16P greedy)* | 243 | 2,896 | **+9.9%–+20.5%** *(vs Strata)* | — |
| **RTX 3060** | 12 GB | `IQ3_XXS` | 55 | **178** | 203 | 811 | **155×\*** | 91.5% |
| **Apple M2 Pro** *(Metal 3.1 W12/13)* | 16 GB Unified | `IQ3_XXS` | **19.4** *(W13)* | **56.6** *(W12)* | **69.8** | **214.4** *(pp8192)* | **4.3×** *(6.8× Metal)* | 91.5% |

- **Blackwell `sm_120a` Wave 23.4 Prefill (`*`):** RTX 5090 `Prefill` shows `4K` `cuBLASLt` + zero-loss `W4A8` MoE throughput measured on a `400 W`-capped host (`31.3K` `--fp4` / `28.5K` `--fp6` peak; `35.1K` `4K` / `37.7K` peak / `13.4K` `1M` with opt-in `--pf-moe-w4a4`; raw logs: [`benchmarks/rtx5090_prefill_w23/SUMMARY.md`](benchmarks/rtx5090_prefill_w23/SUMMARY.md)).
- **Apple Silicon Metal Wave 13 highlights:** restricted `98K + special-tail` draft vocab cuts `DFlash2` draft to **`5.65 ms`** (`5.42 ms` GPU), `SamLookup` Suffix Automaton `T=64` burst verify lifts code-edit acceptance to **`14.07×`** (`+47%`), `2×2` prefill `sgMMA` hits **`214.4 tok/s`** (`pp2048`/`pp8192`), raw `NoSpec` reaches **`19.4 tok/s`** in a safe **`9.76 GiB`** wired ceiling (`10/10 0-Diff`), while stock `llama.cpp` `-ngl 99` OOM-crashes on 16 GB Macs.
- **Full 17-device matrix** (including `L40S`, `RTX A6000`, `RTX 4070 Ti SUPER`, `RTX 4070 Ti`, `RTX 2000 Ada`), host caveats (`*`), `2K → 1M` Needle-in-a-Haystack scaling, and raw logs: **[`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)** · **[Live Interactive Dashboard](https://qwen4-fast.vercel.app/#benchmarks)**.

---

## Quality & KLD

<p align="center">
  <img src="assets/chart_vram_accuracy.png" alt="Head-to-Head Accuracy vs Strata v0.2.29 and Standalone qwen4_fast Dual-Track KLD vs BF16" width="100%" />
</p>

### Head-to-Head Accuracy vs `Strata v0.2.29` (Same Quant, Same Machine, `temp=0.0`)

| Benchmark | Hardware & Quant | `qwen4_fast_iq` | `Strata v0.2.29` | Δ & Wall-Clock |
|---|---|---|---|---|
| **HumanEval-164** (`enable_thinking=False`) | RTX 3090 24 GB, `UD-IQ4_XS` | 151/164 (92.07%) @ **853.9 tok/s** (**55.00s**) | 151/164 (92.07%) @ 452.9 tok/s (102.05s) | Exact **0.00%** tie · **1.86×** faster (`47.05s` saved) |
| **HumanEval-164** (`enable_thinking=False`) | RTX 4070 12 GB, `IQ3_XXS` | 150/164 (91.46%) @ **464.8 tok/s** (**80.2s**) | 150/164 (91.46%) @ 368.5 tok/s (124.1s) | Exact **0.00%** tie · **1.55×** faster (`-35.4%` wall) |
| **HumanEval-164** (`enable_thinking=False`) | RTX 5090 450 W, `UD-IQ4_XS` | 150/164 (91.46%) @ **1,368.9 tok/s** (**26.0s**) | **151/164 (92.07%)** @ 855.3 tok/s (57.1s) | `-0.61%` (1 prob) · **2.20×** faster (`-54.5%` wall) |
| **GSM8K-200** (`enable_thinking=False`) | RTX 5090 450 W, `UD-IQ4_XS` | 192/200 (96.00%) @ **711.0 tok/s** (**66.5s**) | **193/200 (96.50%)** @ 680.6 tok/s (91.9s) | `-0.50%` (1 prob) · **1.38×** faster (`-27.6%` wall) |
| **LiveCodeBench v6** (`175` unseen 2025, `reasoning=low`)\* | RTX 5090 400 W\*, `UD-IQ4_XS` | 85/175 (48.57%) · Med **27/52** · 525.4 tok/s (1,336.0s) | **86/175 (49.14%)** · Med 25/52 · **547.9 tok/s** (**1,231.0s**) | `-0.57%` (1 prob) · `+8.5%` wall (`67` vs `12` 8K caps) |
| **BFCL v3** (`1,240` tool calls, `reasoning=low`)\* | RTX 5090 400 W\*, `UD-IQ4_XS` | 1,060/1,240 (85.48%) @ **529.2 tok/s** (**423.0s**) | **1,064/1,240 (85.81%)** @ 487.8 tok/s (529.9s) | `-0.33%` (4 cases) · **1.25×** faster (`-20.2%` wall) |
| **10,240-tok 5-File Feature Build** (`enable_thinking=False`)\* | RTX 5090 400 W\*, `UD-IQ4_XS` | **17.15s** (`13,026` ptok · 22.0 GiB) | 17.19s (`13,055` ptok · **21.2 GiB**) | Dead heat (`-0.2%` wall) |

*\*LiveCodeBench v6, BFCL v3, and the 10,240-tok feature build ran on the earlier 400 W RTX 5090 host; HumanEval-164 and GSM8K-200 above were re-run on the post-fix `4/4 128/128 (0-DIFF PASS)` binary. On LiveCodeBench v6, `qwen4_fast` hit the `8,192`-token cap `67` times (`empty_code: 64`) vs Strata `12` (`empty_code: 0`) because `tools/serve.py` relies on Qwen4's Jinja template without a server-side thinking-token cap or loop guard.*

### Exact Dual-Track KL Divergence vs Uncompressed Official BF16 (`Qwen/Qwen4-35B-A3B`)

Standalone `qwen4_fast` fidelity measurement (`248,320`-vocabulary FP32 `KL(P_bf16 || P_quant)`) across **WikiText-2 raw** (`4,088` positions, `ref PPL = 9.09`) and **Assistant Chat** (`1,873` assistant-only masked positions, `ref PPL = 2.00`). `UD-IQ4_XS`, `--fp4`, and Strata engine KLD were not directly measured in this file. Raw JSON: [`benchmarks/quality/kld_vs_bf16.json`](benchmarks/quality/kld_vs_bf16.json).

| Quantization | WikiText-2 KLD | Chat KLD | Top-1 Match *(WT2 / Chat)* | Top-5 Match *(WT2 / Chat)* | Engine Support |
|---|---:|---:|---:|---:|---|
| **`Unsloth UD-Q4_K_M`** | **0.0612** | **0.0214** | 88.75% / **97.54%** | 99.58% / **99.95%** | `qwen4_fast_iq` (24–48 GB) |
| **`NVFP4+MXFP6` (`--fp6`)** | **0.0957** | **0.0319** | 86.30% / **96.32%** | 99.17% / **99.89%** | `qwen4_fast` (32 GB Blackwell, exact BF16 `lm_head`) |
| **`GSQ-RCO-IQ3_XXS`** | **0.1835** | **0.0543** | 82.78% / **94.77%** | 98.02% / **99.84%** | `qwen4_fast_iq` / `qwen4_fast_metal` (12–48 GB & Mac) |

### Non-Saturated Reasoning, Coding & Tool-Calling (`1× RTX 5090`, `--fp6`)

Measured end-to-end through `tools/serve.py` (`tools/eval_quality_suite.py`). Raw receipts: [`benchmarks/quality/rtx5090_fp6_gpqa198_32k.json`](benchmarks/quality/rtx5090_fp6_gpqa198_32k.json) and [`benchmarks/quality/rtx5090_fp6_quality.json`](benchmarks/quality/rtx5090_fp6_quality.json).

| Benchmark | RTX 5090 `--fp6` | Throughput | Protocol & Reference Notes |
|---|---:|---:|---|
| **GPQA Diamond** (`198` grad science Qs) | **84.3%** *(167/198)* | 411 tok/s *(533 med · 908 peak)* | Qwen4 official sampling (`temp=1.0, top_p=0.95, top_k=20`, `32K` cap, `avg@1`, `1.42M` tok); **91.6%** (`163/178`) non-truncated; Qwen BF16 ref `86.9%` uses `64K avg@4` |
| **LiveCodeBench v6** (`175` unseen 2025) | **48.0%** *(84/175)* | 598 tok/s | `8K` greedy cap · Easy **43/43 (100%)** · Medium **31/52 (59.6%)** · Hard `10/80` |
| **BFCL v3 Tool Calling** (`1,240` prompts) | **85.4%** *(1,059/1,240)* | 569 tok/s | Simple **91.8%** · Multiple **90.5%** · Parallel **85.5%** · Parallel-Multiple **81.5%** |

---

## Coding Tools

**[OpenCode](https://opencode.ai)** is the primary one-command experience — `install.sh` / `deploy.ps1` and `qwen4 opencode` scaffold your project directory and deep-merge `opencode.json` with your exact GPU context limit and native Qwen4 `<think>` + XML tool calling.

The local daemon (`tools/serve.py`) speaks **OpenAI `/v1/chat/completions`** (with auto-compaction `context_length_exceeded` signaling), **Anthropic `/v1/messages`** (plus `/v1/messages/count_tokens`), and **OpenAI `/v1/responses`**. Connect any supported tool non-destructively with `qwen4 connect`:

```bash
qwen4 connect <tool> --write --check   # preview without --write; verify live endpoint with --check
```

| Tool | Protocol | Config Target (Non-Destructive Backup) |
|---|---|---|
| **OpenCode** *(Default)* | `/v1/chat/completions` | Project `opencode.json` (`qwen4_fast/qwen4-35b-a3b`) |
| **Claude Code** | `/v1/messages` | Project `.claude/settings.local.json` (`ANTHROPIC_BASE_URL`) |
| **Codex CLI** | `/v1/responses` | Non-clobbering `[profiles.qwen4_fast]` in `~/.codex/config.toml` |
| **Pi** | `/v1/chat/completions` | `~/.pi/agent/models.json` (`qwen4_fast` provider) |
| **Hermes** | `/v1/chat/completions` | `~/.hermes/config.yaml` (`model:` block, `.bak` backup) |
| **Cline / Cherry Studio / Open WebUI / Chatbox** | `/v1` or `/v1/messages` | Base URL `http://127.0.0.1:8080/v1`, key `local`, model `qwen4-35b-a3b` |

<details>
<summary><b>Auto-Generated <code>opencode.json</code> &amp; Mobile PWA Example</b></summary>

```json
{
  "$schema": "https://opencode.ai/config.json",
  "model": "qwen4_fast/qwen4-35b-a3b",
  "provider": {
    "qwen4_fast": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "qwen4_fast (Local Qwen4-35B-A3B)",
      "options": { "baseURL": "http://127.0.0.1:8080/v1", "apiKey": "local" },
      "models": {
        "qwen4-35b-a3b": {
          "name": "Qwen4-35B-A3B (qwen4_fast)",
          "reasoning": true,
          "tool_call": true,
          "limit": { "context": 65536, "output": 32768 }
        }
      }
    }
  }
}
```

Run `qwen4 --phone` for an authenticated Tailscale/LAN URL + terminal QR code (Add to Home Screen on iOS/Android, or paste `/v1` into Enchanted, Pal Chat, or ChatBox).

</details>

### Use with Strata, Unsloth Studio & Other UIs

If you already have a favorite desktop or web chat app, you can point it at the local server. Nothing extra to install, and you still get the same 0-diff engine.

| Setting | Value |
|---|---|
| **Base URL** | `http://127.0.0.1:8080/v1` *(Anthropic clients: `http://127.0.0.1:8080`)* |
| **API key** | `local` *(or your `--phone` Bearer token off-localhost)* |
| **Model** | `qwen4-35b-a3b` *(auto-listed via `GET /v1/models`)* |

| App | Where to add it |
|---|---|
| **[Strata Desktop](https://github.com/Niko1221/Strata)** | Settings → Models → **Add custom connection** · Protocol **OpenAI Chat** · Reasoning format `auto` |
| **[Unsloth Studio](https://github.com/unslothai/unsloth)** | Settings → Connections → **Model Servers** · type **llama.cpp** / **vLLM** *(recommended)* or **Custom** |
| **[Cherry Studio](https://cherry-ai.com)** | Settings → Model Providers → **Add** · Provider Type **OpenAI** |
| **[Open WebUI](https://openwebui.com)** | Admin Panel → Settings → Connections → **OpenAI API** *(Docker Desktop: `host.docker.internal:8080`)* |
| **[Chatbox](https://chatboxai.app)** | Settings → Model Provider → **Add Custom Provider** · API Mode **OpenAI API Compatible** |
| Jan · AnythingLLM · LobeChat · LibreChat · Msty · Enchanted · SillyTavern | Any custom OpenAI-compatible (or Anthropic) endpoint setting |

> **Tip:** Unload or stop the app's own local model first so two engines aren't competing for VRAM. Step-by-step setup, Docker networking, and fixes: **[`docs/THIRD_PARTY_UIS.md`](docs/THIRD_PARTY_UIS.md)**.

### Prefix cache on Apple Silicon (`qwen4_fast_metal`)

The next turn of a conversation does not re-read its history: the Metal engine checkpoints its recurrent state at the last prefill-chunk boundary of each prompt and resumes from there, re-reading at most one chunk (`128` tokens; `64` on Macs under 20 GB). Greedy replies are byte-identical to the engine with the cache off. `--no-prefix-cache` turns it off; `--prefix-cache-slots N` sets the number of checkpoints (default `4`, ~73 MiB of host RAM each, allocated when first used).

- **One conversation by default.** The attention KV stays where it is and is not copied, so a request that does not continue the conversation in memory (another chat, a title or summary call from the UI) starts from token 0 and the previous conversation's checkpoints are dropped.
- **Several conversations with `--prefix-cache-ram-gib X`.** Up to `X` GiB of host RAM keeps a copy of each conversation's KV with its checkpoint, taken just before another request overwrites it and copied back when that conversation returns. Default `0` = off, so memory use is unchanged unless you ask. With a budget the slot default rises to `8`. Memory is unified, so the budget is capped at half of the RAM the engine has not wired for Metal, minus the slots (a warning says so).
- **Size of a kept KV**, all 10 attention layers, per token of checkpointed prefix: BF16 ≈ `20.8 KB`, INT8 ≈ `11.2 KB`, INT4 ≈ `6.1 KB`.
- **What causes a miss:** history that changed below the checkpoint (edited or truncated messages, a different system prompt or tool list), a conversation evicted to stay within the budget (least recently used first) or pushed out of its slot, or a prompt of 64 tokens or fewer. A miss is only slower: the prompt is read from token 0.
- **Still one request at a time.** The cache removes re-reading, it does not add concurrency.

`tools/serve.py` passes `--prefix-cache-ram-gib`, `--prefix-cache-slots` and `--no-prefix-cache` through to `qwen4_fast_metal`. Start the server with `QWEN4_LOG_CACHE=1` for a `HIT` / `MISS` line per request; totals are printed when the engine exits. `tools/eval_prefix_cache_interleave.py` records an interleaved two-conversation run over the HTTP API and compares recordings byte for byte (pass `--tokens-a` / `--tokens-b` to fit the window: its defaults need `--max-seq 131072`). `make -f Makefile.metal test-prefix-cache` runs the cache's bookkeeping against fake buffers, without weights or a GPU.

---

## Hardware

All pre-packed weights (`nvfp4/`, `ud_iq4_xs/`, `iq3_xxs/`, `tokenizer-compat/`) live in one Apache-2.0 repo: **[`chenwainuo/Qwen4-35B-A3B-qwen4_fast`](https://huggingface.co/chenwainuo/Qwen4-35B-A3B-qwen4_fast)**. On 24–48 GB cards, `qwen4_fast_iq` defaults to **4-bit `Unsloth UD-IQ4_XS`** (Apache-2.0 static weights packed losslessly into `.q4iq` running 100% on our native CUDA kernels — zero Unsloth runtime) and also supports `Q4_K`, `Q6_K`, and `Q8_0` via `tools/pack_gguf_iq.py`.

| Memory Tier | Example Hardware | Track & Engine | Disk | Default KV & Max Context |
|---|---|---|---:|---|
| **32 GB+ Blackwell** | RTX 5090, RTX PRO 4500 | `nvfp4/` (`qwen4_fast`) | ~45 GB | `--fp6` *(or `--fp4`)* · `64K` BF16 / `512K` FP8 / **`1M`** INT4 |
| **24–48 GB NVIDIA** | RTX 3090, 4090, A6000, L40S | `ud_iq4_xs/` (`qwen4_fast_iq`, 4-bit default) | ~32 GB | `64K` INT8 (24 GB: `22.0 GiB`, 100% VRAM) / BF16 (48 GB) · `--track iq3_xxs` opt. |
| **16 GB NVIDIA** | RTX 5080, 5070 Ti, 4080, 4070 Ti S, 5060 Ti, 2000 Ada | `iq3_xxs/` (`qwen4_fast_iq`) | ~27 GB | `64K` INT8 / **`256K`** INT4 · 100% experts in VRAM (`14.3 GiB`) |
| **12 GB NVIDIA** | RTX 3060, 3080 Ti, 4070, 4070 Ti, 5070 *(32 GB RAM rec.)* | `iq3_xxs/` (`qwen4_fast_iq`) | ~27 GB | `64K` INT8 / **`256K`** INT4 · 66–78% hot experts in VRAM + hybrid AVX2/PCIe |
| **8 GB NVIDIA** | RTX 3070, 4060 *(32–64 GB RAM rec.)* | `iq3_xxs/` (`qwen4_fast_iq`) | ~27 GB | `32K` INT8 · 37.4% hot experts in VRAM + Wave 12.5 hybrid AVX2/PCIe (`154–176 tok/s` on RTX 3070) |
| **Apple Silicon 16 GB+** | M2 Pro 16 GB → M4 Ultra (`Metal 3.1`) | `iq3_xxs/` (`qwen4_fast_metal`) | ~27 GB | `16K` INT8 (16 GB) / `64K` INT8–BF16 (24 GB+) · NVMe PLE + LRU |

> **Note on 8 GB GPUs:** With Wave 12.5 hybrid CPU AVX2+FMA / PCIe cold-expert co-execution and a 32K INT8 KV cap, an **RTX 3070 8 GB** reaches **`154.4 tok/s`** (`standard-v1` short, `+20.5%` vs Strata) and **`176.4` greedy / `167.8` sample** on the 16-prompt A2A suite (`3/3 128/128 0-Diff`). Model host-RAM buffers total **`22.96 GiB`** (`0.95` embed + `10.73` PLE + `11.28` cold-expert pool), so we recommend **`32–64 GB` system RAM** (verified on a `125 GiB` RAM EPYC host; not directly tested on a 32 GB consumer desktop).

---

## Docs

- **[Benchmarks & Raw Receipts (`docs/BENCHMARKS.md`)](docs/BENCHMARKS.md)** — Full 17-device matrix vs `llama.cpp`, Dual-Track KLD tables, GPQA/LCB/BFCL breakdown, `2K → 1M` Needle scaling, and Apple Silicon Wave 0→13 log.
- **[Third-Party UIs (`docs/THIRD_PARTY_UIS.md`)](docs/THIRD_PARTY_UIS.md)** — Connect Strata Desktop, Unsloth Studio, Cherry Studio, Open WebUI, Chatbox, or any OpenAI / Anthropic client to `http://127.0.0.1:8080/v1`.
- **[Troubleshooting (`docs/TROUBLESHOOTING.md`)](docs/TROUBLESHOOTING.md)** — `qwen4 doctor`, `hf_xet` downloads, CUDA runtime libs, 12 GB VRAM / WSL2 RAM tips, 16 GB Mac memory headroom, and client integration fixes.
- **[Safety & Security (`docs/SAFETY.md`)](docs/SAFETY.md)** — Localhost defaults, `--phone` Bearer auth, non-destructive config backups, weight provenance, and agentic tool execution boundaries.
- **[Agent & Developer Guide (`AGENTS.md`)](AGENTS.md)** — Engine architecture (`sm_120a`, `sm_80..120`, Metal 3.1), build commands, and strict Gate A (`0`-diff) / Gate B verification rules.
- **[Apple Silicon Metal Spec (`MAC_METAL_SPEC.md`)](MAC_METAL_SPEC.md)** · **[Engineering Report (`BENCHMARK_REPORT.md`)](BENCHMARK_REPORT.md)** · **[简体中文文档 (`docs/lang/README.zh-CN.md`)](docs/lang/README.zh-CN.md)**

---

## License

Apache 2.0 — see [LICENSE](LICENSE).
