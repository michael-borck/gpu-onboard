#!/usr/bin/env python3
"""
GPU Onboarding & Validation Script
Targets: Second-hand NVIDIA GPUs (900–4000 series, 2–24 GB VRAM)

Usage:
    python3 gpu_onboard.py                  # test all GPUs
    python3 gpu_onboard.py --gpu 0          # test GPU 0 only
    python3 gpu_onboard.py --stress 120     # stress for 120 seconds (default 60)
    python3 gpu_onboard.py --no-stress      # skip stress test
    python3 gpu_onboard.py --no-memtest     # skip VRAM fill test
    python3 gpu_onboard.py --no-bench       # skip performance benchmarks
    python3 gpu_onboard.py --out report.json

Requirements:
    - NVIDIA drivers installed (nvidia-smi must be in PATH)
    - Python 3.7+
    - For VRAM fill test: pip install torch  (or cupy-cudaXXX)
"""

import argparse
import datetime
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

# ─── CUDA memory helpers ─────────────────────────────────────────────────────

def cuda_free_memory(gpu_index, torch):
    """
    Aggressively release all cached CUDA memory back to the driver.
    Runs Python GC first to drop any lingering tensor references,
    then flushes PyTorch's caching allocator twice (GC can resurrect
    objects that hold tensors, so a second pass is safer).
    """
    import gc
    gc.collect()
    torch.cuda.synchronize(gpu_index)
    torch.cuda.empty_cache()
    gc.collect()
    torch.cuda.empty_cache()


def cuda_free_mib(gpu_index, torch):
    """Return MiB actually free on the device right now (from the driver, not PyTorch cache)."""
    free_bytes, _ = torch.cuda.mem_get_info(gpu_index)
    return free_bytes // (1024 * 1024)


# ─── Colour helpers (falls back gracefully if terminal doesn't support it) ────
try:
    from colorama import init as colorama_init, Fore, Style
    colorama_init(autoreset=True)
    RED    = Fore.RED
    GREEN  = Fore.GREEN
    YELLOW = Fore.YELLOW
    CYAN   = Fore.CYAN
    BOLD   = Style.BRIGHT
    RESET  = Style.RESET_ALL
except ImportError:
    RED = GREEN = YELLOW = CYAN = BOLD = RESET = ""

def ok(msg):   print(f"{GREEN}[PASS]{RESET} {msg}")
def warn(msg): print(f"{YELLOW}[WARN]{RESET} {msg}")
def err(msg):  print(f"{RED}[FAIL]{RESET} {msg}")
def info(msg): print(f"{CYAN}[INFO]{RESET} {msg}")
def head(msg): print(f"\n{BOLD}{'─'*60}\n  {msg}\n{'─'*60}{RESET}")


# ─── nvidia-smi helpers ───────────────────────────────────────────────────────

def smi(*fields, gpu_index=None, loop_ms=None):
    """
    Run nvidia-smi and return a list of dicts (one per GPU, or per sample).
    fields: nvidia-smi query field names without the 'nvidia-smi --query-gpu=' prefix.
    """
    query = ",".join(fields)
    cmd = ["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"]
    if gpu_index is not None:
        cmd += [f"--id={gpu_index}"]
    if loop_ms is not None:
        cmd += [f"--loop-ms={loop_ms}"]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"nvidia-smi failed: {result.stderr.strip()}")
    rows = []
    for line in result.stdout.strip().splitlines():
        values = [v.strip() for v in line.split(",")]
        rows.append(dict(zip(fields, values)))
    return rows


# ─── Host machine info ───────────────────────────────────────────────────────

def _run(cmd, default="N/A"):
    """Run a shell command, return stdout or default on failure."""
    try:
        return subprocess.check_output(cmd, stderr=subprocess.DEVNULL,
                                       text=True).strip()
    except Exception:
        return default


def collect_host_info():
    """
    Collect basic host machine specs for context.
    All commands run without sudo — falls back gracefully.
    """
    info = {}

    # Hostname + OS
    info["hostname"]    = _run(["hostname"])
    info["os"]          = _run(["lsb_release", "-ds"],
                               default=_run(["cat", "/etc/os-release"],
                                            default="N/A").split("\n")[0])
    info["kernel"]      = _run(["uname", "-r"])
    info["arch"]        = _run(["uname", "-m"])

    # CPU — parse lscpu for the fields we want
    lscpu = _run(["lscpu"])
    def lscpu_field(key):
        for line in lscpu.splitlines():
            if line.startswith(key + ":"):
                return line.split(":", 1)[1].strip()
        return "N/A"
    info["cpu_model"]   = lscpu_field("Model name")
    info["cpu_sockets"] = lscpu_field("Socket(s)")
    info["cpu_cores"]   = lscpu_field("Core(s) per socket")
    info["cpu_threads"] = lscpu_field("Thread(s) per core")
    info["cpu_mhz_max"] = lscpu_field("CPU max MHz")

    # RAM — /proc/meminfo MemTotal
    meminfo = _run(["grep", "MemTotal", "/proc/meminfo"])
    info["ram_total"] = meminfo.split()[1] + " kB" if meminfo != "N/A" else "N/A"
    try:
        ram_gib = int(meminfo.split()[1]) / (1024 ** 2)
        info["ram_total"] = f"{ram_gib:.1f} GiB"
    except (IndexError, ValueError):
        pass

    # NVIDIA driver version (from nvidia-smi directly)
    info["nvidia_driver"] = _run(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
        default="N/A"
    ).splitlines()[0] if True else "N/A"

    # Python version
    info["python"] = sys.version.split()[0]

    return info


def check_nvidia_smi():
    """Verify nvidia-smi is present and drivers are loaded."""
    try:
        r = subprocess.run(["nvidia-smi"], capture_output=True, text=True)
        if r.returncode != 0:
            err("nvidia-smi returned an error. Are NVIDIA drivers installed?")
            sys.exit(1)
    except FileNotFoundError:
        err("nvidia-smi not found. Install NVIDIA drivers first.")
        sys.exit(1)


def list_gpus():
    """Return a list of GPU indices present in the system."""
    rows = smi("index")
    return [int(r["index"]) for r in rows]


def gpu_static_info(idx):
    """Collect static / identity info for one GPU."""
    fields = [
        "index", "name", "uuid",
        "serial",                # populated on datacenter cards; [N/A] on consumer GPUs
        "driver_version", "vbios_version",
        "memory.total",          # MiB
        "pcie.link.gen.current", "pcie.link.width.current",
        "pcie.link.gen.max",     "pcie.link.width.max",
        "compute_cap",
    ]
    row = smi(*fields, gpu_index=idx)[0]
    # Convert memory to int MiB
    row["memory.total"] = int(row["memory.total"])
    return row


def gpu_live_sample(idx):
    """One snapshot of live metrics."""
    fields = [
        "temperature.gpu",
        "fan.speed",
        "power.draw",
        "power.limit",
        "clocks.gr",            # graphics clock MHz
        "clocks.mem",           # memory clock MHz
        "utilization.gpu",
        "utilization.memory",
        "memory.used",
        "memory.free",
        "ecc.errors.corrected.aggregate.total",
        "ecc.errors.uncorrected.aggregate.total",
    ]
    try:
        row = smi(*fields, gpu_index=idx)[0]
    except Exception:
        # Some older cards don't report ECC – retry without it
        fields = fields[:-2]
        row = smi(*fields, gpu_index=idx)[0]
        row["ecc.errors.corrected.aggregate.total"]   = "N/A"
        row["ecc.errors.uncorrected.aggregate.total"] = "N/A"
    return row


# ─── Monitoring thread ────────────────────────────────────────────────────────

class GPUMonitor(threading.Thread):
    """
    Polls nvidia-smi every `interval` seconds in a background thread.
    Stores samples in self.samples. Call .stop() to end.
    """
    def __init__(self, gpu_index, interval=2.0):
        super().__init__(daemon=True)
        self.gpu_index = gpu_index
        self.interval  = interval
        self.samples   = []
        self._stop_evt = threading.Event()

    def run(self):
        while not self._stop_evt.is_set():
            try:
                sample = gpu_live_sample(self.gpu_index)
                sample["ts"] = time.time()
                self.samples.append(sample)
            except Exception as exc:
                self.samples.append({"error": str(exc), "ts": time.time()})
            self._stop_evt.wait(self.interval)

    def stop(self):
        self._stop_evt.set()
        self.join()

    def summary(self):
        """Return min/max/avg for key metrics across all samples."""
        if not self.samples:
            return {}
        def stats(key):
            vals = []
            for s in self.samples:
                v = s.get(key, "N/A")
                try:
                    vals.append(float(v))
                except (ValueError, TypeError):
                    pass
            if not vals:
                return {"min": "N/A", "max": "N/A", "avg": "N/A"}
            return {
                "min": round(min(vals), 1),
                "max": round(max(vals), 1),
                "avg": round(sum(vals) / len(vals), 1),
            }
        return {
            "temp_c":        stats("temperature.gpu"),
            "fan_pct":       stats("fan.speed"),
            "power_w":       stats("power.draw"),
            "gpu_util_pct":  stats("utilization.gpu"),
            "mem_util_pct":  stats("utilization.memory"),
            "graphics_mhz":  stats("clocks.gr"),
            "memory_mhz":    stats("clocks.mem"),
        }


# ─── VRAM fill & pattern test ─────────────────────────────────────────────────

def detect_cuda_lib():
    """Try to import torch or cupy. Return ('torch'/'cupy'/None, module)."""
    try:
        import torch
        if not torch.cuda.is_available():
            return None, None
        return "torch", torch
    except ImportError:
        pass
    try:
        import cupy
        return "cupy", cupy
    except ImportError:
        pass
    return None, None


def vram_fill_test_torch(gpu_index, total_mib, torch):
    """
    Fill as much VRAM as possible with a known pattern and verify it.
    Returns (passed: bool, errors: list[str], filled_mib: int)
    """
    errors = []
    device = torch.device(f"cuda:{gpu_index}")
    torch.cuda.set_device(device)

    # Base the fill target on what PyTorch can actually see right now, not the
    # nvidia-smi total.  The CUDA driver + PyTorch runtime consume ~400 MiB
    # before we start, so targeting (nvidia-smi total - 128) leaves almost
    # nothing free after filling — starving the verifier of workspace.
    # mem_get_info() returns the driver-level free bytes, which already accounts
    # for that overhead, so (free_now - headroom) gives a genuine 128 MiB buffer.
    headroom_mib = 128
    free_now_mib = torch.cuda.mem_get_info(gpu_index)[0] // (1024 * 1024)
    target_mib   = free_now_mib - headroom_mib
    chunk_mib    = 512   # allocate in chunks so we can catch partial fills
    chunks       = []
    filled_mib   = 0

    info(f"  Filling VRAM with pattern (target {target_mib} MiB, {headroom_mib} MiB headroom) …")

    # ── Phase 1: Fill ────────────────────────────────────────────────────────
    while filled_mib < target_mib:
        remaining  = target_mib - filled_mib
        this_chunk = min(chunk_mib, remaining)
        n_floats   = (this_chunk * 1024 * 1024) // 4   # float32 = 4 bytes
        try:
            t = torch.full((n_floats,), 0xDEADBEEF % (2**24),
                           dtype=torch.float32, device=device)
            chunks.append(t)
            filled_mib += this_chunk
        except RuntimeError:
            # Hit OOM earlier than expected – that's OK
            break

    info(f"  Filled {filled_mib} MiB. Running read-back verification …")

    # Flush any cache residue left over from the Phase 1 OOM attempt.
    # PyTorch's allocator reserves blocks during a failed allocation and holds
    # them until explicitly released — freeing them here gives the verifier
    # enough room to allocate its temporary boolean tensors.
    torch.cuda.empty_cache()

    # ── Phase 2: Verify ──────────────────────────────────────────────────────
    # Use min/max reductions rather than `sl == pattern_val`.
    # Equality creates a full-size boolean tensor (O(n) extra VRAM) which
    # triggers OOM when VRAM is nearly full.  Min/max reductions run as a
    # single kernel with O(1) workspace — negligible extra allocation — and
    # are equally reliable: if every element equals pattern_val then
    # min == max == pattern_val; any corrupted cell shifts one or both values.
    pattern_val  = float(0xDEADBEEF % (2**24))
    slice_floats = (4 * 1024 * 1024) // 4   # 4 MiB slices (fine now — no boolean tensor)
    bad_chunks   = 0
    for i, t in enumerate(chunks):
        chunk_bad = False
        for start in range(0, len(t), slice_floats):
            sl = t[start : start + slice_floats]
            lo, hi = torch.aminmax(sl)
            if lo.item() != pattern_val or hi.item() != pattern_val:
                chunk_bad = True
                break
        if chunk_bad:
            bad_chunks += 1
            errors.append(f"Pattern mismatch in chunk {i} (every {chunk_mib} MiB)")

    # ── Phase 3: Free ────────────────────────────────────────────────────────
    del chunks
    cuda_free_memory(gpu_index, torch)

    return (bad_chunks == 0), errors, filled_mib


def vram_fill_test_cupy(gpu_index, total_mib, cupy):
    """Same idea using CuPy."""
    errors    = []
    headroom  = 128
    target    = total_mib - headroom
    chunk_mib = 512
    arrays    = []
    filled    = 0
    pattern   = 0xDEAD

    with cupy.cuda.Device(gpu_index):
        info(f"  Filling VRAM with pattern (target {target} MiB) …")
        while filled < target:
            this = min(chunk_mib, target - filled)
            n    = (this * 1024 * 1024) // 2   # uint16
            try:
                a = cupy.full(n, pattern, dtype=cupy.uint16)
                arrays.append(a)
                filled += this
            except cupy.cuda.memory.OutOfMemoryError:
                break

        info(f"  Filled {filled} MiB. Verifying …")
        bad = 0
        for i, a in enumerate(arrays):
            if not cupy.all(a == pattern):
                bad += 1
                errors.append(f"Pattern mismatch in chunk {i}")

        del arrays
        cupy.get_default_memory_pool().free_all_blocks()

    return (bad == 0), errors, filled


def run_vram_test(gpu_index, static_info, lib_name, lib):
    total_mib = static_info["memory.total"]
    info(f"  VRAM: {total_mib} MiB total")

    if lib_name == "torch":
        passed, errors, filled = vram_fill_test_torch(gpu_index, total_mib, lib)
    elif lib_name == "cupy":
        passed, errors, filled = vram_fill_test_cupy(gpu_index, total_mib, lib)
    else:
        warn("  No CUDA library (torch/cupy) found – skipping VRAM fill test.")
        warn("  Install one:  pip install torch  OR  pip install cupy-cuda12x")
        return {"skipped": True}

    result = {
        "total_mib":  total_mib,
        "filled_mib": filled,
        "passed":     passed,
        "errors":     errors,
    }

    if passed:
        ok(f"  VRAM fill test passed ({filled}/{total_mib} MiB tested, no pattern errors)")
    else:
        err(f"  VRAM fill test FAILED – {len(errors)} chunk(s) had errors:")
        for e in errors:
            err(f"    • {e}")

    return result


# ─── Compute stress test ──────────────────────────────────────────────────────

def stress_test_torch(gpu_index, duration_s, torch, monitor):
    """
    Hammer the GPU with large matrix multiplications.
    Checks for thermal throttling and sustained compute.
    """
    device = torch.device(f"cuda:{gpu_index}")
    torch.cuda.set_device(device)

    # Size matrix to fit in 40% of currently-free VRAM (two fp16 matrices)
    free_mib = cuda_free_mib(gpu_index, torch)
    max_elems = int(free_mib * 0.4 * 1024 * 1024 / 2 / 2)  # 2 bytes/fp16, 2 matrices
    N = min(8192, max(512, int(max_elems ** 0.5)))
    info(f"  Matrix size: {N}×{N} fp16 — running for {duration_s}s …")

    A = torch.randn(N, N, dtype=torch.float16, device=device)
    B = torch.randn(N, N, dtype=torch.float16, device=device)

    iterations  = 0
    t_start     = time.time()
    t_report    = t_start + 10
    throttle_logged = False

    # Queue QUEUE_DEPTH kernels before synchronizing — keeps the GPU fed
    # and avoids idle gaps from Python overhead between individual launches.
    QUEUE_DEPTH = 8
    while time.time() - t_start < duration_s:
        for _ in range(QUEUE_DEPTH):
            C = torch.matmul(A, B)
        torch.cuda.synchronize()
        iterations += QUEUE_DEPTH

        now = time.time()
        if now >= t_report:
            elapsed = now - t_start
            rate    = iterations / elapsed
            # Peek at latest monitor sample for temp
            if monitor.samples:
                s    = monitor.samples[-1]
                temp = s.get("temperature.gpu", "?")
                fan  = s.get("fan.speed", "?")
                pwr  = s.get("power.draw", "?")
                info(f"  [{elapsed:5.0f}s] {rate:.1f} iter/s | "
                     f"temp={temp}°C fan={fan}% pwr={pwr}W")
            t_report = now + 10

        # Detect thermal throttling via clock drop (sampled by monitor)
        if len(monitor.samples) >= 5 and not throttle_logged:
            recent_clocks = []
            for s in monitor.samples[-5:]:
                try:
                    recent_clocks.append(float(s.get("clocks.gr", 0)))
                except (ValueError, TypeError):
                    pass
            if recent_clocks:
                first_clocks = []
                for s in monitor.samples[:5]:
                    try:
                        first_clocks.append(float(s.get("clocks.gr", 0)))
                    except (ValueError, TypeError):
                        pass
                if first_clocks and recent_clocks:
                    drop = (sum(first_clocks)/len(first_clocks)) - \
                           (sum(recent_clocks)/len(recent_clocks))
                    if drop > 150:
                        warn(f"  Possible thermal throttle detected: clock dropped ~{drop:.0f} MHz")
                        throttle_logged = True

    del A, B
    cuda_free_memory(gpu_index, torch)
    return iterations


def stress_test_cupy(gpu_index, duration_s, cupy, monitor):
    N = 8192
    info(f"  Matrix size: {N}×{N} fp32 — running for {duration_s}s …")
    with cupy.cuda.Device(gpu_index):
        A = cupy.random.randn(N, N, dtype=cupy.float32)
        B = cupy.random.randn(N, N, dtype=cupy.float32)
        iterations = 0
        t_start    = time.time()
        t_report   = t_start + 10
        while time.time() - t_start < duration_s:
            C = cupy.matmul(A, B)
            cupy.cuda.stream.get_current_stream().synchronize()
            iterations += 1
            now = time.time()
            if now >= t_report:
                elapsed = now - t_start
                if monitor.samples:
                    s    = monitor.samples[-1]
                    temp = s.get("temperature.gpu", "?")
                    pwr  = s.get("power.draw", "?")
                    info(f"  [{elapsed:5.0f}s] {iterations/elapsed:.1f} iter/s | "
                         f"temp={temp}°C pwr={pwr}W")
                t_report = now + 10
        del A, B
        cupy.get_default_memory_pool().free_all_blocks()
    return iterations


def try_gpu_burn(gpu_index, duration_s):
    """
    Try to run gpu-burn if it's installed.
    Returns (ran: bool, output: str)
    """
    try:
        result = subprocess.run(
            ["gpu_burn", "-d", str(duration_s)],
            capture_output=True, text=True, timeout=duration_s + 30
        )
        return True, result.stdout + result.stderr
    except FileNotFoundError:
        return False, ""
    except subprocess.TimeoutExpired:
        return True, "(gpu-burn timed out)"


def run_stress_test(gpu_index, duration_s, lib_name, lib, static_info):
    monitor = GPUMonitor(gpu_index, interval=2.0)
    monitor.start()

    info(f"  Warming up for 3s before stress …")
    time.sleep(3)

    t0 = time.time()
    iterations = 0

    if lib_name == "torch":
        import torch
        iterations = stress_test_torch(gpu_index, duration_s, torch, monitor)
    elif lib_name == "cupy":
        import cupy
        iterations = stress_test_cupy(gpu_index, duration_s, cupy, monitor)
    else:
        # Try gpu-burn as fallback
        info("  No torch/cupy — attempting gpu-burn …")
        ran, out = try_gpu_burn(gpu_index, duration_s)
        if ran:
            info("  gpu-burn output:\n" + out)
        else:
            warn("  gpu-burn not found either. Install one of:")
            warn("    pip install torch")
            warn("    sudo apt install gpu-burn   (or build from source)")
            monitor.stop()
            return {"skipped": True, "monitor": {}}

    elapsed = time.time() - t0
    monitor.stop()
    summary = monitor.summary()

    result = {
        "duration_s":  round(elapsed, 1),
        "iterations":  iterations,
        "monitor":     summary,
    }

    # ── Evaluate results ────────────────────────────────────────────────────
    temp_max = summary.get("temp_c", {}).get("max", "N/A")
    fan_max  = summary.get("fan_pct", {}).get("max", "N/A")
    pwr_max  = summary.get("power_w", {}).get("max", "N/A")
    util_avg = summary.get("gpu_util_pct", {}).get("avg", "N/A")

    print()
    info(f"  Stress test complete ({elapsed:.0f}s)")
    info(f"  Peak temp     : {temp_max}°C")

    # Fan interpretation under load
    try:
        fan_f  = float(fan_max)
        temp_f = float(temp_max)
        if fan_f == 0 and temp_f < 45:
            info(f"  Peak fan      : {fan_max}%  (semi-passive — temp stayed low, fan never needed)")
        elif fan_f == 0 and temp_f >= 60:
            info(f"  Peak fan      : {fan_max}%  (WARNING: reached {temp_max}°C with no fan activity)")
        else:
            info(f"  Peak fan      : {fan_max}%")
    except (ValueError, TypeError):
        info(f"  Peak fan      : {fan_max}%")

    info(f"  Peak power    : {pwr_max}W")
    info(f"  Avg GPU util  : {util_avg}%")

    # Judgement calls
    passed = True
    try:
        if float(temp_max) >= 90:
            err(f"  GPU hit {temp_max}°C — dangerously hot, check cooling")
            result["overtemp"] = True
            passed = False
        elif float(temp_max) >= 80:
            warn(f"  GPU hit {temp_max}°C — warm but within limits; check airflow")
        else:
            ok(f"  Temperature OK ({temp_max}°C peak)")
    except (ValueError, TypeError):
        warn("  Could not parse temperature")

    # Note: nvidia-smi util% is a coarse sample — low values here are normal
    # when kernel launch overhead is high (e.g. PCIe x1 slots). The benchmark
    # phase measures actual TFLOPS accurately. Power draw is the better signal
    # for whether the card is doing real work during the stress test.
    try:
        pwr_f = float(pwr_max)
        pwr_limit = summary.get("power_w", {}).get("max", 0)
        if util_avg not in ("N/A", "0.0", "0") and float(util_avg) >= 50:
            ok(f"  GPU utilisation   : {util_avg}% avg")
        else:
            info(f"  GPU utilisation   : {util_avg}% avg (see TFLOPS in benchmark section for compute performance)")
    except (ValueError, TypeError):
        pass

    result["passed"] = passed
    return result


# ─── Full single-GPU test ─────────────────────────────────────────────────────

def test_one_gpu(gpu_index, args, lib_name, lib):
    head(f"GPU {gpu_index}")

    # ── Static info ──────────────────────────────────────────────────────────
    static = gpu_static_info(gpu_index)
    info(f"  Name         : {static['name']}")
    info(f"  VRAM         : {static['memory.total']} MiB")
    info(f"  Driver       : {static['driver_version']}")
    info(f"  VBIOS        : {static['vbios_version']}")
    pcie_gen_cur   = static['pcie.link.gen.current']
    pcie_width_cur = static['pcie.link.width.current']
    pcie_gen_max   = static['pcie.link.gen.max']
    pcie_width_max = static['pcie.link.width.max']
    pcie_cur = f"Gen{pcie_gen_cur} x{pcie_width_cur}"
    pcie_max = f"Gen{pcie_gen_max} x{pcie_width_max}"
    bw_cur   = pcie_theoretical_gbps(pcie_gen_cur, pcie_width_cur)
    bw_max   = pcie_theoretical_gbps(pcie_gen_max, pcie_width_max)
    bw_note  = f"  (~{bw_cur} GB/s theoretical)" if bw_cur else ""
    pcie_str = pcie_cur if pcie_cur == pcie_max else f"{pcie_cur}  (card max: {pcie_max})"
    info(f"  PCIe         : {pcie_str}{bw_note}")

    # Store for later use in reports
    static['_pcie_bw_cur_gbps'] = bw_cur
    static['_pcie_bw_max_gbps'] = bw_max

    try:
        if int(pcie_width_cur) < int(pcie_width_max):
            warn(f"  Slot is x{pcie_width_cur} (card supports x{pcie_width_max}) — "
                 f"typical of mining rig motherboards.")
            if bw_cur and bw_max:
                warn(f"  PCIe ceiling: {bw_cur} GB/s vs {bw_max} GB/s at full width.")
                warn(f"  Impact: slow model load times; multi-GPU tensor parallelism "
                     f"will be bottlenecked. Single-GPU inference unaffected once loaded.")
    except (ValueError, TypeError):
        pass
    info(f"  Compute cap  : {static['compute_cap']}")
    info(f"  UUID         : {static['uuid']}")
    serial = static.get("serial", "[N/A]")
    if serial and serial not in ("[N/A]", "N/A", ""):
        info(f"  Serial       : {serial}")
    else:
        info(f"  Serial       : N/A (consumer GPU — use UUID to identify card)")

    # ── Baseline snapshot ────────────────────────────────────────────────────
    head(f"GPU {gpu_index} — Baseline readings")
    live = gpu_live_sample(gpu_index)
    idle_temp = live.get('temperature.gpu', '?')
    idle_fan  = live.get('fan.speed', '?')
    info(f"  Idle temp    : {idle_temp}°C")

    # Interpret fan=0% in context of idle temperature
    try:
        fan_int  = int(idle_fan)
        temp_int = int(idle_temp)
        if fan_int == 0 and temp_int < 40:
            fan_note = "  (semi-passive mode — normal)"
        elif fan_int == 0 and temp_int >= 60:
            fan_note = "  (WARNING: hot at idle with no fan — fan may be stuck/dead)"
        elif fan_int == 0:
            fan_note = "  (fan not spinning — monitor under load)"
        else:
            fan_note = ""
    except (ValueError, TypeError):
        fan_note = ""
    info(f"  Idle fan     : {idle_fan}%{fan_note}")
    info(f"  Idle power   : {live.get('power.draw', '?')}W  (limit: {live.get('power.limit','?')}W)")
    info(f"  ECC corrected: {live.get('ecc.errors.corrected.aggregate.total','N/A')}")
    info(f"  ECC uncorrect: {live.get('ecc.errors.uncorrected.aggregate.total','N/A')}")

    ecc_unc = live.get("ecc.errors.uncorrected.aggregate.total", "0")
    if ecc_unc not in ("N/A", "[N/A]", "0", ""):
        try:
            if int(ecc_unc) > 0:
                err(f"  {int(ecc_unc)} uncorrectable ECC errors at idle — card may be faulty")
        except ValueError:
            pass

    result = {
        "gpu_index": gpu_index,
        "static":    static,
        "baseline":  live,
        "timestamp": datetime.datetime.now().isoformat(),
    }

    # ── VRAM fill test ───────────────────────────────────────────────────────
    if not args.no_memtest:
        head(f"GPU {gpu_index} — VRAM Fill & Pattern Test")
        result["memtest"] = run_vram_test(gpu_index, static, lib_name, lib)
    else:
        info("  Skipping VRAM test (--no-memtest)")

    # ── Stress test ──────────────────────────────────────────────────────────
    if not args.no_stress:
        head(f"GPU {gpu_index} — Compute Stress Test ({args.stress}s)")
        result["stress"] = run_stress_test(gpu_index, args.stress, lib_name, lib, static)
    else:
        info("  Skipping stress test (--no-stress)")

    # ── Performance benchmarks ───────────────────────────────────────────────
    if not args.no_bench:
        head(f"GPU {gpu_index} — Performance Benchmarks")
        result["benchmarks"] = run_benchmarks(gpu_index, static, lib_name, lib)
    else:
        info("  Skipping benchmarks (--no-bench)")

    # ── Final verdict ────────────────────────────────────────────────────────
    head(f"GPU {gpu_index} — Verdict")
    issues = []
    if "memtest" in result and not result["memtest"].get("skipped"):
        if not result["memtest"].get("passed"):
            issues.append("VRAM pattern errors detected")
        if result["memtest"].get("errors"):
            issues += result["memtest"]["errors"]
    if "stress" in result and not result["stress"].get("skipped"):
        if not result["stress"].get("passed"):
            issues.append("Stress test failed (overtemp or other)")
        if result["stress"].get("overtemp"):
            issues.append("Overtemperature during stress")
    if ecc_unc not in ("N/A", "[N/A]", "0", ""):
        try:
            if int(ecc_unc) > 0:
                issues.append(f"{ecc_unc} uncorrectable ECC errors")
        except ValueError:
            pass
    if "benchmarks" in result and result["benchmarks"].get("bandwidth_fail"):
        issues.append("VRAM bandwidth very low (<50% of theoretical)")

    result["issues"] = issues
    result["overall_pass"] = len(issues) == 0

    if result["overall_pass"]:
        ok(f"  GPU {gpu_index} ({static['name']}) — ALL CHECKS PASSED")
    else:
        err(f"  GPU {gpu_index} ({static['name']}) — ISSUES FOUND:")
        for issue in issues:
            err(f"    • {issue}")

    return result


# ─── Performance benchmarks ──────────────────────────────────────────────────

# Reference specs for common second-hand NVIDIA cards.
# Values: (theoretical_bandwidth_GBps, fp32_tflops, fp16_tflops, tdp_w)
# Sources: official NVIDIA product pages.
KNOWN_SPECS = {
    # 900 series
    "GeForce GTX 950":          (105,   1.6,   None, 90),
    "GeForce GTX 960":          (112,   2.4,   None, 120),
    "GeForce GTX 970":          (196,   3.5,   None, 145),
    "GeForce GTX 980":          (224,   4.6,   None, 165),
    "GeForce GTX 980 Ti":       (336,   5.6,   None, 250),
    "GeForce GTX 970M":         (80,    2.4,   None, 75),
    "GeForce GTX 980M":         (160,   4.0,   None, 100),
    # 1000 series
    "GeForce GTX 1050":         (112,   1.8,   None, 75),
    "GeForce GTX 1050 Ti":      (112,   2.1,   None, 75),
    "GeForce GTX 1060":         (192,   4.4,   None, 120),
    "GeForce GTX 1070":         (256,   6.5,   None, 150),
    "GeForce GTX 1070 Ti":      (256,   8.2,   None, 180),
    "GeForce GTX 1080":         (320,   8.9,   None, 180),
    "GeForce GTX 1080 Ti":      (484,   11.3,  None, 250),
    "GeForce GTX 1660":         (192,   5.0,   None, 120),
    "GeForce GTX 1660 Ti":      (288,   5.4,   None, 120),
    "GeForce GTX 1660 SUPER":   (336,   5.0,   None, 125),
    # 2000 series
    "GeForce RTX 2060":         (336,   6.5,   13.0, 160),
    "GeForce RTX 2060 SUPER":   (448,   7.2,   14.4, 175),
    "GeForce RTX 2070":         (448,   7.5,   14.9, 175),
    "GeForce RTX 2070 SUPER":   (448,   9.1,   18.1, 215),
    "GeForce RTX 2080":         (448,   10.1,  20.2, 215),
    "GeForce RTX 2080 SUPER":   (496,   11.2,  22.3, 250),
    "GeForce RTX 2080 Ti":      (616,   13.4,  26.9, 250),
    # 3000 series
    "GeForce RTX 3060":         (360,   12.7,  25.3, 170),
    "GeForce RTX 3060 Ti":      (448,   16.2,  32.3, 200),
    "GeForce RTX 3070":         (448,   20.4,  40.7, 220),
    "GeForce RTX 3070 Ti":      (608,   21.7,  43.5, 290),
    "GeForce RTX 3080":         (760,   29.8,  59.5, 320),
    "GeForce RTX 3080 Ti":      (912,   34.1,  68.3, 350),
    "GeForce RTX 3090":         (936,   35.6,  71.2, 350),
    "GeForce RTX 3090 Ti":      (1008,  40.0,  80.0, 450),
    # 4000 series
    "GeForce RTX 4060":         (272,   15.1,  30.1, 115),
    "GeForce RTX 4060 Ti":      (288,   22.1,  44.2, 165),
    "GeForce RTX 4070":         (504,   29.1,  58.2, 200),
    "GeForce RTX 4070 SUPER":   (504,   35.5,  71.0, 220),
    "GeForce RTX 4070 Ti":      (504,   40.1,  80.2, 285),
    "GeForce RTX 4070 Ti SUPER":(672,   40.1,  80.2, 285),
    "GeForce RTX 4080":         (736,   48.7,  97.5, 320),
    "GeForce RTX 4090":         (1008,  82.6,  165.2,450),
}

def lookup_specs(gpu_name):
    """Match GPU name to known specs (partial match, longest wins)."""
    best_match = None
    best_len   = 0
    for key, specs in KNOWN_SPECS.items():
        if key.lower() in gpu_name.lower() and len(key) > best_len:
            best_match = specs
            best_len   = len(key)
    return best_match   # (bw_GBps, fp32_tflops, fp16_tflops, tdp_w) or None


def benchmark_vram_bandwidth_torch(gpu_index, vram_mib, torch):
    """
    Measure effective VRAM read bandwidth using a large elementwise copy
    timed with CUDA events (GPU-side timing, not wall-clock).

    We do:  dst = src   (one read + one write per element → bandwidth = 2× data size / time)
    Several warmup passes then average over multiple measured passes.
    """
    device  = torch.device(f"cuda:{gpu_index}")
    torch.cuda.set_device(device)

    # Size from actually-free memory (not total VRAM) so we don't OOM
    # after a fill test that may have left PyTorch's allocator fragmented.
    # Use 35% of free MiB, need two buffers (src + dst), cap at 4 GiB.
    free_mib    = cuda_free_mib(gpu_index, torch)
    target_mib  = min(int(free_mib * 0.35), 4096)
    target_mib  = max(target_mib, 64)   # always at least 64 MiB for a meaningful result
    n_floats    = (target_mib * 1024 * 1024) // 4
    bytes_moved = n_floats * 4 * 2   # read src + write dst

    src = torch.ones(n_floats, dtype=torch.float32, device=device)
    dst = torch.empty_like(src)

    # Warmup
    for _ in range(3):
        dst.copy_(src)
    torch.cuda.synchronize()

    # Timed passes
    results_GBps = []
    for _ in range(5):
        t0 = torch.cuda.Event(enable_timing=True)
        t1 = torch.cuda.Event(enable_timing=True)
        t0.record()
        dst.copy_(src)
        t1.record()
        torch.cuda.synchronize()
        ms = t0.elapsed_time(t1)
        results_GBps.append(bytes_moved / (ms / 1000) / 1e9)

    del src, dst
    cuda_free_memory(gpu_index, torch)

    avg = sum(results_GBps) / len(results_GBps)
    peak = max(results_GBps)
    return round(avg, 1), round(peak, 1)


def benchmark_compute_tflops_torch(gpu_index, torch):
    """
    Measure achieved FP32 and FP16 TFLOPS using square matrix multiply.
    FLOPs for C = A @ B  where A,B are N×N:  2*N^3 floating point ops.
    """
    device = torch.device(f"cuda:{gpu_index}")
    torch.cuda.set_device(device)

    # Pick matrix size N so that two N×N matrices fit in ≤40% of free VRAM.
    # float32 = 4 bytes, float16 = 2 bytes; two matrices needed (A and B).
    # free_mib * 0.4 / 2 matrices / bytes_per_element = max N²
    results = {}
    for dtype, label in [(torch.float32, "fp32"), (torch.float16, "fp16")]:
        bytes_per_elem = 4 if dtype == torch.float32 else 2
        free_mib = cuda_free_mib(gpu_index, torch)
        max_elems = int(free_mib * 0.4 * 1024 * 1024 / bytes_per_elem / 2)
        N = min(4096, int(max_elems ** 0.5))
        N = max(N, 512)   # minimum meaningful size
        flops = 2 * N ** 3

        A = torch.randn(N, N, dtype=dtype, device=device)
        B = torch.randn(N, N, dtype=dtype, device=device)

        # Warmup
        for _ in range(3):
            C = torch.matmul(A, B)
        torch.cuda.synchronize()

        # Timed passes
        tflops_list = []
        for _ in range(5):
            t0 = torch.cuda.Event(enable_timing=True)
            t1 = torch.cuda.Event(enable_timing=True)
            t0.record()
            C = torch.matmul(A, B)
            t1.record()
            torch.cuda.synchronize()
            ms = t0.elapsed_time(t1)
            tflops_list.append(flops / (ms / 1000) / 1e12)

        del A, B, C
        cuda_free_memory(gpu_index, torch)

        results[label] = {
            "avg":  round(sum(tflops_list) / len(tflops_list), 2),
            "peak": round(max(tflops_list), 2),
        }

    return results


def benchmark_pcie_bandwidth_torch(gpu_index, torch):
    """
    Measure host↔device (CPU↔GPU) PCIe transfer bandwidth.
    Uses pinned (page-locked) host memory for best-case throughput.
    """
    device = torch.device(f"cuda:{gpu_index}")
    torch.cuda.set_device(device)

    size_mib   = 512
    n_floats   = (size_mib * 1024 * 1024) // 4
    data_bytes = n_floats * 4

    host_tensor = torch.ones(n_floats, dtype=torch.float32).pin_memory()
    gpu_tensor  = torch.empty(n_floats, dtype=torch.float32, device=device)

    def timed_transfer(src, dst):
        t0 = torch.cuda.Event(enable_timing=True)
        t1 = torch.cuda.Event(enable_timing=True)
        # For H2D timing we use wall-clock since CUDA events are GPU-side
        import time
        torch.cuda.synchronize()
        wall = time.perf_counter()
        dst.copy_(src)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - wall
        return data_bytes / elapsed / 1e9   # GB/s

    # Warmup
    for _ in range(2):
        gpu_tensor.copy_(host_tensor)
        host_tensor.copy_(gpu_tensor)
    torch.cuda.synchronize()

    h2d = [timed_transfer(host_tensor, gpu_tensor) for _ in range(4)]
    d2h = [timed_transfer(gpu_tensor, host_tensor) for _ in range(4)]

    del host_tensor, gpu_tensor
    torch.cuda.empty_cache()

    return {
        "h2d_GBps": round(sum(h2d) / len(h2d), 2),
        "d2h_GBps": round(sum(d2h) / len(d2h), 2),
    }


def pcie_theoretical_gbps(gen, width):
    """
    Return theoretical PCIe one-directional bandwidth in GB/s.
    Gen1: 2.5 GT/s, Gen2: 5 GT/s, Gen3: 8 GT/s (with 128b/130b encoding),
    Gen4: 16 GT/s, Gen5: 32 GT/s.
    """
    # GB/s per lane (approximate, after encoding overhead)
    gbps_per_lane = {1: 0.25, 2: 0.5, 3: 0.985, 4: 1.97, 5: 3.94}
    try:
        return round(gbps_per_lane.get(int(gen), 0) * int(width), 2)
    except (ValueError, TypeError):
        return None


def get_clock_limits(gpu_index):
    """Query max (boost) clocks from nvidia-smi."""
    try:
        rows = smi("clocks.max.gr", "clocks.max.mem", gpu_index=gpu_index)
        return {
            "max_graphics_mhz": rows[0].get("clocks.max.gr", "N/A"),
            "max_memory_mhz":   rows[0].get("clocks.max.mem", "N/A"),
        }
    except Exception:
        return {"max_graphics_mhz": "N/A", "max_memory_mhz": "N/A"}


def run_benchmarks(gpu_index, static_info, lib_name, lib):
    """Run all performance benchmarks and return a result dict."""
    result = {}
    vram_mib  = static_info["memory.total"]
    gpu_name  = static_info["name"]

    # ── Max clocks from nvidia-smi ───────────────────────────────────────────
    clocks = get_clock_limits(gpu_index)
    result["clocks"] = clocks
    info(f"  Max graphics clock : {clocks['max_graphics_mhz']} MHz")
    info(f"  Max memory clock   : {clocks['max_memory_mhz']} MHz")

    if lib_name != "torch":
        warn("  Skipping bandwidth/TFLOPS benchmarks (torch not available)")
        warn("  Install with:  pip install torch")
        result["skipped"] = True
        return result

    # ── VRAM bandwidth ───────────────────────────────────────────────────────
    info(f"  Measuring VRAM bandwidth …")
    bw_avg, bw_peak = benchmark_vram_bandwidth_torch(gpu_index, vram_mib, lib)
    result["vram_bandwidth"] = {"avg_GBps": bw_avg, "peak_GBps": bw_peak}
    info(f"  VRAM bandwidth     : {bw_avg} GB/s avg  /  {bw_peak} GB/s peak")

    # ── Compute TFLOPS ───────────────────────────────────────────────────────
    info(f"  Measuring compute throughput (FP32 + FP16) …")
    tflops = benchmark_compute_tflops_torch(gpu_index, lib)
    result["compute"] = tflops
    info(f"  FP32 TFLOPS        : {tflops['fp32']['avg']} avg  /  {tflops['fp32']['peak']} peak")
    info(f"  FP16 TFLOPS        : {tflops['fp16']['avg']} avg  /  {tflops['fp16']['peak']} peak")

    # ── PCIe bandwidth ───────────────────────────────────────────────────────
    info(f"  Measuring PCIe (CPU↔GPU) bandwidth …")
    pcie = benchmark_pcie_bandwidth_torch(gpu_index, lib)
    result["pcie"] = pcie
    info(f"  PCIe H→D           : {pcie['h2d_GBps']} GB/s")
    info(f"  PCIe D→H           : {pcie['d2h_GBps']} GB/s")

    # ── Compare against known reference specs ────────────────────────────────
    ref = lookup_specs(gpu_name)
    if ref:
        ref_bw, ref_fp32, ref_fp16, ref_tdp = ref
        result["reference"] = {
            "theoretical_bandwidth_GBps": ref_bw,
            "fp32_tflops":                ref_fp32,
            "fp16_tflops":                ref_fp16,
            "tdp_w":                      ref_tdp,
        }
        print()
        info(f"  Reference specs for {gpu_name}:")
        info(f"    Theoretical VRAM BW : {ref_bw} GB/s")
        info(f"    Spec FP32 TFLOPS    : {ref_fp32}")
        if ref_fp16:
            info(f"    Spec FP16 TFLOPS    : {ref_fp16}")

        # Efficiency checks (achieved vs theoretical)
        bw_eff = round(bw_peak / ref_bw * 100, 1)
        fp32_eff = round(tflops["fp32"]["peak"] / ref_fp32 * 100, 1)
        result["efficiency"] = {"vram_bw_pct": bw_eff, "fp32_pct": fp32_eff}

        # Bandwidth: expect >70 % of theoretical (accounts for overhead)
        if bw_eff >= 70:
            ok(f"  VRAM bandwidth efficiency : {bw_eff}%  (≥70% of theoretical)")
        elif bw_eff >= 50:
            warn(f"  VRAM bandwidth efficiency : {bw_eff}%  (low, expected ≥70%)")
        else:
            err(f"  VRAM bandwidth efficiency : {bw_eff}%  (very low — possible defect)")
            result["bandwidth_fail"] = True

        # Compute: matmul won't hit 100% theoretical, but should be >40%
        if fp32_eff >= 40:
            ok(f"  FP32 compute efficiency   : {fp32_eff}%  (of spec TFLOPS)")
        else:
            warn(f"  FP32 compute efficiency   : {fp32_eff}%  (below expected ≥40%)")
    else:
        warn(f"  No reference spec found for '{gpu_name}' — skipping efficiency check")

    return result


# ─── Report writers ──────────────────────────────────────────────────────────

def write_text_report(results, path, ts, host=None):
    """Write a human-readable .txt report for one test run."""
    lines = []
    sep   = "=" * 62

    lines.append(sep)
    lines.append("  NVIDIA GPU Onboarding Report")
    lines.append(f"  Run date/time : {ts}")
    lines.append(sep)

    if host:
        lines.append("")
        lines.append("  TEST MACHINE")
        lines.append("  " + "-" * 58)
        lines.append(f"  Hostname      : {host.get('hostname','N/A')}")
        lines.append(f"  OS            : {host.get('os','N/A')}")
        lines.append(f"  Kernel        : {host.get('kernel','N/A')}")
        lines.append(f"  CPU           : {host.get('cpu_model','N/A')}")
        lines.append(f"  Cores         : {host.get('cpu_sockets','?')} socket(s) × "
                     f"{host.get('cpu_cores','?')} cores × "
                     f"{host.get('cpu_threads','?')} threads")
        lines.append(f"  CPU max MHz   : {host.get('cpu_mhz_max','N/A')}")
        lines.append(f"  RAM           : {host.get('ram_total','N/A')}")
        lines.append(f"  NVIDIA driver : {host.get('nvidia_driver','N/A')}")

    for r in results:
        s = r["static"]
        lines.append("")
        lines.append(f"  GPU {r['gpu_index']} — {s['name']}")
        lines.append("  " + "-" * 58)
        lines.append(f"  VRAM            : {s['memory.total']} MiB")
        lines.append(f"  Driver          : {s['driver_version']}")
        lines.append(f"  VBIOS           : {s['vbios_version']}")
        lines.append(f"  UUID            : {s['uuid']}")
        serial = s.get("serial", "")
        lines.append(f"  Serial          : {serial if serial and serial not in ('[N/A]','N/A','') else 'N/A (consumer GPU)'}")
        pcie_cur  = f"Gen{s['pcie.link.gen.current']} x{s['pcie.link.width.current']}"
        pcie_max  = f"Gen{s['pcie.link.gen.max']} x{s['pcie.link.width.max']}"
        bw_cur    = s.get('_pcie_bw_cur_gbps')
        bw_max    = s.get('_pcie_bw_max_gbps')
        bw_suffix = f"  (~{bw_cur} GB/s)" if bw_cur else ""
        lines.append(f"  PCIe (running)  : {pcie_cur}{bw_suffix}")
        if pcie_cur != pcie_max:
            lines.append(f"  PCIe (card max) : {pcie_max}  (~{bw_max} GB/s if in full-width slot)")
            lines.append(f"  NOTE: Narrow slot typical of mining rig boards.")
            lines.append(f"        Model load times and multi-GPU throughput will be "
                         f"limited by {bw_cur} GB/s PCIe ceiling.")
            lines.append(f"        Single-GPU inference is unaffected once the model "
                         f"is resident in VRAM.")
        lines.append(f"  Compute cap     : {s['compute_cap']}")

        b = r.get("baseline", {})
        lines.append(f"  Idle temp       : {b.get('temperature.gpu','?')} °C")
        lines.append(f"  Idle fan        : {b.get('fan.speed','?')} %")
        lines.append(f"  Idle power      : {b.get('power.draw','?')} W "
                     f"(limit {b.get('power.limit','?')} W)")
        lines.append(f"  ECC corrected   : {b.get('ecc.errors.corrected.aggregate.total','N/A')}")
        lines.append(f"  ECC uncorrected : {b.get('ecc.errors.uncorrected.aggregate.total','N/A')}")

        mem = r.get("memtest", {})
        if mem.get("skipped"):
            lines.append("  VRAM test       : SKIPPED")
        elif mem:
            status = "PASS" if mem.get("passed") else "FAIL"
            lines.append(f"  VRAM test       : {status}  "
                         f"({mem.get('filled_mib','?')}/{mem.get('total_mib','?')} MiB tested)")
            for e in mem.get("errors", []):
                lines.append(f"    ERROR: {e}")

        stress = r.get("stress", {})
        if stress.get("skipped"):
            lines.append("  Stress test     : SKIPPED")
        elif stress:
            m   = stress.get("monitor", {})
            def fmt(d): return f"min={d.get('min','?')} avg={d.get('avg','?')} max={d.get('max','?')}"
            lines.append(f"  Stress test     : {'PASS' if stress.get('passed') else 'FAIL'}  "
                         f"({stress.get('duration_s','?')}s)")
            lines.append(f"  Temp (°C)       : {fmt(m.get('temp_c', {}))}")
            lines.append(f"  Fan (%)         : {fmt(m.get('fan_pct', {}))}")
            lines.append(f"  Power (W)       : {fmt(m.get('power_w', {}))}")
            lines.append(f"  GPU util (%)    : {fmt(m.get('gpu_util_pct', {}))}")
            lines.append(f"  Clock MHz       : {fmt(m.get('graphics_mhz', {}))}")

        bench = r.get("benchmarks", {})
        if bench.get("skipped"):
            lines.append("  Benchmarks      : SKIPPED")
        elif bench and not bench.get("skipped"):
            cl  = bench.get("clocks", {})
            bw  = bench.get("vram_bandwidth", {})
            fp  = bench.get("compute", {})
            pc  = bench.get("pcie", {})
            ref = bench.get("reference", {})
            eff = bench.get("efficiency", {})
            lines.append(f"  Max gfx clock   : {cl.get('max_graphics_mhz','N/A')} MHz")
            lines.append(f"  Max mem clock   : {cl.get('max_memory_mhz','N/A')} MHz")
            if bw:
                lines.append(f"  VRAM bandwidth  : {bw.get('avg_GBps','?')} GB/s avg  "
                             f"/ {bw.get('peak_GBps','?')} GB/s peak")
            if fp:
                lines.append(f"  FP32 TFLOPS     : {fp.get('fp32',{}).get('avg','?')} avg  "
                             f"/ {fp.get('fp32',{}).get('peak','?')} peak")
                lines.append(f"  FP16 TFLOPS     : {fp.get('fp16',{}).get('avg','?')} avg  "
                             f"/ {fp.get('fp16',{}).get('peak','?')} peak")
            if pc:
                lines.append(f"  PCIe H→D        : {pc.get('h2d_GBps','?')} GB/s")
                lines.append(f"  PCIe D→H        : {pc.get('d2h_GBps','?')} GB/s")
            if ref:
                lines.append(f"  Ref BW (spec)   : {ref.get('theoretical_bandwidth_GBps','?')} GB/s  "
                             f"→ achieved {eff.get('vram_bw_pct','?')}%")
                lines.append(f"  Ref FP32 (spec) : {ref.get('fp32_tflops','?')} TFLOPS  "
                             f"→ achieved {eff.get('fp32_pct','?')}%")
                lines.append(f"  Ref TDP (spec)  : {ref.get('tdp_w','?')} W")

        verdict = "PASS" if r["overall_pass"] else "FAIL"
        lines.append(f"  OVERALL         : {verdict}")
        if r.get("issues"):
            for issue in r["issues"]:
                lines.append(f"    ! {issue}")

    lines.append("")
    lines.append(sep)

    Path(path).write_text("\n".join(lines) + "\n")


CSV_HEADERS = [
    # Run identity + host machine
    "timestamp", "hostname", "os", "kernel", "cpu", "ram_gib",
    # Card identity
    "gpu_name", "vram_mib", "uuid", "serial",
    "driver", "vbios", "compute_cap",
    # PCIe slot
    "pcie_running", "pcie_bw_gbps", "pcie_card_max",
    # Idle baseline
    "idle_temp_c", "idle_fan_pct", "idle_power_w", "power_limit_w",
    "ecc_corrected", "ecc_uncorrected",
    # VRAM fill test
    "memtest", "vram_tested_mib",
    # Stress test — result, duration, then min/avg/max for each metric
    "stress_result", "stress_duration_s",
    "peak_temp_c", "stress_avg_temp_c", "stress_min_temp_c",
    "peak_fan_pct", "stress_avg_fan_pct", "stress_min_fan_pct",
    "peak_power_w", "stress_avg_power_w", "stress_min_power_w",
    "stress_peak_util_pct", "stress_avg_util_pct",
    "stress_peak_clock_mhz", "stress_avg_clock_mhz",
    # Benchmarks
    "max_graphics_mhz", "max_memory_mhz",
    "vram_bw_avg_gbps", "vram_bw_peak_gbps", "vram_bw_eff_pct",
    "fp32_avg_tflops", "fp32_peak_tflops",
    "fp16_avg_tflops", "fp16_peak_tflops",
    "pcie_h2d_gbps", "pcie_d2h_gbps",
    "ref_bw_gbps", "ref_fp32_tflops", "ref_tdp_w",
    # Verdict
    "overall", "issues",
]


def migrate_csv_if_needed(csv_path):
    """
    If the CSV exists with an older schema (missing columns), rewrite it in
    place with the current CSV_HEADERS, filling new columns with empty strings.
    This runs at most once per schema change and is a no-op once up-to-date.
    """
    import csv as _csv
    path = Path(csv_path)
    if not path.exists():
        return
    with open(path, newline="") as f:
        reader = _csv.DictReader(f)
        old_headers = list(reader.fieldnames or [])
        rows = list(reader)
    if old_headers == CSV_HEADERS:
        return                          # already current schema, nothing to do
    with open(path, "w", newline="") as f:
        writer = _csv.DictWriter(f, fieldnames=CSV_HEADERS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            for col in CSV_HEADERS:    # fill any new columns with empty string
                row.setdefault(col, "")
            writer.writerow(row)


def append_to_csv(results, csv_path, ts, host):
    """
    Append one row per GPU to the cumulative CSV.
    Migrates an existing file to the current schema before appending.
    Easily opened in Excel / LibreOffice Calc / pandas.
    """
    import csv
    migrate_csv_if_needed(csv_path)
    write_header = not Path(csv_path).exists()

    with open(csv_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_HEADERS)
        if write_header:
            writer.writeheader()

        for r in results:
            s      = r["static"]
            b      = r.get("baseline", {})
            mem    = r.get("memtest", {})
            stress = r.get("stress", {})
            bench  = r.get("benchmarks", {})
            mon    = stress.get("monitor", {})
            clk    = bench.get("clocks", {})
            bw     = bench.get("vram_bandwidth", {})
            fp     = bench.get("compute", {})
            pc     = bench.get("pcie", {})
            ref    = bench.get("reference", {})
            eff    = bench.get("efficiency", {})

            def m(d, k): return d.get(k, "")

            writer.writerow({
                # Run identity + host
                "timestamp":              ts,
                "hostname":               host.get("hostname", ""),
                "os":                     host.get("os", ""),
                "kernel":                 host.get("kernel", ""),
                "cpu":                    host.get("cpu_model", ""),
                "ram_gib":                host.get("ram_total", ""),
                # Card identity
                "gpu_name":               s["name"],
                "vram_mib":               s["memory.total"],
                "uuid":                   s["uuid"],
                "serial":                 s.get("serial", ""),
                "driver":                 s["driver_version"],
                "vbios":                  s["vbios_version"],
                "compute_cap":            s["compute_cap"],
                # PCIe
                "pcie_running":           f"Gen{s['pcie.link.gen.current']} x{s['pcie.link.width.current']}",
                "pcie_bw_gbps":           s.get("_pcie_bw_cur_gbps", ""),
                "pcie_card_max":          f"Gen{s['pcie.link.gen.max']} x{s['pcie.link.width.max']}",
                # Idle baseline
                "idle_temp_c":            m(b, "temperature.gpu"),
                "idle_fan_pct":           m(b, "fan.speed"),
                "idle_power_w":           m(b, "power.draw"),
                "power_limit_w":          m(b, "power.limit"),
                "ecc_corrected":          m(b, "ecc.errors.corrected.aggregate.total"),
                "ecc_uncorrected":        m(b, "ecc.errors.uncorrected.aggregate.total"),
                # VRAM test
                "memtest":                ("SKIP" if mem.get("skipped") else
                                           "PASS" if mem.get("passed") else "FAIL"),
                "vram_tested_mib":        mem.get("filled_mib", ""),
                # Stress test
                "stress_result":          ("SKIP" if stress.get("skipped") else
                                           "PASS" if stress.get("passed") else "FAIL"),
                "stress_duration_s":      stress.get("duration_s", ""),
                "peak_temp_c":            m(mon.get("temp_c", {}), "max"),
                "stress_avg_temp_c":      m(mon.get("temp_c", {}), "avg"),
                "stress_min_temp_c":      m(mon.get("temp_c", {}), "min"),
                "peak_fan_pct":           m(mon.get("fan_pct", {}), "max"),
                "stress_avg_fan_pct":     m(mon.get("fan_pct", {}), "avg"),
                "stress_min_fan_pct":     m(mon.get("fan_pct", {}), "min"),
                "peak_power_w":           m(mon.get("power_w", {}), "max"),
                "stress_avg_power_w":     m(mon.get("power_w", {}), "avg"),
                "stress_min_power_w":     m(mon.get("power_w", {}), "min"),
                "stress_peak_util_pct":   m(mon.get("gpu_util_pct", {}), "max"),
                "stress_avg_util_pct":    m(mon.get("gpu_util_pct", {}), "avg"),
                "stress_peak_clock_mhz":  m(mon.get("graphics_mhz", {}), "max"),
                "stress_avg_clock_mhz":   m(mon.get("graphics_mhz", {}), "avg"),
                # Benchmarks
                "max_graphics_mhz":       m(clk, "max_graphics_mhz"),
                "max_memory_mhz":         m(clk, "max_memory_mhz"),
                "vram_bw_avg_gbps":       m(bw, "avg_GBps"),
                "vram_bw_peak_gbps":      m(bw, "peak_GBps"),
                "vram_bw_eff_pct":        m(eff, "vram_bw_pct"),
                "fp32_avg_tflops":        m(fp.get("fp32", {}), "avg"),
                "fp32_peak_tflops":       m(fp.get("fp32", {}), "peak"),
                "fp16_avg_tflops":        m(fp.get("fp16", {}), "avg"),
                "fp16_peak_tflops":       m(fp.get("fp16", {}), "peak"),
                "pcie_h2d_gbps":          m(pc, "h2d_GBps"),
                "pcie_d2h_gbps":          m(pc, "d2h_GBps"),
                "ref_bw_gbps":            m(ref, "theoretical_bandwidth_GBps"),
                "ref_fp32_tflops":        m(ref, "fp32_tflops"),
                "ref_tdp_w":              m(ref, "tdp_w"),
                # Verdict
                "overall":                "PASS" if r["overall_pass"] else "FAIL",
                "issues":                 "; ".join(r.get("issues", [])),
            })


# ─── Entry point ─────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="NVIDIA GPU onboarding & stress test script"
    )
    p.add_argument("--gpu",       type=int, default=None,
                   help="Index of a single GPU to test (default: all)")
    p.add_argument("--stress",    type=int, default=60,
                   help="Stress test duration in seconds (default: 60)")
    p.add_argument("--no-stress", action="store_true",
                   help="Skip the compute stress test")
    p.add_argument("--no-memtest",action="store_true",
                   help="Skip the VRAM fill/pattern test")
    p.add_argument("--no-bench",  action="store_true",
                   help="Skip performance benchmarks (bandwidth, TFLOPS, PCIe)")
    p.add_argument("--report",    action="store_true",
                   help="Save a JSON + text report for this run (gpu_report_<ts>.json/.txt)")
    return p.parse_args()


def main():
    args = parse_args()

    print(f"\n{BOLD}{'='*60}")
    print("  NVIDIA GPU Onboarding & Validation Script")
    print(f"  {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*60}{RESET}")

    # ── Sanity checks ────────────────────────────────────────────────────────
    check_nvidia_smi()

    # ── Host machine info ────────────────────────────────────────────────────
    host = collect_host_info()
    head("Test Machine")
    info(f"  Hostname  : {host['hostname']}")
    info(f"  OS        : {host['os']}")
    info(f"  Kernel    : {host['kernel']}")
    info(f"  CPU       : {host['cpu_model']}")
    info(f"  Cores     : {host['cpu_sockets']} socket(s) × {host['cpu_cores']} cores × {host['cpu_threads']} threads")
    info(f"  CPU MHz   : {host['cpu_mhz_max']}")
    info(f"  RAM       : {host['ram_total']}")
    info(f"  Driver    : {host['nvidia_driver']}")

    gpus = list_gpus()
    if not gpus:
        err("No GPUs found by nvidia-smi.")
        sys.exit(1)
    info(f"Found {len(gpus)} GPU(s): {gpus}")

    if args.gpu is not None:
        if args.gpu not in gpus:
            err(f"GPU index {args.gpu} not found. Available: {gpus}")
            sys.exit(1)
        gpus = [args.gpu]

    # ── Detect CUDA library once ─────────────────────────────────────────────
    lib_name, lib = detect_cuda_lib()
    if lib_name:
        ok(f"Using '{lib_name}' for CUDA operations")
    else:
        warn("No CUDA Python library found (torch / cupy).")
        warn("VRAM fill test and Python-based stress test will be skipped.")
        warn("Install with:  pip install torch   or   pip install cupy-cuda12x")

    # ── Run tests ────────────────────────────────────────────────────────────
    all_results = []
    for idx in gpus:
        r = test_one_gpu(idx, args, lib_name, lib)
        all_results.append(r)

    # ── Summary table ─────────────────────────────────────────────────────────
    head("SUMMARY")
    print(f"  {'GPU':<6} {'Name':<32} {'VRAM':>8}  {'Result'}")
    print(f"  {'─'*6} {'─'*32} {'─'*8}  {'─'*6}")
    for r in all_results:
        s    = r["static"]
        name = s["name"][:32]
        vram = f"{s['memory.total']} MiB"
        verdict = f"{GREEN}PASS{RESET}" if r["overall_pass"] else f"{RED}FAIL{RESET}"
        print(f"  {r['gpu_index']:<6} {name:<32} {vram:>8}  {verdict}")

    # ── Save results ──────────────────────────────────────────────────────────
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

    # Cumulative CSV — always written; one row per GPU per run
    csv_path = Path("gpu_onboard_log.csv")
    append_to_csv(all_results, csv_path, ts, host)
    ok(f"Cumulative CSV : {csv_path}")

    # JSON + text reports — only when explicitly requested with --report
    if args.report:
        json_path = f"gpu_report_{ts}.json"
        with open(json_path, "w") as f:
            json.dump({"host": host, "gpus": all_results}, f, indent=2, default=str)
        ok(f"JSON report   : {json_path}")

        txt_path = f"gpu_report_{ts}.txt"
        write_text_report(all_results, txt_path, ts, host)
        ok(f"Text report   : {txt_path}")

    # Exit code: 0 if all passed, 1 if any failed
    all_pass = all(r["overall_pass"] for r in all_results)
    sys.exit(0 if all_pass else 1)


if __name__ == "__main__":
    main()
