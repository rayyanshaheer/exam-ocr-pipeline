"""Auto-detect host CPU/RAM/GPU resources and translate user sliders/presets
into safe, OOM-resistant worker counts and Ollama VLM settings.
"""

from __future__ import annotations

import os
import platform
import subprocess
from dataclasses import asdict, dataclass
from typing import Dict, Optional

import psutil


@dataclass
class HardwareInfo:
    cpu_cores: int
    total_ram_gb: float
    available_ram_gb: float
    gpu_name: Optional[str] = None
    vram_total_mb: int = 0
    vram_free_mb: int = 0
    backend: str = "cpu"  # "cuda" | "mps" | "cpu"

    def to_dict(self) -> Dict:
        return asdict(self)

    def summary_line(self) -> str:
        gpu_part = (
            f"{self.gpu_name} ({self.vram_total_mb / 1024:.1f} GB VRAM, {self.vram_free_mb / 1024:.1f} GB free)"
            if self.gpu_name
            else ("Apple Silicon (MPS)" if self.backend == "mps" else "CPU-only (no NVIDIA GPU detected)")
        )
        return (
            f"CPU: {self.cpu_cores} threads | "
            f"RAM: {self.available_ram_gb:.1f} / {self.total_ram_gb:.1f} GB free | "
            f"Accelerator: {gpu_part}"
        )


@dataclass
class RunPlan:
    clean_workers: int
    tess_workers: int
    paddle_workers: int
    p2t_workers: int
    ollama_threads: int
    use_gpu: bool
    vlm_model: str
    vlm_max_dim: int
    vlm_num_ctx: int
    vlm_num_gpu: int  # -1 = auto all layers on GPU, 0 = CPU-only

    def to_dict(self) -> Dict:
        return asdict(self)


def _probe_nvidia_smi() -> Optional[tuple[str, int, int]]:
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.free",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return None
        first = proc.stdout.strip().splitlines()[0]
        parts = [p.strip() for p in first.split(",")]
        if len(parts) < 3:
            return None
        return parts[0], int(float(parts[1])), int(float(parts[2]))
    except (FileNotFoundError, ValueError, subprocess.TimeoutExpired):
        return None


def _is_apple_silicon() -> bool:
    return platform.system() == "Darwin" and platform.machine().lower() in ("arm64", "aarch64")


def detect_hardware() -> HardwareInfo:
    """Probe CPU, RAM, and GPU accelerator safely without crashing on CPU-only PCs."""
    cores = max(1, os.cpu_count() or 4)
    vm = psutil.virtual_memory()
    total_gb = vm.total / (1024**3)
    avail_gb = vm.available / (1024**3)

    nv = _probe_nvidia_smi()
    if nv is not None:
        name, vtotal, vfree = nv
        return HardwareInfo(
            cpu_cores=cores,
            total_ram_gb=round(total_gb, 1),
            available_ram_gb=round(avail_gb, 1),
            gpu_name=name,
            vram_total_mb=vtotal,
            vram_free_mb=vfree,
            backend="cuda",
        )

    if _is_apple_silicon():
        return HardwareInfo(
            cpu_cores=cores,
            total_ram_gb=round(total_gb, 1),
            available_ram_gb=round(avail_gb, 1),
            gpu_name="Apple Silicon (Metal)",
            backend="mps",
        )

    return HardwareInfo(
        cpu_cores=cores,
        total_ram_gb=round(total_gb, 1),
        available_ram_gb=round(avail_gb, 1),
        backend="cpu",
    )


def preset_values(hw: HardwareInfo, preset: str) -> tuple[int, float, int]:
    """Return (cpu_cores, ram_limit_gb, gpu_percent) for Eco / Balanced / Full Power."""
    key = preset.strip().lower()
    has_gpu = hw.backend in ("cuda", "mps")
    if key == "eco":
        cpu = max(1, int(round(hw.cpu_cores * 0.40)))
        ram = round(max(4.0, hw.available_ram_gb * 0.35), 1)
        gpu = 50 if has_gpu else 0
    elif key in ("full", "full power", "turbo"):
        cpu = max(1, hw.cpu_cores - 1 if hw.cpu_cores > 2 else hw.cpu_cores)
        ram = round(max(4.0, hw.available_ram_gb * 0.80), 1)
        gpu = 100 if has_gpu else 0
    else:  # balanced
        cpu = max(1, int(round(hw.cpu_cores * 0.70)))
        ram = round(max(4.0, hw.available_ram_gb * 0.60), 1)
        gpu = 80 if has_gpu else 0
    return min(cpu, hw.cpu_cores), min(ram, hw.total_ram_gb), gpu


def plan_resources(
    hw: HardwareInfo,
    cpu_cores: Optional[int] = None,
    ram_limit_gb: Optional[float] = None,
    gpu_percent: Optional[int] = None,
    preset: Optional[str] = None,
) -> RunPlan:
    """Compute safe parallel worker counts & Ollama VLM model from host specs + sliders.

    Memory guardrails calibrated from real 96-page exam-paper benchmarks:
      - PaddleOCR OneDNN worker: ~4-9 GB RSS under long multi-page loops
      - Pix2Text ONNX worker:    ~1.5-2.3 GB RSS
      - Tesseract (OMP=1):       tiny (<150 MB)
      - Ollama qwen3-vl:4b-instruct:     ~3.3 GB RAM/VRAM
      - Ollama qwen3-vl:8b-instruct:     ~6.2 GB VRAM
      - Ollama qwen3-vl:30b-a3b-instruct: ~20 GB VRAM
      - Ollama qwen3-vl:32b-instruct:    ~21 GB VRAM
    """
    p_cpu, p_ram, p_gpu = preset_values(hw, preset or "balanced")
    use_cpu = max(1, min(hw.cpu_cores, int(cpu_cores if cpu_cores is not None else p_cpu)))
    use_ram = max(3.0, min(hw.total_ram_gb, float(ram_limit_gb if ram_limit_gb is not None else p_ram)))
    use_gpu_pct = max(0, min(100, int(gpu_percent if gpu_percent is not None else p_gpu)))

    clean_workers = max(1, min(use_cpu, 8))
    tess_workers = max(1, min(use_cpu, 8))

    if use_ram < 10.0:
        paddle_workers = 1
    elif use_ram <= 24.0:
        paddle_workers = min(2, use_cpu)
    else:
        paddle_workers = min(3, use_cpu)

    if use_ram < 8.0:
        p2t_workers = 1
    elif use_ram <= 18.0:
        p2t_workers = min(2, use_cpu)
    else:
        p2t_workers = min(4, max(1, use_cpu // 2))

    # Auto-select Qwen3-VL Instruct model size based on usable VRAM (or Apple Silicon RAM).
    # Always use `-instruct` tags (bare `qwen3-vl:32b` aliases the thinking variant).
    use_gpu = (hw.backend in ("cuda", "mps")) and (use_gpu_pct > 0)
    usable_vram_gb = 0.0
    if hw.backend == "cuda" and use_gpu:
        base_vram_mb = hw.vram_free_mb or hw.vram_total_mb
        usable_vram_gb = (base_vram_mb / 1024.0) * (use_gpu_pct / 100.0)
    elif hw.backend == "mps" and use_gpu:
        usable_vram_gb = use_ram * 0.75

    if use_gpu and usable_vram_gb >= 38.0:
        vlm_model = "qwen3-vl:32b-instruct"
        vlm_max_dim = 2048
        vlm_num_gpu = -1
    elif use_gpu and usable_vram_gb >= 22.0:
        vlm_model = "qwen3-vl:30b-a3b-instruct"
        vlm_max_dim = 2048
        vlm_num_gpu = -1
    elif use_gpu and usable_vram_gb >= 10.0:
        vlm_model = "qwen3-vl:8b-instruct"
        vlm_max_dim = 1536
        vlm_num_gpu = -1
    # Allow 5.25+ GB usable VRAM so 8 GB Windows 11 laptop GPUs (with ~1–1.4 GB DWM
    # overhead) still select qwen3-vl:8b-instruct on the Balanced (80%) preset.
    elif use_gpu and usable_vram_gb >= 5.25:
        vlm_model = "qwen3-vl:8b-instruct"
        vlm_max_dim = 1280
        vlm_num_gpu = -1
    elif use_gpu and usable_vram_gb >= 4.0:
        vlm_model = "qwen3-vl:4b-instruct"
        vlm_max_dim = 1280
        vlm_num_gpu = -1
    else:
        vlm_model = "qwen3-vl:4b-instruct"
        vlm_max_dim = 1024
        vlm_num_gpu = 0
        use_gpu = False

    return RunPlan(
        clean_workers=clean_workers,
        tess_workers=tess_workers,
        paddle_workers=paddle_workers,
        p2t_workers=p2t_workers,
        ollama_threads=max(1, use_cpu),
        use_gpu=use_gpu,
        vlm_model=vlm_model,
        vlm_max_dim=vlm_max_dim,
        vlm_num_ctx=4096,
        vlm_num_gpu=vlm_num_gpu,
    )


def estimate_eta(num_pages: int, plan: RunPlan, mode: str) -> str:
    """Return a human-readable rough ETA string for the UI."""
    if num_pages <= 0:
        return "0s"
    mode_l = mode.lower()
    if "fast" in mode_l:
        per_page = 3.0 / max(1, plan.paddle_workers * 0.75) + 12.0 / max(1, plan.p2t_workers * 0.85)
    elif "hybrid" in mode_l:
        vlm_s = 14.0 if plan.use_gpu else 180.0
        per_page = 3.0 + (0.35 * vlm_s)
    else:  # Full VLM
        if plan.use_gpu:
            per_page = 12.0 if "7b" in plan.vlm_model else 7.0
        else:
            per_page = 180.0

    total_sec = int(round(num_pages * per_page))
    if total_sec < 60:
        return f"~{total_sec}s"
    if total_sec < 3600:
        return f"~{total_sec // 60}m {total_sec % 60:02d}s"
    return f"~{total_sec // 3600}h {(total_sec % 3600) // 60:02d}m"
