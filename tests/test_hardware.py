"""Unit tests for hardware auto-detection and safe resource slider planning."""

from unittest.mock import patch

from exam_ocr.hardware import HardwareInfo, estimate_eta, plan_resources, preset_values


def test_cpu_only_selects_3b_and_safe_workers():
    hw = HardwareInfo(cpu_cores=8, total_ram_gb=31.0, available_ram_gb=18.0, backend="cpu")
    plan = plan_resources(hw, preset="balanced")
    assert plan.use_gpu is False
    assert plan.vlm_model == "qwen2.5vl:3b"
    assert plan.vlm_max_dim == 1024
    assert plan.vlm_num_gpu == 0
    assert 1 <= plan.paddle_workers <= 2
    assert 1 <= plan.p2t_workers <= 2


def test_rtx_3060_6gb_selects_7b_when_full_gpu():
    hw = HardwareInfo(
        cpu_cores=12,
        total_ram_gb=32.0,
        available_ram_gb=24.0,
        gpu_name="NVIDIA GeForce RTX 3060 Laptop GPU",
        vram_total_mb=6144,
        vram_free_mb=6144,
        backend="cuda",
    )
    plan = plan_resources(hw, cpu_cores=10, ram_limit_gb=18.0, gpu_percent=100)
    assert plan.use_gpu is True
    assert plan.vlm_model == "qwen2.5vl:7b"
    assert plan.vlm_max_dim == 1280
    assert plan.vlm_num_gpu == -1


def test_rtx_4070_12gb_selects_7b_high_res():
    hw = HardwareInfo(
        cpu_cores=16,
        total_ram_gb=64.0,
        available_ram_gb=50.0,
        gpu_name="NVIDIA GeForce RTX 4070",
        vram_total_mb=12288,
        vram_free_mb=11500,
        backend="cuda",
    )
    plan = plan_resources(hw, cpu_cores=14, ram_limit_gb=32.0, gpu_percent=100)
    assert plan.use_gpu is True
    assert plan.vlm_model == "qwen2.5vl:7b"
    assert plan.vlm_max_dim == 1536
    assert plan.paddle_workers == 3


def test_low_ram_caps_workers_to_one():
    hw = HardwareInfo(cpu_cores=8, total_ram_gb=8.0, available_ram_gb=5.0, backend="cpu")
    plan = plan_resources(hw, cpu_cores=8, ram_limit_gb=6.0, gpu_percent=0)
    assert plan.paddle_workers == 1
    assert plan.p2t_workers == 1


def test_presets_monotonic():
    hw = HardwareInfo(cpu_cores=8, total_ram_gb=32.0, available_ram_gb=24.0, backend="cpu")
    eco_c, eco_r, _ = preset_values(hw, "eco")
    bal_c, bal_r, _ = preset_values(hw, "balanced")
    ful_c, ful_r, _ = preset_values(hw, "full")
    assert eco_c <= bal_c <= ful_c
    assert eco_r <= bal_r <= ful_r


def test_estimate_eta_faster_on_gpu():
    cpu_hw = HardwareInfo(cpu_cores=8, total_ram_gb=32.0, available_ram_gb=20.0, backend="cpu")
    gpu_hw = HardwareInfo(
        cpu_cores=8, total_ram_gb=32.0, available_ram_gb=20.0,
        gpu_name="RTX 4060", vram_total_mb=8192, vram_free_mb=7800, backend="cuda",
    )
    cpu_eta = estimate_eta(10, plan_resources(cpu_hw, preset="balanced"), "Full VLM")
    gpu_eta = estimate_eta(10, plan_resources(gpu_hw, preset="balanced"), "Full VLM")
    assert cpu_eta != gpu_eta
    assert "m" in cpu_eta


def test_detect_hardware_nvidia_fallback():
    with patch("exam_ocr.hardware._probe_nvidia_smi", return_value=None):
        with patch("exam_ocr.hardware._is_apple_silicon", return_value=False):
            from exam_ocr.hardware import detect_hardware
            info = detect_hardware()
            assert info.backend == "cpu"
            assert info.cpu_cores >= 1


def test_rtx_5050_8gb_windows_balanced_selects_7b():
    hw = HardwareInfo(
        cpu_cores=16,
        total_ram_gb=16.0,
        available_ram_gb=10.0,
        gpu_name="NVIDIA GeForce RTX 5050 Laptop GPU",
        vram_total_mb=8151,
        vram_free_mb=6900,
        backend="cuda",
    )
    plan = plan_resources(hw, preset="balanced")
    assert plan.use_gpu is True
    assert plan.vlm_model == "qwen2.5vl:7b"
    assert plan.vlm_max_dim == 1280
    assert plan.vlm_num_gpu == -1
