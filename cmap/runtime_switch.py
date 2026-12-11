"""Runtime settings shared by CMAP's fixed-source CUDA switch probes."""

import os

import torch
from torch.utils import deterministic as deterministic_utils


WORKSPACE = ":4096:8"


def runtime_settings():
    matmul = torch.backends.cuda.matmul
    return {
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "deterministic_warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
        "cudnn_enabled": torch.backends.cudnn.enabled,
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
        "matmul_allow_tf32": matmul.allow_tf32,
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "bf16_reduced_precision_reduction": matmul.allow_bf16_reduced_precision_reduction,
        "fp16_reduced_precision_reduction": matmul.allow_fp16_reduced_precision_reduction,
        "fill_uninitialized_memory": deterministic_utils.fill_uninitialized_memory,
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "pytorch_cuda_alloc_conf": os.environ.get("PYTORCH_CUDA_ALLOC_CONF"),
        "nvidia_tf32_override": os.environ.get("NVIDIA_TF32_OVERRIDE"),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        "torch_num_threads": torch.get_num_threads(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }


def configure_runtime(deterministic):
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != WORKSPACE:
        raise RuntimeError(f"Set CUBLAS_WORKSPACE_CONFIG={WORKSPACE} before launching the probe")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(deterministic, warn_only=False)
    settings = runtime_settings()
    if (settings["deterministic_algorithms"] != deterministic or settings["cudnn_allow_tf32"]
            or settings["matmul_allow_tf32"] or settings["float32_matmul_precision"] != "highest"):
        raise RuntimeError(f"CUDA runtime settings do not match the switch contract: {settings}")
    return settings
