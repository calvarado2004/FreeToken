"""Local provider for FlashInfer's prebuilt module interface, scoped to the serving units."""
from importlib.metadata import version
from pathlib import Path
import os

__version__ = version("flashinfer-python")


def get_jit_cache_dir():
    from flashinfer.compilation_context import CompilationContext

    arch = "_".join(f"{m}{n}" for m, n in sorted(CompilationContext().TARGET_CUDA_ARCHS))
    if not arch:
        raise RuntimeError("No CUDA architecture detected for FlashInfer")
    abi = f"torch-{version('torch')}-ffi-{version('apache-tvm-ffi')}"
    return Path(os.environ["FT_KERNEL_ROOT"]) / "flashinfer" / __version__ / arch / abi
