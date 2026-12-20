"""Prepare persistent ThinkStation kernels before starting a model. No model weights required."""
import argparse
import json
import os
from pathlib import Path
import shutil
import tempfile


def publish(source, target):
    """Leave complete existing artifacts alone and never expose a partial copy."""
    if target.exists():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as staging:
        tmp = Path(staging) / target.name
        shutil.copy2(source, tmp)
        os.replace(tmp, target)


def seed_tree(source, target):
    # Triton indexes contain absolute paths. Move the index and its children together.
    if not source.is_dir():
        return
    target.mkdir(parents=True, exist_ok=True)
    for entry in source.iterdir():
        if entry.is_symlink() or entry.name.endswith(".lock") or entry.name.startswith("tmp"):
            continue
        dest = target / entry.name
        if entry.is_file():
            publish(entry, dest)
        elif entry.is_dir() and not dest.exists():
            with tempfile.TemporaryDirectory(dir=target) as staging:
                tmp = Path(staging) / entry.name
                shutil.copytree(entry, tmp, symlinks=True)
                for group in tmp.glob("__grp__*.json"):
                    if group.is_symlink():
                        raise ValueError(group)
                    data = json.loads(group.read_text())
                    paths = data["child_paths"]
                    for name, path in paths.items():
                        paths[name] = str(dest / Path(path).name)
                    group.write_text(json.dumps(data))
                os.replace(tmp, dest)


def libraries(folder):
    for lib in folder.glob("*/*.so"):
        if lib.is_file() and not lib.is_symlink() and lib.stem == lib.parent.name:
            yield lib


def promote(folder, aot):
    for lib in libraries(folder):
        publish(lib, aot / lib.parent.name / lib.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", action="store_true", help="import this user's current compatible builds once")
    parser.add_argument("--check", action="store_true", help="load the prebuilt libraries with JIT disabled")
    args = parser.parse_args()
    root = Path(os.environ["FT_KERNEL_ROOT"])
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    if args.check:
        os.environ["FLASHINFER_DISABLE_JIT"] = "1"
    if args.seed:
        for key, old in (
            ("TRITON_CACHE_DIR", ".triton/cache"),
            ("FREETOKEN_JIT_CACHE_DIR", ".cache/freetoken/jit"),
            ("TVM_FFI_CACHE_DIR", ".cache/tvm-ffi"),
            ("PYTORCH_KERNEL_CACHE_PATH", ".cache/torch/kernels"),
            ("CUDA_CACHE_PATH", ".nv/ComputeCache"),
        ):
            seed_tree(Path.home() / old, Path(os.environ[key]))
    for key in ("TRITON_CACHE_DIR", "FREETOKEN_JIT_CACHE_DIR", "TVM_FFI_CACHE_DIR",
                "TORCHINDUCTOR_CACHE_DIR", "TORCH_EXTENSIONS_DIR", "PYTORCH_KERNEL_CACHE_PATH", "CUDA_CACHE_PATH"):
        Path(os.environ[key]).mkdir(parents=True, exist_ok=True)

    from flashinfer.jit import env
    from flashinfer.jit.sampling import gen_sampling_module
    from flashinfer.sampling import get_sampling_module

    aot = env.FLASHINFER_AOT_DIR
    if not aot.is_relative_to(root):
        raise RuntimeError(f"Wrong FlashInfer provider: {aot}")
    if args.seed:
        original = Path.home() / ".cache/flashinfer" / env.FLASHINFER_WORKSPACE_DIR.relative_to(env.FLASHINFER_CACHE_DIR)
        promote(original / "cached_ops", aot)
    if not args.check:
        # FlashInfer itself keys the build directory only by version and GPU.
        # Do not promote outputs from an earlier torch or TVM-FFI installation.
        marker = env.FLASHINFER_WORKSPACE_DIR / "runtime-abi"
        if marker.exists() and marker.read_text() != aot.name:
            raise RuntimeError("Runtime ABI changed. Select a fresh FLASHINFER_WORKSPACE_BASE before serving.")
        if not marker.exists():
            marker.write_text(aot.name)
        # New shapes from earlier launches are available as prebuilt modules on the next start.
        promote(env.FLASHINFER_JIT_DIR, aot)
    spec = gen_sampling_module()
    if not spec.is_aot and not args.check:
        spec.build_and_load()
        publish(spec.jit_library_path, spec.aot_path)
    os.environ["FLASHINFER_DISABLE_JIT"] = "1"
    get_sampling_module()
    libs = sorted(libraries(aot))
    if args.check:
        import tvm_ffi
        for lib in libs:
            if lib != spec.aot_path:
                tvm_ffi.load_module(str(lib))
    print(f"FlashInfer: {len(libs)} prebuilt modules, sampler loaded from {spec.aot_path}")


if __name__ == "__main__":
    main()
