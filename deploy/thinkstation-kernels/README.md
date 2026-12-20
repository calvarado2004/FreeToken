# Persistent kernels on the ThinkStation

The three FreeToken services use a private directory under `~/freetoken/kernels`. The systemd drop-in scopes the local FlashInfer prebuilt module provider to these services. The provider groups libraries by FlashInfer version, GPU architecture, Torch build and TVM-FFI version. Service startup prepares sampling before the API starts accepting requests. The remaining libraries load on demand. New FlashInfer specializations build in a persistent workspace and become prebuilt modules on the next service start.

Use the unified checkout and its virtual environment. Run this once on a trusted system with the matching toolchain and existing local builds. Omit `--seed` for a fresh install. Keep the private binaries out of Git.

```bash
cd "$HOME/freetoken/thinkstation"
d="$PWD/deploy/thinkstation-kernels"
while read -r line; do
    case "$line" in Environment=*) export "${line#Environment=}" ;; esac
done < "$d/95-kernels.conf"
.venv/bin/python "$d/prepare.py" --seed
.venv/bin/python "$d/prepare.py" --check
```

Install the tested `95-kernels.conf` in the individual systemd drop-in directories for `freetoken-nemochonk-nano`, `freetoken-qwen4` and `freetoken-glm53-mtp`. Reload systemd and activate each profile when idle. Check the startup journal for the sampler path. The check loads all available FlashInfer modules with JIT disabled in a separate process. The serving process still supports new shapes.

Triton group indexes contain absolute paths. The seed step rewrites them inside the persistent directory. FreeToken keys its device binaries by source, headers and target. TVM-FFI, PyTorch, Inductor and the CUDA driver also receive persistent paths. The driver can evict its own generated code. CUDA graphs, live tensors and process-specific pointers must be recreated on load.

On a Python or CUDA update, change the extension directory suffix to match the interpreter and CUDA ABI. On a Torch or TVM-FFI change, set a fresh `FLASHINFER_WORKSPACE_BASE` and run the preparation command without `--seed`. Preserve older directories for rollback. To revert the service configuration, disable only this drop-in, reload systemd and restart the idle profile.
