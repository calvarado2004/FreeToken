"""Emit the systemd drop-in for a card using this checkout and its editable venv.

Use with systemctl edit --stdin --drop-in=90-unified.conf, adding --runtime
for trials. The original service retains its model settings and resources.
"""
import argparse
import subprocess
from pathlib import Path


def profile(name, resident=False):
    if resident and name != "nemochonk-nano":
        raise ValueError("resident packing is specific to Nano")
    root = Path(__file__).resolve().parents[1]
    if not (root / ".venv/bin/ft").is_file():
        raise RuntimeError("install FreeToken in this checkout first")
    unit = f"freetoken-{name}.service"
    fragment = subprocess.check_output(["systemctl", "show", unit, "-p", "FragmentPath", "--value"], text=True)
    lines = Path(fragment.strip()).read_text().replace(chr(92) + chr(10), " ").splitlines()
    original = next(line.split("=", 1)[1] for line in lines if line.startswith("WorkingDirectory="))
    if original != str(root.parent / name):
        raise ValueError(f"Unexpected original working directory {original}")
    conditions = [line for line in lines if line.startswith("Condition")]
    if conditions:
        print("[Unit]")
        print("ConditionPathExists=")
        for condition in conditions:
            print(condition.replace(original + "/", str(root) + "/"))
    print("[Service]")
    print(f"WorkingDirectory={root}")
    print(f"Environment=FT_DIR={root}")
    print(f"Environment=FREETOKEN_SYSTEMD_UNIT={unit}")
    # Both hybrid profiles read version 6 rows from benchbw/<GPU UUID>.json.
    print("UnsetEnvironment=FREETOKEN_BENCHBW_PATH")
    if name == "nemochonk-nano":
        # ExecStop uses the same explicit kill as the GLM and Qwen units.
        print("SuccessExitStatus=SIGKILL 137")
        print("Environment=FREETOKEN_NANO_DRAFT_GRAPHS=1")
        if resident:
            print("Environment=FREETOKEN_NANO_RESIDENT=1")
    if name == "glm53-mtp":
        # Keep the existing KV floor. Let auto-sizing spend the extra VRAM on expert slots.
        print("Environment=MEMORY_RATIO=0.93")
        print("Environment=FREETOKEN_GLM_MTP_GRAPH_MOE=1")
    for key in ("ExecStart", "ExecStartPost"):
        commands = [line for line in lines if line.startswith(key + "=")]
        if commands:
            print(key + "=")
            for command in commands:
                if resident and key == "ExecStart":
                    if command.count("--moe-cache-size 13500 ") != 1 or "--max-prefill-length 128 " not in command:
                        raise ValueError("unexpected Nano base profile")
                    command = command.replace("--moe-cache-size 13500 ", "--moe-cache-size 14336 ")
                print(command.replace(original + "/", str(root) + "/"))
    for key, prefix in (("ExecStop", ""), ("ExecStopPost", "-")):
        print(key + "=")
        print(f"{key}={prefix}/usr/bin/bash {root}/scripts/freetoken-dsv4.sh kill")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=["qwen4", "glm53-mtp", "nemochonk-nano"])
    parser.add_argument("--resident", action="store_true", help="pack all Nano TP4 experts on the GPUs")
    args = parser.parse_args()
    profile(args.name, args.resident)
