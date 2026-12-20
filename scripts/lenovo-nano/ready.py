"""Keep the switcher in its loading state until the backend is ready, including during warmup."""
import json
import sys
import time
from urllib.error import URLError
from urllib.request import urlopen


def wait_for_nano(url):
    deadline = time.monotonic() + 255
    while time.monotonic() < deadline:
        try:
            with urlopen(url, timeout=4) as response:
                health = json.load(response)
        except (URLError, TimeoutError, ConnectionError):
            time.sleep(2)
            continue
        if health["status"] == "error":
            raise RuntimeError(health.get("message", "backend failed"))
        if health.get("model") != "NemoChonk-Nano-95B-A7B-Preview":
            raise RuntimeError("another model is using this port")
        if health["status"] == "ok":
            return
        time.sleep(2)
    raise TimeoutError("Nano startup took longer than 255 seconds")


if __name__ == "__main__":
    wait_for_nano(sys.argv[1])
