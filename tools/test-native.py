"""Run using the staged runtime/python.exe, from any working directory."""
from pathlib import Path
import os
import sys
import tempfile
import time


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def exercise():
    import server
    import meep
    import capacity
    from tests.test_studies import film
    from tests.test_solver import fresnel

    check(os.name == "nt" and Path(meep.__file__).parent.parent == Path(sys.executable).parent,
          "Expected the bundled Windows PyMeep")
    info = server.api("init", {})
    check(info["meep"] and info["ri"] and info["glass"], "Missing Meep or data")
    metrics = server.api("metrics", {})
    check(metrics["native"] and not metrics["errors"], metrics)
    print("Windows", info["arch"], "PyMeep", meep.__version__, flush=True)
    data = dict(project=film(), materials={})
    server.api("run", data)
    try:
        deadline = time.monotonic()+60
        while time.monotonic() < deadline:
            result = server.api("poll", {})
            if result["done"]:
                break
            time.sleep(.05)
        check(result["done"] and not result["error"], result)
        row = result["rows"][0]
        for key, expected in zip("RTA", fresnel((1.5, 0))):
            check(abs(row[key]-expected) < .005, row)
        print(row, flush=True)
    finally:
        server.stop()
    job = server.api("nearfield", dict(data, options=dict(plane="Z")))
    server.api("study-stop", {"token": job["token"]})
    report = server.scheduler.check(capacity.estimate("run", data))
    check(not any(report["held"].values()), report)
    print("Cancellation and release OK", flush=True)
    result = server.api("selftest", {})
    print(result["log"])
    check(result["ok"], "Installation self-test failed")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="RFE тест ") as profile:
        os.environ["OPTICS_HOME"] = profile
        exercise()
