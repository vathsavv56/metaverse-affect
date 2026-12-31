#!/usr/bin/env python3
"""Start AffectAR demo servers (web UI + speech router).

Usage:
  python start_demo.py            # start both servers
  python start_demo.py --mock     # speech router in mock mode (no Hex needed)
  python start_demo.py --no-browser
"""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time
import webbrowser
from pathlib import Path


ROOT = Path(__file__).resolve().parent
WEB_DIR = ROOT / "web"
WEB_PORT = 8000
ROUTER_PORT = 8790

# Modality mode: edit these two variables directly before starting the demo.
# Keep both False for normal face + voice operation. Do not set both True.
FACE_ONLY = False
VOICE_ONLY = False


def pids_on_port(port: int) -> list[int]:
    if os.name == "nt":
        # Use netstat to avoid PowerShell module differences.
        out = subprocess.run(
            ["netstat", "-ano", "-p", "tcp"],
            capture_output=True, text=True, check=False
        ).stdout
        pids = set()
        for line in out.splitlines():
            parts = line.split()
            if len(parts) >= 5 and parts[1].lower().endswith(f":{port}") and parts[3].upper() == "LISTENING":
                try:
                    pids.add(int(parts[4]))
                except ValueError:
                    pass
        return sorted(pids)
    # POSIX fallback
    out = subprocess.run(["lsof", "-ti", f"tcp:{port}"], capture_output=True, text=True, check=False).stdout
    return [int(x) for x in out.split() if x.strip().isdigit()]


def kill_port(port: int) -> None:
    for pid in pids_on_port(port):
        if pid == 0:
            continue
        try:
            if os.name == "nt":
                subprocess.run(["taskkill", "/PID", str(pid), "/F"], capture_output=True, check=False)
            else:
                os.kill(pid, signal.SIGTERM)
            print(f"[info] stopped old process on port {port} (pid {pid})")
        except Exception as e:
            print(f"[warn] could not stop pid {pid} on port {port}: {e}")


def wait_http(url: str, timeout: float = 10.0) -> bool:
    import urllib.request
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=1.5) as r:
                if 200 <= r.status < 500:
                    return True
        except Exception:
            time.sleep(0.3)
    return False


def main() -> int:
    parser = argparse.ArgumentParser(description="Start AffectAR web demo + speech router")
    parser.add_argument("--mock", action="store_true", help="Run speech router in mock mode (no Hex needed)")
    parser.add_argument("--no-browser", action="store_true", help="Do not open browser automatically")
    parser.add_argument("--web-port", type=int, default=WEB_PORT)
    parser.add_argument("--router-port", type=int, default=ROUTER_PORT)
    args = parser.parse_args()

    if FACE_ONLY and VOICE_ONLY:
        print("[error] FACE_ONLY and VOICE_ONLY cannot both be True")
        return 1

    if not WEB_DIR.exists():
        print(f"[error] web folder not found: {WEB_DIR}")
        return 1

    # Ensure speech_router deps are available
    try:
        import fastapi  # noqa: F401
        import uvicorn  # noqa: F401
    except Exception:
        print("[error] Speech router dependencies missing.")
        print("Run: python -m pip install -r speech_router/requirements.txt")
        return 1

    # Clean old listeners so startup is reliable.
    for port in (args.web_port, args.router_port):
        if pids_on_port(port):
            kill_port(port)
            time.sleep(0.5)

    env = os.environ.copy()
    env.setdefault("PYTHONUNBUFFERED", "1")
    if args.mock:
        env["AFFECTAR_SPEECH_MOCK"] = "1"
    env["AFFECTAR_FACE_ONLY"] = "1" if FACE_ONLY else "0"
    env["AFFECTAR_VOICE_ONLY"] = "1" if VOICE_ONLY else "0"

    py = sys.executable
    procs: list[subprocess.Popen] = []

    print("[start] speech router...")
    router_cmd = [py, "-m", "uvicorn", "speech_router.app:app", "--host", "127.0.0.1", "--port", str(args.router_port)]
    router = subprocess.Popen(router_cmd, cwd=str(ROOT), env=env)
    procs.append(router)

    print("[start] web demo...")
    web_cmd = [py, "-m", "http.server", str(args.web_port), "--bind", "127.0.0.1"]
    web = subprocess.Popen(web_cmd, cwd=str(WEB_DIR), env=env)
    procs.append(web)

    web_url = f"http://127.0.0.1:{args.web_port}"
    router_url = f"http://127.0.0.1:{args.router_port}/api/health"

    web_ok = wait_http(web_url)
    router_ok = wait_http(router_url)

    print("")
    print(f"Web demo:      {web_url}   {'(OK)' if web_ok else '(not ready)'}")
    print(f"Speech router: http://127.0.0.1:{args.router_port}   {'(OK)' if router_ok else '(not ready)'}")
    print(f"Router mode:   {'MOCK (no Hex needed)' if args.mock else 'REAL (needs Hex for transcription)'}")
    print("")
    print("Press Ctrl+C to stop both servers.")

    if not args.no_browser and web_ok:
        try:
            webbrowser.open(web_url)
        except Exception:
            pass

    def shutdown(*_args):
        print("\n[stop] stopping servers...")
        for p in procs:
            if p.poll() is None:
                try:
                    p.terminate()
                except Exception:
                    pass
        # give them a moment
        time.sleep(0.8)
        for p in procs:
            if p.poll() is None:
                try:
                    p.kill()
                except Exception:
                    pass
        # final port cleanup (handles child processes)
        for port in (args.web_port, args.router_port):
            kill_port(port)
        print("[stop] done.")

    signal.signal(signal.SIGINT, lambda s, f: (shutdown(), sys.exit(0)))
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, lambda s, f: (shutdown(), sys.exit(0)))

    try:
        while True:
            # If a process exits unexpectedly, report it.
            for name, p in (("speech router", router), ("web demo", web)):
                code = p.poll()
                if code is not None:
                    print(f"[warn] {name} exited with code {code}.")
                    # keep the other one running; exit loop so user sees message
                    shutdown()
                    return code if isinstance(code, int) else 1
            time.sleep(1)
    except KeyboardInterrupt:
        shutdown()
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
