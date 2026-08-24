"""Local launcher for the Pantun Theme Classification System.

Run this file from the project root:

    python app.py

It starts the FastAPI backend and Next.js frontend together for local use.
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent
BACKEND_DIR = ROOT_DIR / "backend"
FRONTEND_DIR = ROOT_DIR / "frontend"

BACKEND_URL = "http://127.0.0.1:8000"
FRONTEND_URL = "http://localhost:3000"


def start_process(command: list[str], cwd: Path, name: str) -> subprocess.Popen:
    print(f"Starting {name}...")
    return subprocess.Popen(
        command,
        cwd=cwd,
        shell=sys.platform.startswith("win"),
    )


def stop_process(process: subprocess.Popen, name: str) -> None:
    if process.poll() is None:
        print(f"Stopping {name}...")
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()


def main() -> None:
    backend = start_process(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "main:app",
            "--host",
            "127.0.0.1",
            "--port",
            "8000",
        ],
        BACKEND_DIR,
        "backend API",
    )
    frontend = start_process(["npm", "run", "dev"], FRONTEND_DIR, "frontend app")

    print("\nPantun Theme Classification System is starting.")
    print(f"Backend:  {BACKEND_URL}")
    print(f"Frontend: {FRONTEND_URL}")
    print("\nPress Ctrl+C in this terminal to stop both servers.\n")

    try:
        while True:
            if backend.poll() is not None:
                print("Backend stopped unexpectedly.")
                break
            if frontend.poll() is not None:
                print("Frontend stopped unexpectedly.")
                break
            time.sleep(1)
    except KeyboardInterrupt:
        print("\nShutdown requested.")
    finally:
        stop_process(frontend, "frontend app")
        stop_process(backend, "backend API")


if __name__ == "__main__":
    main()
