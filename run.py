#!/usr/bin/env python3
"""
Cross-platform one-step bootstrapper & launcher for the Local Ollama Game Co-Pilot.
Creates a virtual environment (.venv), installs requirements.txt, and launches main.py.
"""
import os
import subprocess
import sys
import venv
from pathlib import Path


def main() -> int:
    project_root = Path(__file__).resolve().parent
    os.chdir(project_root)

    venv_dir = project_root / ".venv"
    if os.name == "nt":
        venv_python = venv_dir / "Scripts" / "python.exe"
    else:
        venv_python = venv_dir / "bin" / "python"

    if not venv_python.exists():
        print("[1/3] Creating virtual environment (.venv)...")
        venv.create(venv_dir, with_pip=True)
    else:
        print("[1/3] Virtual environment found.")

    print("[2/3] Installing / verifying dependencies...")
    subprocess.run(
        [str(venv_python), "-m", "pip", "install", "--quiet", "--upgrade", "pip"],
        check=True,
    )
    subprocess.run(
        [str(venv_python), "-m", "pip", "install", "--quiet", "-r", "requirements.txt"],
        check=True,
    )

    print("[3/3] Launching Game Co-Pilot...\n")
    cmd = [str(venv_python), "main.py", *sys.argv[1:]]
    return subprocess.call(cmd)


if __name__ == "__main__":
    raise SystemExit(main())
