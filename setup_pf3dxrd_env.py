#!/usr/bin/env python3
"""One-click setup of pf3dxrd for use on the ESRF Jupyter cluster.

Two modes:

  S1 (default, "shared"):
    Reuses the ESRF shared environment + your ~/.local packages. Pins numpy
    to 1.26.4 (to avoid the version conflicts with the shared CVMFS stack),
    installs pf3dxrd (editable, from git) and ImageD11 into ~/.local, and
    registers a "pf3dxrd" Jupyter kernel. Select that kernel in a notebook
    and `from pf3dxrd import ...` just works. Fast (no big downloads).

  S2 ("--venv"):
    Builds a fully isolated virtual environment and installs pf3dxrd (git)
    into it, then registers the "pf3dxrd" Jupyter kernel. Self-contained but
    downloads many dependencies.

Run once per user, e.g.:  python setup_pf3dxrd_env.py          # S1
                          python setup_pf3dxrd_env.py --venv   # S2
"""

import argparse
import shutil
import site
import subprocess
import sys
from pathlib import Path

PF3DXRD_REPO_URL = "https://github.com/jbjacob94/pf3dxrd.git"
KERNEL_NAME = "pf3dxrd"
NUMPY_VERSION = "1.26.4"


def run(cmd):
    print("+", " ".join(str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], check=True)


def pfx_home():
    return Path.home()


def pf3dxrd_dir():
    return pfx_home() / "pf3dxrd"


def user_site():
    base = site.getusersitepackages()
    if base:
        return Path(base)
    return Path.home() / ".local" / "lib" / (
        f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages")


def kernel_dir():
    return pfx_home() / ".local" / "share" / "jupyter" / "kernels" / KERNEL_NAME


def ensure_pf3dxrd_src():
    root = pf3dxrd_dir()
    if (root / "src" / "pf3dxrd" / "__init__.py").exists():
        print("[ ] Using existing pf3dxrd checkout: %s" % root, flush=True)
        return root
    print("[ ] Cloning pf3dxrd into %s" % root, flush=True)
    run(["git", "clone", PF3DXRD_REPO_URL, str(root)])
    return root


def install_shared(root):
    print("[1/3] Pinning numpy==%s in ~/.local" % NUMPY_VERSION, flush=True)
    run([sys.executable, "-m", "pip", "install", "--user", "numpy==%s" % NUMPY_VERSION])

    print("[2/3] Installing pf3dxrd (editable) + ImageD11 into ~/.local", flush=True)
    run([sys.executable, "-m", "pip", "install", "--user", "-e", str(root)])

    print("[3/3] Registering the '%s' Jupyter kernel" % KERNEL_NAME, flush=True)
    kernel = kernel_dir()
    kernel.mkdir(parents=True, exist_ok=True)
    py = sys.executable
    env = {
        "PYTHONPATH": "%s:%s" % (user_site(), root / "src"),
    }
    spec = {
        "argv": [py, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
        "display_name": KERNEL_NAME,
        "language": "python",
        "env": env,
        "metadata": {"debugger": True},
    }
    import json
    (kernel / "kernel.json").write_text(json.dumps(spec, indent=1))
    print("      wrote %s" % (kernel / "kernel.json"), flush=True)


def install_venv(venv_dir):
    py = venv_dir / ("Scripts/python.exe" if sys.platform.startswith("win") else "bin/python")
    print("[1/3] Creating virtual environment: %s" % venv_dir, flush=True)
    run([sys.executable, "-m", "venv", str(venv_dir)])
    print("[2/3] Installing pf3dxrd + ipykernel (downloads dependencies)", flush=True)
    run([py, "-m", "pip", "install", "--upgrade", "pip"])
    run([py, "-m", "pip", "install", "git+https://github.com/jbjacob94/pf3dxrd.git", "ipykernel"])
    print("[3/3] Registering the '%s' Jupyter kernel" % KERNEL_NAME, flush=True)
    run([py, "-m", "ipykernel", "install", "--user",
         "--name", KERNEL_NAME, "--display-name", KERNEL_NAME])


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--venv",
        action="store_true",
        help="build an isolated virtual environment (S2) instead of reusing the "
             "shared environment (S1)",
    )
    parser.add_argument(
        "--venv-dir",
        default=str(pfx_home() / "venvs" / "pf3dxrd"),
        help="directory for the virtual environment when using --venv "
             "(default: ~/venvs/pf3dxrd)",
    )
    args = parser.parse_args()

    if args.venv:
        install_venv(Path(args.venv_dir).expanduser())
    else:
        root = ensure_pf3dxrd_src()
        install_shared(root)

    print("\nDone!", flush=True)
    print("  - Kernel: %s (select it in a notebook via 'Select kernel')" % KERNEL_NAME, flush=True)
    if args.venv:
        print("  - Interpreter: %s" % (Path(args.venv_dir) / "bin" / "python"), flush=True)
    else:
        print("  - Interpreter: %s (shared ESRF env)" % sys.executable, flush=True)
        print("  - pf3dxrd source: %s (editable, live edits)" % (pf3dxrd_dir() / "src"), flush=True)
    print("\nIn a notebook: pick the '%s' kernel, then run "
          "\"from pf3dxrd import ...\"." % KERNEL_NAME, flush=True)


if __name__ == "__main__":
    main()
