"""macOS LaunchAgent installer/uninstaller for the shed daemon."""

from __future__ import annotations

import os
import plistlib
import subprocess
import sys
from pathlib import Path

from shed.config import get_logs_dir, get_shed_home

LABEL = "com.shed.daemon"


def plist_path() -> Path:
    return Path.home() / "Library" / "LaunchAgents" / f"{LABEL}.plist"


def build_plist(home: Path | None = None) -> dict:
    h = home or get_shed_home()
    logs = get_logs_dir(h)
    return {
        "Label": LABEL,
        "ProgramArguments": [sys.executable, "-m", "shed.daemon_entry"],
        "EnvironmentVariables": {
            "SHED_HOME": str(h),
            "PATH": os.environ.get("PATH", "/usr/local/bin:/opt/homebrew/bin:/usr/bin:/bin"),
        },
        "RunAtLoad": True,
        "KeepAlive": {"SuccessfulExit": False},
        "StandardOutPath": str(logs / "launchd.out.log"),
        "StandardErrorPath": str(logs / "launchd.err.log"),
        "SoftResourceLimits": {"NumberOfFiles": 4096},
        "ProcessType": "Background",
    }


def install_launch_agent(home: Path | None = None) -> Path:
    path = plist_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    data = build_plist(home)
    with path.open("wb") as f:
        plistlib.dump(data, f)

    uid = os.getuid()
    subprocess.run(
        ["launchctl", "bootout", f"gui/{uid}", str(path)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    subprocess.run(
        ["launchctl", "bootstrap", f"gui/{uid}", str(path)],
        check=False,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return path


def uninstall_launch_agent() -> bool:
    path = plist_path()
    uid = os.getuid()
    subprocess.run(
        ["launchctl", "bootout", f"gui/{uid}", str(path)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    if path.exists():
        path.unlink()
        return True
    return False
