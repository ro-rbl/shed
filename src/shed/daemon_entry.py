"""Entry point module for launching the shed daemon via `python -m shed.daemon_entry`."""

from shed.daemon import run_daemon_foreground

if __name__ == "__main__":
    run_daemon_foreground()
