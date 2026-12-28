"""Live Textual terminal dashboard for shed (`shed` / `shed dash`)."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

from rich.text import Text
from textual import work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Container, Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import (
    Button,
    Checkbox,
    DataTable,
    Footer,
    Header,
    Input,
    Label,
    Select,
    Static,
)

from shed.client import ShedClient, ShedClientError
from shed.models import iso_to_dt
from shed.timeparse import format_clock, format_duration_short, now_local

PRIO_STYLE = {
    "urgent": "bold red",
    "high": "bold yellow",
    "normal": "cyan",
    "low": "dim white",
}

DEADLINE_BADGE = {
    "on_time": ("ON TIME", "bold green"),
    "tight": ("TIGHT", "bold yellow"),
    "at_risk": ("AT RISK", "bold dark_orange"),
    "will_miss": ("WILL MISS", "bold red"),
    "deferred": ("NEXT NIGHT", "bold magenta"),
    "no_deadline": ("FLEX", "dim"),
}

SOURCE_SHORT = {
    "antigravity": ("AGY", "bold magenta"),
    "claude-code": ("CC", "bold cyan"),
    "cli": ("CLI", "white"),
    "manual": ("MAN", "dim"),
}


def _bar(fraction: float, width: int = 16) -> str:
    f = max(0.0, min(1.0, fraction))
    filled = int(round(f * width))
    return "█" * filled + "░" * (width - filled)


class AddJobModal(ModalScreen[dict[str, Any] | None]):
    """Interactive modal to enqueue a new Lease or Overnight Job from the dashboard."""

    BINDINGS = [Binding("escape", "dismiss_cancel", "Cancel")]

    DEFAULT_CSS = """
    AddJobModal {
        align: center middle;
    }
    #add-dialog {
        width: 72;
        height: auto;
        max-height: 90%;
        border: round $accent;
        background: $surface;
        padding: 1 2;
    }
    #add-title {
        text-style: bold;
        color: $accent;
        margin-bottom: 1;
    }
    .field-row {
        height: auto;
        margin-bottom: 1;
    }
    .field-label {
        width: 16;
        padding-top: 1;
    }
    .field-input {
        width: 1fr;
    }
    #modal-buttons {
        margin-top: 1;
        height: auto;
        align: right middle;
    }
    #modal-buttons Button {
        margin-left: 1;
    }
    """

    def compose(self) -> ComposeResult:
        with Vertical(id="add-dialog"):
            yield Label("Schedule New Run in shed", id="add-title")
            with Horizontal(classes="field-row"):
                yield Label("Name:", classes="field-label")
                yield Input(placeholder="e.g. mlx-embed-clearhead", id="in-name", classes="field-input")
            with Horizontal(classes="field-row"):
                yield Label("Command (opt):", classes="field-label")
                yield Input(
                    placeholder="Leave empty for Lease; enter shell cmd for Overnight Job",
                    id="in-cmd",
                    classes="field-input",
                )
            with Horizontal(classes="field-row"):
                yield Label("Priority:", classes="field-label")
                yield Select(
                    [
                        ("Urgent", "urgent"),
                        ("High", "high"),
                        ("Normal", "normal"),
                        ("Low (deferrable)", "low"),
                    ],
                    value="normal",
                    id="in-prio",
                    classes="field-input",
                )
                yield Label("  Target:", classes="field-label")
                yield Select(
                    [
                        ("Local (Mac)", "local"),
                        ("Colab (Cloud)", "colab"),
                        ("Auto (Spillover)", "auto"),
                    ],
                    value="local",
                    id="in-target",
                    classes="field-input",
                )
            with Horizontal(classes="field-row"):
                yield Label("Memory (GB):", classes="field-label")
                yield Input(value="6", id="in-mem", classes="field-input")
                yield Label("  Est Time:", classes="field-label")
                yield Input(value="30m", id="in-est", classes="field-input")
            with Horizontal(classes="field-row"):
                yield Label("Finish By:", classes="field-label")
                yield Input(value="tonight", placeholder="tonight, +2h, 07:00, none", id="in-deadline", classes="field-input")
            with Horizontal(classes="field-row"):
                yield Checkbox("Needs GPU / Local Model", value=False, id="in-gpu")
                yield Checkbox("Deferrable to next night", value=False, id="in-defer")
            with Horizontal(id="modal-buttons"):
                yield Button("Cancel", variant="default", id="btn-cancel")
                yield Button("Schedule", variant="primary", id="btn-submit")

    def action_dismiss_cancel(self) -> None:
        self.dismiss(None)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "btn-cancel":
            self.dismiss(None)
            return
        name = self.query_one("#in-name", Input).value.strip() or "manual-run"
        cmd = self.query_one("#in-cmd", Input).value.strip()
        prio = str(self.query_one("#in-prio", Select).value or "normal")
        target = str(self.query_one("#in-target", Select).value or "local")
        try:
            mem = float(self.query_one("#in-mem", Input).value.strip() or "4")
        except ValueError:
            mem = 4.0
        est = self.query_one("#in-est", Input).value.strip() or "15m"
        deadline = self.query_one("#in-deadline", Input).value.strip() or None
        gpu = self.query_one("#in-gpu", Checkbox).value
        defer_cb = self.query_one("#in-defer", Checkbox).value
        deferrable = defer_cb or (prio == "low")
        self.dismiss(
            {
                "name": name,
                "command": cmd,
                "priority": prio,
                "target": target,
                "memory_gb": mem,
                "est_minutes": est,
                "deadline": deadline,
                "gpu": gpu,
                "deferrable": deferrable,
            }
        )


class DetailModal(ModalScreen[None]):
    """Inspect job metadata and captured logs."""

    BINDINGS = [Binding("escape", "close", "Close"), Binding("q", "close", "Close")]

    DEFAULT_CSS = """
    DetailModal {
        align: center middle;
    }
    #detail-box {
        width: 85%;
        height: 80%;
        border: round $accent;
        background: $surface;
        padding: 1 2;
    }
    #detail-title {
        text-style: bold;
        color: $accent;
        margin-bottom: 1;
    }
    #detail-scroll {
        height: 1fr;
        border: tall $panel;
        padding: 0 1;
    }
    """

    def __init__(self, title: str, body: str):
        super().__init__()
        self._title = title
        self._body = body

    def compose(self) -> ComposeResult:
        with Vertical(id="detail-box"):
            yield Label(self._title, id="detail-title")
            with VerticalScroll(id="detail-scroll"):
                yield Static(self._body)
            yield Button("Close (Esc)", variant="primary", id="btn-close")

    def action_close(self) -> None:
        self.dismiss(None)

    def on_button_pressed(self, _event: Button.Pressed) -> None:
        self.dismiss(None)


class ShedDashboard(App):
    """Interactive terminal dashboard for shed."""

    TITLE = "shed — Resource Scheduler & Agent Queue"
    SUB_TITLE = "Antigravity & Claude Code"

    CSS = """
    Screen {
        layout: vertical;
    }
    #summary-bar {
        height: auto;
        padding: 0 1;
        background: $panel;
        border-bottom: solid $primary;
    }
    .section-header {
        height: 1;
        padding: 0 1;
        background: $boost;
        text-style: bold;
        color: $accent;
    }
    #running-table {
        height: 28%;
        min-height: 5;
    }
    #queue-table {
        height: 1fr;
        min-height: 7;
    }
    #history-container {
        height: 22%;
        min-height: 5;
    }
    #history-container.hidden {
        display: none;
    }
    #history-table {
        height: 1fr;
    }
    #status-line {
        height: 1;
        padding: 0 1;
        background: $surface;
        color: $text-muted;
    }
    """

    BINDINGS = [
        Binding("a", "add_job", "Add"),
        Binding("u", "bump_up", "Prio ↑"),
        Binding("d", "bump_down", "Prio ↓"),
        Binding("m", "move_selected", "Move Dev"),
        Binding("n", "toggle_defer", "Defer/Wake"),
        Binding("k", "cancel_selected", "Cancel/Rel"),
        Binding("p", "toggle_pause", "Pause/Resume"),
        Binding("l", "show_details", "Logs/Info"),
        Binding("h", "toggle_history", "History"),
        Binding("r", "refresh_now", "Refresh"),
        Binding("q", "quit", "Quit"),
    ]

    def __init__(self, home: Path | None = None, auto_start: bool = True):
        super().__init__()
        self.client = ShedClient(home=home, auto_start=auto_start)
        self._last_data: dict[str, Any] = {}
        self._show_history = True

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        yield Static("Connecting to shed daemon...", id="summary-bar")
        yield Label("ACTIVE RUNS", classes="section-header", id="running-header")
        yield DataTable(id="running-table", cursor_type="row")
        yield Label("ORDERED QUEUE  (priority × deadline slack × duration × memory)", classes="section-header", id="queue-header")
        yield DataTable(id="queue-table", cursor_type="row")
        with Container(id="history-container"):
            yield Label("RECENT HISTORY", classes="section-header", id="history-header")
            yield DataTable(id="history-table", cursor_type="row")
        yield Static("Ready.", id="status-line")
        yield Footer()

    def on_mount(self) -> None:
        rt = self.query_one("#running-table", DataTable)
        rt.add_columns("ID", "Name", "Dev", "Src", "Mode", "Prio", "RAM (act/alloc)", "GPU", "Elapsed / Est", "Deadline")

        qt = self.query_one("#queue-table", DataTable)
        qt.add_columns("#", "ID", "Name", "Dev", "Src", "Mode", "Prio", "RAM", "GPU", "Est", "Deadline", "ETA Start→End", "Status", "Score & Why")

        ht = self.query_one("#history-table", DataTable)
        ht.add_columns("ID", "Name", "Src", "Mode", "Status", "Peak RAM", "Runtime", "Finished", "Reason")

        self.refresh_data()
        self.set_interval(1.2, self.refresh_data)

    def _set_notice(self, msg: str) -> None:
        self.query_one("#status-line", Static).update(msg)

    def _selected_job_id(self) -> tuple[str | None, str]:
        """Return (job_id, table_name) for whichever DataTable currently has focus."""
        focused = self.focused
        tables = [
            ("queue", self.query_one("#queue-table", DataTable)),
            ("running", self.query_one("#running-table", DataTable)),
            ("history", self.query_one("#history-table", DataTable)),
        ]
        ordered = []
        for name, tbl in tables:
            if tbl is focused:
                ordered.insert(0, (name, tbl))
            else:
                ordered.append((name, tbl))

        for name, tbl in ordered:
            if tbl.row_count > 0 and tbl.cursor_row is not None and 0 <= tbl.cursor_row < tbl.row_count:
                row_key = tbl.coordinate_to_cell_key((tbl.cursor_row, 0)).row_key
                if row_key and row_key.value:
                    return str(row_key.value), name
        return None, ""

    @work(exclusive=True, thread=True)
    def refresh_data(self) -> None:
        try:
            data = self.client.status()
            self.call_from_thread(self._apply_status, data)
        except ShedClientError as exc:
            self.call_from_thread(self._set_notice, f"Daemon error: {exc}")
        except Exception as exc:
            self.call_from_thread(self._set_notice, f"Refresh error: {exc}")

    def _apply_status(self, data: dict[str, Any]) -> None:
        self._last_data = data
        snap = data.get("snapshot", {})
        cfg = data.get("config", {})
        running = data.get("running", [])
        queue = data.get("queue", [])
        history = data.get("history", [])
        os_blocked = data.get("os_memory_blocked", False)
        now = now_local()

        # 1. Summary Bar
        sched_gb = snap.get("schedulable_memory_gb", 18.0)
        res_gb = snap.get("reserved_memory_gb", 0.0)
        tot_gb = snap.get("total_memory_gb", 24.0)
        free_pct = snap.get("memory_free_pct", 0)
        pressure = snap.get("memory_pressure_level", "normal")
        cpu = snap.get("cpu_percent", 0.0)
        gpu_used = snap.get("gpu_slots_used", 0)
        gpu_tot = snap.get("gpu_slots_total", 1)
        paused = snap.get("paused", False)

        ram_bar = _bar(res_gb / max(1.0, sched_gb), width=14)
        p_style = {"normal": "bold green", "warn": "bold yellow", "critical": "bold red"}.get(pressure, "white")
        gpu_style = "bold yellow" if gpu_used >= gpu_tot else "bold green"
        state_badge = Text(" PAUSED ", style="bold black on yellow") if paused else (
            Text(" OS MEM WAIT ", style="bold white on red") if os_blocked else Text(" ACTIVE ", style="bold black on green")
        )

        bar = Text()
        bar.append_text(state_badge)
        bar.append("  RAM ")
        bar.append(f"[{ram_bar}] ", style="cyan")
        bar.append(f"{res_gb:g}/{sched_gb:g} GB", style="bold white")
        bar.append(f" (of {tot_gb:g} GB)  ")
        bar.append(f"OS Free {free_pct}% [{pressure.upper()}]", style=p_style)
        bar.append("  │  GPU ")
        bar.append(f"{gpu_used}/{gpu_tot}", style=gpu_style)
        if snap.get("colab_enabled"):
            c_used = snap.get("colab_slots_used", 0)
            c_tot = snap.get("colab_slots_total", 1)
            c_gpu = snap.get("colab_default_gpu", "T4")
            c_style = "bold yellow" if c_used >= c_tot else "bold magenta"
            bar.append("  │  Colab ")
            bar.append(f"{c_used}/{c_tot} ({c_gpu})", style=c_style)
        bar.append(f"  │  CPU {cpu:.0f}%")
        bar.append(f"  │  Night {cfg.get('night_window_start', '22:00')}→{cfg.get('night_window_end', '07:00')}", style="dim")
        self.query_one("#summary-bar", Static).update(bar)

        # 2. Active Runs Table
        self.query_one("#running-header", Label).update(f"ACTIVE RUNS ({len(running)})")
        rt = self.query_one("#running-table", DataTable)
        prev_r = rt.cursor_row
        rt.clear()
        for j in running:
            src_txt, src_sty = SOURCE_SHORT.get(j["source"], (j["source"][:4].upper(), "white"))
            prio = j["priority"]
            dev = (j.get("assigned_target") or j.get("target") or "local").upper()
            reloc_req = j.get("relocate_requested_target")
            if reloc_req:
                dev_cell = Text(f"{dev}→{reloc_req.upper()}?", style="bold yellow")
            elif dev == "COLAB":
                dev_cell = Text("COLAB", style="bold magenta")
            else:
                dev_cell = Text("LOCAL", style="dim")
            started = iso_to_dt(j.get("started_at"))
            elap_min = (now - started).total_seconds() / 60.0 if started else 0.0
            act_rss = j.get("actual_rss_gb", 0.0)
            ram_str = "cloud" if dev == "COLAB" else (f"{act_rss:.1f}/{j['memory_gb']:g}G" if act_rss > 0 else f"-/{j['memory_gb']:g}G")
            gpu_label = j.get("colab_gpu") or (cfg.get("colab_default_gpu", "T4") if dev == "COLAB" else "GPU")
            dl_str = format_clock(iso_to_dt(j.get("deadline")), now)
            rt.add_row(
                j["id"],
                j["name"],
                dev_cell,
                Text(src_txt, style=src_sty),
                j["mode"].upper(),
                Text(prio.upper(), style=PRIO_STYLE.get(prio, "white")),
                ram_str,
                Text(gpu_label, style="bold yellow") if j["gpu"] else Text("-", style="dim"),
                f"{format_duration_short(elap_min)} / {format_duration_short(j['est_minutes'])}",
                dl_str,
                key=j["id"],
            )
        if rt.row_count > 0 and prev_r is not None:
            rt.move_cursor(row=min(prev_r, rt.row_count - 1))

        # 3. Ordered Queue Table
        self.query_one("#queue-header", Label).update(
            f"ORDERED QUEUE ({len(queue)})  — priority × deadline slack × est time × memory"
        )
        qt = self.query_one("#queue-table", DataTable)
        prev_q = qt.cursor_row
        qt.clear()
        for entry in queue:
            j = entry["job"]
            src_txt, src_sty = SOURCE_SHORT.get(j["source"], (j["source"][:4].upper(), "white"))
            prio = j["priority"]
            req_t = (j.get("target") or "local").upper()
            plan_t = (entry.get("planned_target") or "local").upper()
            if req_t == "AUTO":
                dev_cell = Text(f"AUTO→{plan_t}", style="magenta" if plan_t == "COLAB" else "dim")
            elif plan_t == "COLAB":
                dev_cell = Text("COLAB", style="bold magenta")
            else:
                dev_cell = Text("LOCAL", style="dim")
            ds = entry.get("deadline_status", "no_deadline")
            badge_txt, badge_sty = DEADLINE_BADGE.get(ds, (ds, "white"))
            if entry.get("will_backfill"):
                badge_txt, badge_sty = "BACKFILL", "bold bright_green"
            eta_s = format_clock(iso_to_dt(entry.get("eta_start")), now)
            eta_e = format_clock(iso_to_dt(entry.get("eta_finish")), now)
            dl_str = format_clock(iso_to_dt(j.get("deadline")), now)
            qt.add_row(
                f"#{entry['rank']}",
                j["id"],
                j["name"],
                dev_cell,
                Text(src_txt, style=src_sty),
                j["mode"].upper(),
                Text(prio.upper(), style=PRIO_STYLE.get(prio, "white")),
                f"{j['memory_gb']:g}G",
                Text(j.get("colab_gpu") or "GPU", style="bold yellow") if j["gpu"] else Text("-", style="dim"),
                format_duration_short(j["est_minutes"]),
                dl_str,
                f"{eta_s}→{eta_e}",
                Text(badge_txt, style=badge_sty),
                f"{entry['score']:.0f} · {entry['score_reason']}",
                key=j["id"],
            )
        if qt.row_count > 0 and prev_q is not None:
            qt.move_cursor(row=min(prev_q, qt.row_count - 1))

        # 4. Recent History Table
        self.query_one("#history-header", Label).update(f"RECENT HISTORY ({len(history)})")
        ht = self.query_one("#history-table", DataTable)
        prev_h = ht.cursor_row
        ht.clear()
        for j in history[:15]:
            src_txt, src_sty = SOURCE_SHORT.get(j["source"], (j["source"][:4].upper(), "white"))
            st = j["status"]
            st_style = {
                "completed": "green",
                "failed": "bold red",
                "cancelled": "yellow",
                "expired": "dim red",
            }.get(st, "white")
            s_dt = iso_to_dt(j.get("started_at"))
            f_dt = iso_to_dt(j.get("finished_at"))
            dur = (f_dt - s_dt).total_seconds() / 60.0 if (s_dt and f_dt) else None
            ht.add_row(
                j["id"],
                j["name"],
                Text(src_txt, style=src_sty),
                j["mode"].upper(),
                Text(st.upper(), style=st_style),
                f"{j.get('peak_rss_gb', 0.0):.1f}G" if j.get("peak_rss_gb") else "-",
                format_duration_short(dur),
                format_clock(f_dt, now),
                j.get("status_reason", ""),
                key=j["id"],
            )
        if ht.row_count > 0 and prev_h is not None:
            ht.move_cursor(row=min(prev_h, ht.row_count - 1))

    # ------------------------------------------------------------------
    # Actions
    # ------------------------------------------------------------------

    def action_refresh_now(self) -> None:
        self._set_notice("Refreshing...")
        self.refresh_data()

    def action_toggle_history(self) -> None:
        self._show_history = not self._show_history
        container = self.query_one("#history-container", Container)
        container.set_class(not self._show_history, "hidden")

    def action_toggle_pause(self) -> None:
        paused = self._last_data.get("snapshot", {}).get("paused", False)
        self._run_client_action(
            lambda: self.client.resume() if paused else self.client.pause(),
            "Resumed scheduling." if paused else "Paused scheduling (running jobs continue).",
        )

    def action_bump_up(self) -> None:
        jid, tbl = self._selected_job_id()
        if not jid or tbl == "history":
            self._set_notice("Select a queued or running item to bump priority.")
            return
        self._run_client_action(
            lambda: self.client.update(jid, priority="up"),
            f"Bumped priority UP for {jid}.",
        )

    def action_bump_down(self) -> None:
        jid, tbl = self._selected_job_id()
        if not jid or tbl == "history":
            self._set_notice("Select a queued or running item to lower priority.")
            return
        self._run_client_action(
            lambda: self.client.update(jid, priority="down"),
            f"Lowered priority for {jid}.",
        )

    def action_move_selected(self) -> None:
        jid, tbl = self._selected_job_id()
        if not jid or tbl == "history":
            self._set_notice("Select a running or queued item to move between local and colab.")
            return
        cur_dev = "local"
        if tbl == "running":
            job = next((j for j in self._last_data.get("running", []) if j["id"] == jid), None)
            if job:
                cur_dev = job.get("assigned_target") or job.get("target") or "local"
        else:
            entry = next((e for e in self._last_data.get("queue", []) if e["job"]["id"] == jid), None)
            if entry:
                cur_dev = entry.get("planned_target") or entry["job"].get("target") or "local"
        dest = "local" if cur_dev == "colab" else "colab"
        self._run_client_action(
            lambda: self.client.move(jid, target=dest, reason="moved from dashboard"),
            f"Requested move for {jid} → {dest}.",
        )

    def action_toggle_defer(self) -> None:
        jid, tbl = self._selected_job_id()
        if not jid or tbl != "queue":
            self._set_notice("Select a queued/deferred item to defer or wake.")
            return
        entry = next((e for e in self._last_data.get("queue", []) if e["job"]["id"] == jid), None)
        if entry and entry["job"]["status"] == "deferred":
            self._run_client_action(
                lambda: self.client.undefer(jid),
                f"Woke {jid} back into tonight's queue.",
            )
        else:
            self._run_client_action(
                lambda: self.client.defer(jid),
                f"Deferred {jid} to tomorrow night.",
            )

    def action_cancel_selected(self) -> None:
        jid, tbl = self._selected_job_id()
        if not jid or tbl == "history":
            self._set_notice("Select a running or queued item to cancel/release.")
            return
        if tbl == "running":
            job = next((j for j in self._last_data.get("running", []) if j["id"] == jid), None)
            if job and job["mode"] == "lease":
                self._run_client_action(
                    lambda: self.client.release(jid, reason="released from dashboard"),
                    f"Released lease {jid}.",
                )
                return
        self._run_client_action(
            lambda: self.client.cancel(jid, reason="cancelled from dashboard"),
            f"Cancelled {jid}.",
        )

    def action_show_details(self) -> None:
        jid, _tbl = self._selected_job_id()
        if not jid:
            self._set_notice("Select an item to view logs/details.")
            return
        self._load_details(jid)

    @work(thread=True)
    def _load_details(self, jid: str) -> None:
        try:
            resp = self.client.logs(jid, tail=120)
            if not resp.get("ok"):
                self.call_from_thread(self._set_notice, resp.get("error", "Failed to fetch details"))
                return
            j = resp["job"]
            lines = [
                f"ID:          {j['id']}",
                f"Name:        {j['name']}",
                f"Source:      {j['source']}   Mode: {j['mode']}   Status: {j['status']}",
                f"Device:      target={j.get('target', 'local')}   assigned={j.get('assigned_target') or '-'}   colab_gpu={j.get('colab_gpu') or '-'}",
                f"Priority:    {j['priority']}   Memory: {j['memory_gb']} GB   GPU: {j['gpu']}",
                f"Est Time:    {format_duration_short(j['est_minutes'])}   Deferrable: {j['deferrable']} (deferred {j['deferred_count']}x)",
                f"Migratable:  {j.get('migratable', False)} (migrations {j.get('migration_count', 0)}x)   Relocate Req: {j.get('relocate_requested_target') or '-'} {j.get('relocate_reason') or ''}".rstrip(),
                f"Deadline:    {j.get('deadline') or '-'}",
                f"Not Before:  {j.get('not_before') or '-'}",
                f"Command:     {j.get('command') or '(interactive lease)'}",
                f"CWD:         {j.get('cwd') or '-'}",
                f"PID:         {j.get('pid') or '-'}   RSS: {j.get('actual_rss_gb', 0):.2f} GB (peak {j.get('peak_rss_gb', 0):.2f} GB)",
                f"Reason:      {j.get('status_reason') or '-'}",
                f"Notes:       {j.get('notes') or '-'}",
            ]
            logs = resp.get("logs", "")
            if logs:
                lines.append("\n--- LOG OUTPUT ---")
                lines.append(logs)
            body = "\n".join(lines)
            self.call_from_thread(self.push_screen, DetailModal(f"{j['id']} · {j['name']}", body))
        except Exception as exc:
            self.call_from_thread(self._set_notice, f"Error: {exc}")

    def action_add_job(self) -> None:
        def on_done(result: dict[str, Any] | None) -> None:
            if not result:
                return
            if result["command"]:
                self._run_client_action(
                    lambda: self.client.submit(
                        name=result["name"],
                        command=result["command"],
                        source="manual",
                        priority=result["priority"],
                        memory_gb=result["memory_gb"],
                        gpu=result["gpu"],
                        target=result["target"],
                        est_minutes=result["est_minutes"],
                        deadline=result["deadline"],
                        deferrable=result["deferrable"],
                    ),
                    f"Submitted job '{result['name']}'.",
                )
            else:
                self._run_client_action(
                    lambda: self.client.acquire_nonblocking_or_wait(
                        name=result["name"],
                        source="manual",
                        priority=result["priority"],
                        memory_gb=result["memory_gb"],
                        gpu=result["gpu"],
                        target=result["target"],
                        est_minutes=result["est_minutes"],
                        deadline=result["deadline"],
                        deferrable=result["deferrable"],
                        wait_seconds=0,
                    ),
                    f"Queued lease '{result['name']}'.",
                )

        self.push_screen(AddJobModal(), on_done)

    @work(thread=True)
    def _run_client_action(self, fn, success_msg: str) -> None:
        try:
            resp = fn()
            if resp.get("ok"):
                self.call_from_thread(self._set_notice, success_msg)
            else:
                self.call_from_thread(self._set_notice, f"Error: {resp.get('error', 'unknown')}")
            data = self.client.status()
            self.call_from_thread(self._apply_status, data)
        except Exception as exc:
            self.call_from_thread(self._set_notice, f"Action failed: {exc}")


def run_dashboard(home: Path | None = None) -> None:
    app = ShedDashboard(home=home)
    app.run()
