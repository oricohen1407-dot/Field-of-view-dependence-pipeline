"""Shared pieces of the double-click launchers (setup_env.pyw, start_server.pyw). Stdlib only:
these run on the system Python, before the project's virtual environment exists."""
import codecs
import hashlib
import os
import re
import signal
import subprocess
import sys
import threading
import queue
from pathlib import Path

try:
    import tkinter as tk
    from tkinter import messagebox, ttk
    from tkinter.scrolledtext import ScrolledText
except ImportError:
    sys.stderr.write("tkinter is missing. On Debian/Ubuntu: sudo apt install python3-tk\n")
    sys.exit(1)

REPO_DIR = Path(__file__).resolve().parent.parent
APP_DIR = REPO_DIR / "Phase_Retrieval_stand_alone"
VENV_DIR = APP_DIR / ".venv"
IS_WINDOWS = os.name == "nt"
# fallback for Windows without long-path support; one per checkout, keyed by its location
SHORT_VENV_DIR = (Path(os.environ.get("LOCALAPPDATA", Path.home())) / "fovds3d"
                  / f"venv-{hashlib.sha1(str(REPO_DIR).lower().encode()).hexdigest()[:8]}")
LONGEST_VENV_FILE = 140  # longest file path inside the installed venv (a PyTorch header)
WIN_MAX_PATH = 260
LONG_PATHS_KEY = r"SYSTEM\CurrentControlSet\Control\FileSystem"


def python_in(venv: Path) -> Path:
    return venv / ("Scripts/python.exe" if IS_WINDOWS else "bin/python")


def venv_dir() -> Path:
    """The short-path venv, once setup has created it there, else the in-project one."""
    return SHORT_VENV_DIR if IS_WINDOWS and python_in(SHORT_VENV_DIR).exists() else VENV_DIR


def venv_python() -> Path:
    return python_in(venv_dir())


def long_paths_enabled() -> bool:
    if not IS_WINDOWS:
        return True
    import winreg
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, LONG_PATHS_KEY) as key:
            return winreg.QueryValueEx(key, "LongPathsEnabled")[0] == 1
    except OSError:
        return False


def venv_path_too_long(venv: Path) -> bool:
    return len(str(venv)) + 1 + LONGEST_VENV_FILE >= WIN_MAX_PATH


def enable_long_paths() -> bool:
    """Sets LongPathsEnabled=1 through a UAC prompt; True if the setting is now on."""
    args = f"add HKLM\\{LONG_PATHS_KEY} /v LongPathsEnabled /t REG_DWORD /d 1 /f"
    subprocess.run(["powershell", "-NoProfile", "-Command",
                    f"Start-Process reg.exe -Verb RunAs -Wait -WindowStyle Hidden -ArgumentList '{args}'"],
                   capture_output=True, creationflags=subprocess.CREATE_NO_WINDOW)
    return long_paths_enabled()


def console_python() -> str:
    # pythonw.exe (what double-clicking a .pyw uses on Windows) has no stdout to stream
    exe = Path(sys.executable)
    if exe.stem.lower().startswith("pythonw"):
        candidate = exe.with_name(exe.name.lower().replace("pythonw", "python", 1))
        if candidate.exists():
            return str(candidate)
    return sys.executable


BIG_BUTTON = "Big.TButton"


def use_big_buttons(root: tk.Tk):
    ttk.Style(root).configure(BIG_BUTTON, font=("Segoe UI", 13), padding=(20, 10))


def show_error(title: str, message: str):
    root = tk.Tk()
    root.withdraw()
    messagebox.showerror(title, message)
    root.destroy()


class LogWindow:
    """Runs commands one after another and streams their output into a scrolling text box."""
    MAX_LINES = 3000
    BUTTON_STYLE = BIG_BUTTON  # for the buttons callers add to self.buttons

    def __init__(self, root: tk.Tk, title: str):
        self.root = root
        root.title(title)
        root.minsize(700, 400)
        self.status = tk.StringVar(value="")
        ttk.Label(root, textvariable=self.status, padding=(10, 8), wraplength=900,
                  justify="left").pack(fill="x")
        self.text = ScrolledText(root, height=30, width=110, state="disabled",
                                 font=("Courier", 9))
        self.text.pack(fill="both", expand=True, padx=10)
        self.buttons = ttk.Frame(root, padding=10)
        use_big_buttons(root)
        self.buttons.pack(fill="x")
        self.proc = None
        self.stopped_by_user = False
        self._queue = queue.Queue()
        self._overwrite = False
        self._recent = ""
        self._watchers = []
        root.after(100, self._poll)

    BANNER_COLORS = {"ok": "#2e7d32", "error": "#c62828", "info": "#1565c0"}

    def banner(self, text: str, kind: str) -> tk.Label:
        """Large coloured message above the log; kind is 'ok', 'error' or 'info'."""
        self.status.set("")
        label = tk.Label(self.root, text=text, font=("Segoe UI", 18, "bold"), fg="white",
                         bg=self.BANNER_COLORS[kind], justify="center", wraplength=900,
                         padx=20, pady=24)
        label.pack(fill="x", padx=10, pady=(0, 10), before=self.text)
        return label

    def watch(self, pattern: str, callback):
        """Call callback(match) once, the first time pattern appears in the output."""
        self._watchers.append([re.compile(pattern), callback])

    def run(self, steps, on_done, cwd=APP_DIR):
        """steps: list of argv lists; on_done(return_code) runs on the Tk thread afterwards."""
        threading.Thread(target=self._worker, args=(steps, on_done, cwd), daemon=True).start()

    def stop(self):
        proc = self.proc
        if proc is None or proc.poll() is not None:
            return
        self.stopped_by_user = True
        # kill the whole tree: training/inference may have spawned data-loader worker processes
        if IS_WINDOWS:
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)],
                           capture_output=True, creationflags=subprocess.CREATE_NO_WINDOW)
        else:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass

    def reset(self):
        """Clears the log and per-run state before running again in the same window."""
        self.stopped_by_user = False
        self._overwrite = False
        self._recent = ""
        self._watchers = []
        self.text.configure(state="normal")
        self.text.delete("1.0", "end")
        self.text.configure(state="disabled")

    def is_running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def _worker(self, steps, on_done, cwd):
        env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONUTF8="1")
        extra = ({"creationflags": subprocess.CREATE_NO_WINDOW} if IS_WINDOWS
                 else {"start_new_session": True})
        rc = 0
        for cmd in steps:
            self._queue.put(("text", "> " + " ".join(str(c) for c in cmd) + "\n"))
            try:
                self.proc = subprocess.Popen([str(c) for c in cmd], cwd=str(cwd), env=env,
                                             stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                             stderr=subprocess.STDOUT, **extra)
            except OSError as exc:
                self._queue.put(("text", f"Could not start: {exc}\n"))
                rc = 1
                break
            decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
            while True:
                chunk = self.proc.stdout.read1(4096)
                if not chunk:
                    break
                self._queue.put(("text", decoder.decode(chunk)))
            rc = self.proc.wait()
            if rc != 0:
                break
        self._queue.put(("done", (on_done, rc)))

    def _poll(self):
        try:
            while True:
                kind, payload = self._queue.get_nowait()
                if kind == "text":
                    self._append(payload)
                else:
                    on_done, rc = payload
                    on_done(rc)
        except queue.Empty:
            pass
        self.root.after(100, self._poll)

    def _append(self, chunk: str):
        at_bottom = self.text.yview()[1] >= 0.999
        self.text.configure(state="normal")
        # a lone \r (progress bars) rewrites the current line instead of adding a new one
        for part in re.split(r"(\r\n|\n|\r)", chunk):
            if part in ("\r\n", "\n"):
                self.text.insert("end", "\n")
                self._overwrite = False
            elif part == "\r":
                self._overwrite = True
            elif part:
                if self._overwrite:
                    self.text.delete("end-1c linestart", "end-1c")
                    self._overwrite = False
                self.text.insert("end", part)
        n_lines = int(self.text.index("end-1c").split(".")[0])
        if n_lines > self.MAX_LINES:
            self.text.delete("1.0", f"{n_lines - self.MAX_LINES}.0")
        self.text.configure(state="disabled")
        if at_bottom:
            self.text.see("end")

        self._recent = (self._recent + chunk)[-2000:]
        for watcher in list(self._watchers):
            match = watcher[0].search(self._recent)
            if match:
                self._watchers.remove(watcher)
                watcher[1](match)
