#!/usr/bin/env python3
"""Double-click once to create Phase_Retrieval_stand_alone/.venv and install its requirements."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "setup"))
from launcher_common import (APP_DIR, VENV_DIR, LogWindow, console_python, show_error,
                             tk, ttk, messagebox, venv_python)

if sys.version_info < (3, 10):
    show_error("Setup", f"Python 3.10 or newer is required (this is {sys.version.split()[0]}).")
    sys.exit(1)

root = tk.Tk()
win = LogWindow(root, "Setup - FOV-dependent DeepSTORM3D")
close_btn = ttk.Button(win.buttons, text="Close", command=root.destroy, state="disabled")
close_btn.pack(side="right")

steps = []
if not venv_python().exists():
    steps.append([console_python(), "-m", "venv", VENV_DIR])
steps += [
    [venv_python(), "-m", "pip", "install", "--upgrade", "pip"],
    [venv_python(), "-m", "pip", "install", "-r", APP_DIR / "requirements.txt"],
]


def on_done(rc):
    close_btn.configure(state="normal")
    if rc == 0:
        win.status.set("Setup complete. Close this window and double-click start_server.pyw.")
    else:
        win.status.set(f"Setup failed (exit code {rc}); see the log above. On Debian/Ubuntu, "
                       "creating the environment needs: sudo apt install python3-venv")


def on_close():
    if win.is_running() and not messagebox.askyesno("Setup", "Setup is still running. Cancel it?"):
        return
    win.stop()
    root.destroy()


root.protocol("WM_DELETE_WINDOW", on_close)
win.status.set(f"Installing into {VENV_DIR} - this can take several minutes...")
win.run(steps, on_done)
root.mainloop()
