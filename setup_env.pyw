#!/usr/bin/env python3
"""Double-click once to create the project's virtual environment and install its requirements."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "setup"))
from launcher_common import (APP_DIR, IS_WINDOWS, SHORT_VENV_DIR, VENV_DIR, LogWindow,
                             console_python, enable_long_paths, long_paths_enabled, show_error,
                             tk, ttk, messagebox, venv_dir, venv_path_too_long, python_in)

if sys.version_info < (3, 10):
    show_error("Setup", f"Python 3.10 or newer is required (this is {sys.version.split()[0]}).")
    sys.exit(1)



def ask_long_path_fix(root) -> str:
    """Modal choice: 'enable', 'short' or 'cancel'."""
    choice = {"value": "cancel"}
    dlg = tk.Toplevel(root)
    dlg.title("Windows path length limit")
    dlg.resizable(False, False)
    msg = (f"This project is in a deep folder:\n{APP_DIR}\n\n"
           "Installing its packages here creates file paths longer than 260 characters, which "
           "Windows rejects unless long-path support is turned on, so setup would fail.\n\n"
           "How do you want to continue?")
    ttk.Label(dlg, text=msg, wraplength=520, justify="left", padding=(14, 12)).pack(fill="x")
    frame = ttk.Frame(dlg, padding=(14, 0, 14, 14))
    frame.pack(fill="x")

    def pick(value):
        choice["value"] = value
        dlg.destroy()

    for value, text in [("enable", "Enable Windows' long path support (requires admin)"),
                        ("short", f"Create the environment in a short path (outside the project):\n{SHORT_VENV_DIR}"),
                        ("cancel", "Cancel")]:
        ttk.Button(frame, text=text, command=lambda v=value: pick(v)).pack(fill="x", pady=3, ipady=4)
    dlg.protocol("WM_DELETE_WINDOW", lambda: pick("cancel"))
    # not transient(root): root is withdrawn here, and a withdrawn parent hides its transients
    dlg.attributes("-topmost", True)
    dlg.focus_force()
    dlg.grab_set()
    root.wait_window(dlg)
    return choice["value"]


root = tk.Tk()
win = LogWindow(root, "Setup - FOV-dependent DeepSTORM3D")
close_btn = ttk.Button(win.buttons, text="Close", command=root.destroy, state="disabled",
                       style=win.BUTTON_STYLE)
close_btn.pack(side="right")

target = venv_dir()
if (IS_WINDOWS and target == VENV_DIR and venv_path_too_long(VENV_DIR)
        and not long_paths_enabled()):
    root.withdraw()
    while True:
        choice = ask_long_path_fix(root)
        if choice == "enable":
            if enable_long_paths():
                break
            messagebox.showwarning("Setup", "Long path support is still off (the admin prompt was "
                                   "declined or failed). Pick another option.")
        elif choice == "short":
            target = SHORT_VENV_DIR
            break
        else:
            root.destroy()
            sys.exit(0)
    root.deiconify()

python = python_in(target)
steps = []
if not python.exists():
    steps.append([console_python(), "-m", "venv", target])
steps += [
    [python, "-m", "pip", "install", "--upgrade", "pip"],
    [python, "-m", "pip", "install", "-r", APP_DIR / "requirements.txt"],
]


def on_done(rc):
    close_btn.configure(state="normal")
    if rc == 0:
        win.status.set("")
        tk.Label(root, text="\u2714  Setup completed successfully!\n\n"
                            "Close this window and double-click start_server.pyw to run the server.",
                 font=("Segoe UI", 18, "bold"), fg="white", bg="#2e7d32", justify="center",
                 padx=20, pady=24).pack(fill="x", padx=10, pady=(0, 10), before=win.text)
    else:
        win.status.set(f"Setup failed (exit code {rc}); see the log above. On Debian/Ubuntu, "
                       "creating the environment needs: sudo apt install python3-venv")


def on_close():
    if win.is_running() and not messagebox.askyesno("Setup", "Setup is still running. Cancel it?"):
        return
    win.stop()
    root.destroy()


root.protocol("WM_DELETE_WINDOW", on_close)
win.status.set(f"Installing into {target} - this can take several minutes...")
win.run(steps, on_done)
root.mainloop()
