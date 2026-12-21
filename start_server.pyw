#!/usr/bin/env python3
"""Double-click to start the GUI server: asks which IP address to listen on, then runs it."""
import ipaddress
import json
import socket
import sys
import webbrowser
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "setup"))
from launcher_common import (APP_DIR, BIG_BUTTON, LogWindow, show_error, tk, ttk, messagebox,
                             use_big_buttons, venv_python)

SETTINGS_PATH = APP_DIR / "config" / "launcher.json"
DEFAULT_PORT = 7860


def local_ips():
    ips = []
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))  # no packet is sent; just picks the outgoing interface
            ips.append(s.getsockname()[0])
    except OSError:
        pass
    try:
        ips += [info[4][0] for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET)]
    except OSError:
        pass
    ips += ["0.0.0.0", "127.0.0.1"]
    return list(dict.fromkeys(ips))


def load_settings():
    try:
        return json.loads(SETTINGS_PATH.read_text())
    except (OSError, ValueError):
        return {}


def url_for(host, port):
    if host == "0.0.0.0":
        host = next((ip for ip in local_ips() if not ip.startswith(("0.", "127."))), "127.0.0.1")
    if ":" in host:
        host = f"[{host}]"
    return f"http://{host}:{port}"


def check_bindable(host, port):
    family = socket.AF_INET6 if ipaddress.ip_address(host).version == 6 else socket.AF_INET
    with socket.socket(family, socket.SOCK_STREAM) as s:
        s.bind((host, port))


if not venv_python().exists():
    show_error("Start server", "The Python environment is not set up yet.\n\n"
                               "Double-click setup_env.pyw first, then try again.")
    sys.exit(1)

root = tk.Tk()
root.title("Start server - FOV-dependent DeepSTORM3D")
settings = load_settings()
ips = local_ips()

form = ttk.Frame(root, padding=16)
form.pack(fill="both", expand=True)
ttk.Label(form, text="IP address the server listens on:").grid(row=0, column=0, sticky="w")
ip_var = tk.StringVar(value=settings.get("host") or ips[0])
ip_box = ttk.Combobox(form, textvariable=ip_var, values=ips, width=28)
ip_box.grid(row=0, column=1, sticky="ew", padx=(8, 0))
ttk.Label(form, text="Port:").grid(row=1, column=0, sticky="w", pady=(8, 0))
port_var = tk.StringVar(value=str(settings.get("port", DEFAULT_PORT)))
ttk.Entry(form, textvariable=port_var, width=10).grid(row=1, column=1, sticky="w", padx=(8, 0), pady=(8, 0))
ttk.Label(form, foreground="gray", justify="left", text=(
    "Pick this machine's network address so other computers can open the GUI.\n"
    "0.0.0.0 = all network interfaces, 127.0.0.1 = this computer only."
)).grid(row=2, column=0, columnspan=2, sticky="w", pady=(10, 0))
form_buttons = ttk.Frame(form)
form_buttons.grid(row=3, column=0, columnspan=2, sticky="e", pady=(14, 0))


def start():
    host = ip_var.get().strip()
    try:
        ipaddress.ip_address(host)
    except ValueError:
        messagebox.showerror("Start server", f"'{host}' is not a valid IP address.")
        return
    try:
        port = int(port_var.get())
        if not 1 <= port <= 65535:
            raise ValueError
    except ValueError:
        messagebox.showerror("Start server", "The port must be a number between 1 and 65535.")
        return
    try:
        check_bindable(host, port)
    except OSError as exc:
        messagebox.showerror("Start server", f"Cannot listen on {host}:{port}.\n\n{exc}\n\n"
                                             "Pick an address of this machine, or a free port.")
        return
    try:
        SETTINGS_PATH.write_text(json.dumps({"host": host, "port": port}))
    except OSError:
        pass
    root.unbind("<Return>")
    form.destroy()
    run_server(host, port)


def run_server(host, port):
    root.title("Server - FOV-dependent DeepSTORM3D")
    win = LogWindow(root, "Server - FOV-dependent DeepSTORM3D")
    url = url_for(host, port)
    open_btn = ttk.Button(win.buttons, text="Open in browser", state="disabled",
                          command=lambda: webbrowser.open(url), style=win.BUTTON_STYLE)
    open_btn.pack(side="left")
    stop_btn = ttk.Button(win.buttons, text="Stop server", command=win.stop, style=win.BUTTON_STYLE)
    stop_btn.pack(side="right")
    # a fresh process each time, so code changes apply and nothing carries over from the last run
    relaunch_btn = ttk.Button(win.buttons, text="Relaunch server", style=win.BUTTON_STYLE,
                              command=lambda: relaunch())

    running_banner = None

    def on_ready(_match):
        nonlocal running_banner
        open_btn.configure(state="normal")
        running_banner = win.banner(f"Server running at {url}\n\nOpen it in a browser on any computer "
                                    "that can reach this machine. Closing this window stops the server.",
                                    kind="info")

    def on_done(rc):
        nonlocal running_banner
        stop_btn.configure(state="disabled")
        open_btn.configure(state="disabled")
        if running_banner is not None:
            running_banner.destroy()
            running_banner = None
        stop_btn.pack_forget()
        relaunch_btn.configure(state="normal")
        relaunch_btn.pack(side="right")
        if win.stopped_by_user or rc == 0:
            win.status.set("Server stopped.")
        else:
            win.status.set(f"The server exited unexpectedly (exit code {rc}); see the log above.")

    def on_close():
        if win.is_running() and not messagebox.askyesno("Server", "Stop the server and close?"):
            return
        win.stop()
        root.destroy()

    def launch():
        win.watch(r"Running on local URL", on_ready)
        win.status.set(f"Starting server on {host}:{port} ...")
        win.run([[venv_python(), "main.py", "--host", host, "--port", str(port)]], on_done)

    def relaunch(tries=20):
        relaunch_btn.configure(state="disabled")
        try:
            check_bindable(host, port)
        except OSError:
            if tries > 0:  # the old process may still be releasing the port
                root.after(500, relaunch, tries - 1)
                return
            relaunch_btn.configure(state="normal")
            win.status.set(f"Port {port} on {host} is still in use; try Relaunch again in a moment.")
            return
        relaunch_btn.pack_forget()
        stop_btn.configure(state="normal")
        stop_btn.pack(side="right")
        win.reset()
        launch()

    root.protocol("WM_DELETE_WINDOW", on_close)
    launch()


use_big_buttons(root)
ttk.Button(form_buttons, text="Cancel", command=root.destroy, style=BIG_BUTTON).pack(side="right")
ttk.Button(form_buttons, text="Start", command=start, style=BIG_BUTTON).pack(side="right", padx=(0, 8))
root.bind("<Return>", lambda _e: start())
root.mainloop()
