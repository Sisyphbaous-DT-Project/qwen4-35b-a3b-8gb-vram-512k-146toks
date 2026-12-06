"""把 Windows 本机的 TCP 连接转发给 WSL 本机里的 Strata。"""

import os
import socket
import socketserver
import subprocess
import sys
import threading
from pathlib import Path

from qwen4_loopback_ports import MODEL_PORT, WINDOWS_PORT

CHUNK = 65536


def write_all(fd, data):
    pending = memoryview(data)
    while pending:
        pending = pending[os.write(fd, pending):]


def relay_in_wsl():
    with socket.create_connection(("::1", MODEL_PORT), timeout=10) as model:
        model.settimeout(None)

        def upload():
            try:
                while data := os.read(0, CHUNK):
                    model.sendall(data)
            except OSError:
                pass
            finally:
                try:
                    model.shutdown(socket.SHUT_WR)
                except OSError:
                    pass

        threading.Thread(target=upload, daemon=True).start()
        while data := model.recv(CHUNK):
            write_all(1, data)


class LocalServer(socketserver.ThreadingTCPServer):
    daemon_threads = True


class Connection(socketserver.BaseRequestHandler):
    def handle(self):
        with subprocess.Popen(
            self.server.command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            creationflags=subprocess.CREATE_NO_WINDOW,
            bufsize=0,
        ) as relay:

            def upload():
                input_fd = relay.stdin.fileno()
                try:
                    while data := self.request.recv(CHUNK):
                        write_all(input_fd, data)
                except OSError:
                    pass
                finally:
                    relay.stdin.close()

            threading.Thread(target=upload, daemon=True).start()
            try:
                while data := os.read(relay.stdout.fileno(), CHUNK):
                    self.request.sendall(data)
            except OSError:
                pass
            finally:
                if relay.poll() is None:
                    relay.terminate()


def main():
    if sys.argv[1:] == ["--wsl"]:
        relay_in_wsl()
        return
    if len(sys.argv) != 2:
        raise SystemExit("指定 WSL 发行版名。")
    wsl = [str(Path(os.environ["SystemRoot"]) / "System32/wsl.exe"), "-d", sys.argv[1], "--exec"]
    script = str(Path(__file__).resolve())
    # WSL 直接运行脚本，HTTP 字节走标准输入输出，避开两边的回环路由差异。
    wsl_script = subprocess.check_output(
        [*wsl, "wslpath", "-a", script], encoding="utf-8", errors="strict"
    ).strip()
    with LocalServer(("127.0.0.1", WINDOWS_PORT), Connection) as server:
        server.command = [*wsl, "python3", "-B", "-u", wsl_script, "--wsl"]
        server.serve_forever()


if __name__ == "__main__":
    main()
