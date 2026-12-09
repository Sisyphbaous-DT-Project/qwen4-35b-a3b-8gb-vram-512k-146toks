"""在 Windows 上启动 WSL Qwen4 日用档和本机 TCP 转发。"""

import argparse
import json
import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from qwen4_loopback_ports import MODEL_PORT, WINDOWS_PORT


REPO = Path(__file__).resolve().parent.parent
MODEL_VARIANTS = {
    "reviewed": {
        "model": "Qwen4-35B-A3B-UD-IQ4_XS-DFlash2-512K",
        "profile": "run-q4-512k.json",
        "label": "普通审查版",
    },
    "sc117": {
        "model": "Qwen4-35B-A3B-SC117-UD-IQ4_XS-DFlash2-512K-Vision",
        "profile": "run-q4-sc117-512k-vision.json",
        "label": "SC117 无审查版",
    },
}
CONTEXT = 524288
WINDOWS_URL = f"http://127.0.0.1:{WINDOWS_PORT}/v1"
WSL_URL = f"http://[::1]:{MODEL_PORT}"
HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def get_json(url, key, timeout=3):
    headers = {"Authorization": f"Bearer {key}", "Connection": "close"}
    with HTTP.open(urllib.request.Request(url, headers=headers), timeout=timeout) as response:
        return json.load(response)


def model_state(key):
    try:
        return get_json(WSL_URL + "/health", key)
    except (OSError, ValueError):
        return None


def model_ready(key, model):
    health = model_state(key)
    if health is None:
        return False
    return (
        health.get("loaded") is True
        and health.get("model") == model
        and health.get("max_context") == CONTEXT
    )


def start_model(args):
    import fcntl

    variant = MODEL_VARIANTS[args.variant]
    key = sys.stdin.readline().strip()
    runtime = Path(args.model_root) / "runtime"
    runtime.mkdir(parents=True, exist_ok=True)
    log = runtime / f"qwen4-{args.variant}-512k.stdout.log"
    process = None
    health = model_state(key)
    if health and health.get("loaded") is True and health.get("model") != variant["model"]:
        raise RuntimeError(f"当前服务运行的是 {health['model']}，停止该服务后再切换到{variant['label']}")
    with (runtime / ".qwen4-512k.lock").open("a+b") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            pass
        else:
            if not model_ready(key, variant["model"]):
                env = dict(os.environ, STRATA_ROOT=args.strata_root, MODEL_ROOT=args.model_root,
                           CUDA_ROOT=args.cuda_root, STRATA_API_KEY=key)
                env["PATH"] = f"{REPO / '.venv/bin'}:{env['PATH']}"
                with log.open("ab", buffering=0) as output:
                    process = subprocess.Popen(
                        ["bash", str(REPO / "scripts/serve.sh"),
                         str(REPO / "profiles" / variant["profile"]), "--host", "::1",
                         "--ready-file", str(runtime / f"qwen4-{args.variant}-512k-ready.json")],
                        env=env, stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT,
                        start_new_session=True, pass_fds=(lock.fileno(),),
                    )
                print(f"正在加载{variant['label']}。", flush=True)

    deadline = time.monotonic() + 240
    while time.monotonic() < deadline:
        health = model_state(key)
        if health and health.get("loaded") is True and health.get("model") != variant["model"]:
            raise RuntimeError(f"当前服务运行的是 {health['model']}，停止该服务后再切换到{variant['label']}")
        if model_ready(key, variant["model"]):
            return
        if process is not None and process.poll() is not None:
            break
        time.sleep(1)
    raise RuntimeError(f"请查看引擎启动日志 {log}")


def start_relay(distro):
    try:
        with socket.create_connection(("127.0.0.1", WINDOWS_PORT), timeout=1):
            return
    except OSError:
        pass
    subprocess.Popen(
        [str(Path(sys.executable).with_name("pythonw.exe")),
         str(Path(__file__).with_name("qwen4-loopback.py")), distro],
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        creationflags=(subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP |
                       subprocess.CREATE_NO_WINDOW),
    )


def start_windows(args):
    variant = MODEL_VARIANTS[args.variant]
    key = os.environ.get("STRATA_API_KEY", "").strip()
    if not key:
        raise RuntimeError("请设置 STRATA_API_KEY")
    wsl = ["wsl.exe", "-d", args.distro, "--exec"]
    script = subprocess.check_output(
        [*wsl, "wslpath", "-a", str(Path(__file__).resolve())], encoding="utf-8", timeout=30,
    ).strip()
    start_relay(args.distro)
    subprocess.run(
        [*wsl, "python3", "-B", "-u", script, "--wsl", args.distro, args.strata_root,
         args.model_root, args.cuda_root, "--variant", args.variant],
        input=key + "\n", encoding="utf-8", check=True, timeout=270,
    )

    for _ in range(8):
        try:
            models = get_json(WINDOWS_URL + "/models", key, timeout=4)["data"]
            if any(model["id"] == variant["model"] and model["context_length"] == CONTEXT for model in models):
                print(f"{variant['label']} + 512K 全池热晋（K8V4）已就绪：{WINDOWS_URL}，模型 {variant['model']}")
                return
        except (OSError, ValueError, KeyError):
            pass
        time.sleep(1)
    raise RuntimeError(f"请检查本机入口 {WINDOWS_URL} 与使用的密钥")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("distro")
    parser.add_argument("strata_root")
    parser.add_argument("model_root")
    parser.add_argument("cuda_root", nargs="?", default="/usr/local/cuda-13.2")
    parser.add_argument("--variant", choices=MODEL_VARIANTS, default="reviewed")
    parser.add_argument("--wsl", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    try:
        if args.wsl:
            start_model(args)
        else:
            start_windows(args)
    except (OSError, KeyError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        print(f"启动失败：{error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
