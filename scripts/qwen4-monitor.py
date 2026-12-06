"""显示本机 Strata 的实时速度与已完成请求的耗时。"""

import argparse
import json
import os
import sys
import time
import tomllib
import urllib.request
from datetime import datetime
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

from qwen4_loopback_ports import WINDOWS_PORT


def connection():
    key = os.environ.get("STRATA_API_KEY")
    if key:
        provider = {"base_url": f"http://127.0.0.1:{WINDOWS_PORT}/v1", "api_key": key}
    else:
        path = Path.home() / ".kimi-code" / "config.toml"
        with path.open("rb") as handle:
            provider = tomllib.load(handle)["providers"]["local-qwen4"]
    url = urlsplit(provider["base_url"].rstrip("/"))
    if url.scheme != "http" or url.hostname not in {"127.0.0.1", "::1", "localhost"} or url.path != "/v1":
        raise ValueError("请先核对 Kimi Code 的本机直连地址")
    return urllib.request.Request(
        urlunsplit((url.scheme, url.netloc, "/metrics", "all=1", "")),
        headers={"Authorization": "Bearer " + provider["api_key"]},
    )


def quantity(number, suffix="", digits=0):
    return "—" if number is None else f"{number:,.{digits}f}{suffix}"


def throughput(tokens, milliseconds):
    if tokens is None or not milliseconds:
        return None
    return tokens * 1000 / milliseconds


def format_request(row):
    stamp = datetime.fromtimestamp(row["time"]).strftime("%H:%M:%S")
    prompt = row.get("prompt_tokens")
    cached = row.get("reused")
    to_read = row.get("prompt_read")
    prefill = row.get("prompt_ms")
    decode = row.get("decode_ms")
    hit = 100 * cached / prompt if prompt and cached is not None else None
    return (
        f"[{stamp}] TTFT {quantity(row.get('first_engine_token_s'), ' s', 3)}"
        f" │ 生成 {quantity(row.get('decode_tok_s'), ' t/s', 1)}"
        f" │ 读入 {quantity(prefill / 1000 if prefill is not None else None, ' s', 3)}"
        f" @ {quantity(throughput(to_read, prefill), ' t/s', 1)}\n"
        f"  输入 {quantity(prompt)} │ 缓存 {quantity(cached)} ({quantity(hit, '%', 2)})"
        f" │ 新读 {quantity(to_read)} │ 输出 {quantity(row.get('output_tokens'))}"
        f" │ 生成耗时 {quantity(decode / 1000 if decode is not None else None, ' s', 3)}"
        f" │ 总耗时 {quantity(row.get('duration_s'), ' s', 1)}"
        f" │ 草稿通过 {quantity(row.get('drafts_accepted'))}/{quantity(row.get('drafts_offered'))}"
        f" │ {row.get('finish', '—')}"
    )


def format_live(live):
    labels = {
        "idle": "空闲",
        "reading": "读入",
        "generating": "生成",
        "loading": "加载",
    }
    state = labels.get(live.get("state"), live.get("state", "未知"))
    parts = [f"实时 {state}", f"排队 {live.get('queued') or 0}"]
    if live.get("prompt_read") is not None:
        parts.append(f"已读 {quantity(live['prompt_read'])}/{quantity(live.get('prompt_total'))}")
    if live.get("prefill_tok_s_mean"):
        parts.append(f"读入均速 {quantity(live['prefill_tok_s_mean'], ' t/s', 1)}")
    if live.get("tok_s") is not None:
        parts.append(f"当前 {quantity(live['tok_s'], ' t/s', 1)}")
    if live.get("tok_s_mean") is not None:
        parts.append(f"平均 {quantity(live['tok_s_mean'], ' t/s', 1)}")
    if live.get("generated") is not None:
        parts.append(f"已生成 {quantity(live['generated'])}")
    if live.get("elapsed_s") is not None:
        parts.append(quantity(live["elapsed_s"], " s", 1))
    return " │ ".join(parts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--once", action="store_true", help="刷新一次后退出")
    parser.add_argument("--history", type=int, default=5, help="启动时显示最近几条完成请求")
    parser.add_argument("--interval", type=float, default=0.5, help="刷新间隔，单位为秒")
    args = parser.parse_args()
    if args.interval <= 0 or args.history < 0:
        parser.error("刷新间隔需要大于零，历史条数需要大于等于零")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    try:
        request = connection()
    except (OSError, ValueError, KeyError) as error:
        print(f"读取本机直连配置失败：{type(error).__name__}", file=sys.stderr)
        return 1
    http = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    seen = set()
    first = True
    width = 0
    print("Qwen4 本机监控 │ TTFT 含本机排队与读入 │ Ctrl+C 退出")
    try:
        while True:
            try:
                with http.open(request, timeout=4) as response:
                    metrics = json.load(response)
            except (OSError, ValueError) as error:
                code = getattr(error, "code", None)
                print("\r" + " " * width + "\r", end="")
                print(f"读取监控数据：{f'HTTP {code}' if code else type(error).__name__}", flush=True)
                width = 0
                if args.once or code in {401, 403}:
                    return 1
                time.sleep(max(1, args.interval))
                continue
            rows = metrics.get("requests") or []
            candidates = rows[:args.history] if first else rows
            fresh = [row for row in reversed(candidates) if row["id"] not in seen]
            if fresh:
                print("\r" + " " * width + "\r", end="")
                print("\n".join(format_request(row) for row in fresh), flush=True)
                width = 0
            seen = {row["id"] for row in rows}
            live = format_live(metrics.get("live") or {})
            print("\r" + " " * width + "\r" + live, end="\n" if args.once else "", flush=True)
            width = 2 * len(live)
            first = False
            if args.once:
                return 0
            time.sleep(args.interval)
    except KeyboardInterrupt:
        print()
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
