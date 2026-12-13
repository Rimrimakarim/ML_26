"""Launch the private local/LAN room server."""
import argparse
import os
import uvicorn


def launch_background(args):
    import httpx
    import json
    from pathlib import Path
    import subprocess
    import sys
    import time
    root = Path(__file__).resolve().parents[1]
    connect_host = "127.0.0.1" if args.host in ("0.0.0.0", "::") else args.host
    authority = f"[{connect_host}]" if ":" in connect_host else connect_host
    url = f"http://{authority}:{args.port}"
    try:
        httpx.get(url + "/health", timeout=1)
    except httpx.RequestError:
        pass
    else:
        raise SystemExit(f"Port {args.port} already responds; keep the existing server or select another port.")
    runtime = root / "results/server_runtime"
    runtime.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, "-u", "-m", "backend", "--host", args.host, "--port", str(args.port)]
    if args.checkpoint:
        command.extend(["--checkpoint", args.checkpoint])
    if args.automated_qa:
        command.append("--automated-qa")
    log_path = runtime / f"port_{args.port}.log"
    with log_path.open("a") as log:
        process = subprocess.Popen(command, cwd=root, stdin=subprocess.DEVNULL, stdout=log,
                                   stderr=subprocess.STDOUT, start_new_session=True)
    try:
        for _ in range(100):
            if process.poll() is not None:
                raise RuntimeError(f"Server failed to start; inspect {log_path}")
            try:
                response = httpx.get(url + "/health", timeout=.5)
                if response.status_code == 200 and response.json().get("status") == "ok":
                    state = {"pid": process.pid, "url": url, "model": response.json()["model"], "log": str(log_path)}
                    (runtime / f"port_{args.port}.json").write_text(json.dumps(state, indent=2) + "\n")
                    print(json.dumps(state, indent=2))
                    return
            except httpx.RequestError:
                pass
            time.sleep(.1)
        raise RuntimeError(f"Server readiness timed out; inspect {log_path}")
    except BaseException:
        if process.poll() is None:
            process.terminate()
            process.wait(timeout=10)
        raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--checkpoint")
    p.add_argument("--automated-qa", action="store_true", help="Exclude all matches from human evaluation")
    p.add_argument("--background", action="store_true", help="Detach and wait for health readiness; log under results/server_runtime")
    args = p.parse_args()
    if args.background:
        if not 1 <= args.port <= 65535:
            p.error("Background server needs a fixed port between 1 and 65535")
        launch_background(args)
        return
    if args.checkpoint:
        os.environ["SPLENDOR_CHECKPOINT"] = args.checkpoint
    if args.automated_qa:
        os.environ["SPLENDOR_AUTOMATED_QA"] = "1"
        os.environ["SPLENDOR_MATCH_LOGS"] = "results/automated_browser_qa"
    uvicorn.run("backend.main:app", host=args.host, port=args.port)


if __name__ == "__main__":
    main()
