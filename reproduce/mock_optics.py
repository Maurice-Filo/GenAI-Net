"""Exercise both optical communication directions with the real Harness and a local model fixture."""
import argparse
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
MODEL = "optics-fixture"
BUDGET = 24400  # Enough for a second communication round at the recorded five-cohort cadence.
ARCHIVE = "CONTEXT/NUMERICAL_ARCHIVE.json"


def scripted_reply(messages):
    """Use the actual read and write tools to hand a two-layer coating between roles."""
    prompt = next(str(m["content"]) for m in messages if m["role"] == "user")
    results = [str(m["content"]) for m in messages if m["role"] == "tool"]
    if "Decider stage" in prompt:
        if not results:
            return "read", {"file_path": "CONTEXT/INDEX.json"}
        feedback = "NUMERICAL_ARCHIVE.json" in results[0]
        if feedback and len(results) == 1:
            return "read", {"file_path": ARCHIVE, "limit": 12}
        if feedback and "entries" not in results[1]:
            raise ValueError("Failed to read the returned numerical archive")
        handoff = "DECIDER_DESIGNS.md"
        read_count = 2 if feedback else 1
    elif "Writer stage" in prompt:
        if not results:
            return "read", {"file_path": "DECIDER_DESIGNS.md"}
        if "90.0" not in results[0] and "91.0" not in results[0]:
            raise ValueError("Failed to read the Decider's proposal")
        feedback = "91.0" in results[0]
        handoff = "FINAL_RESPONSE.json"
        read_count = 1
    else:
        raise ValueError("Unrecognized optical role")
    design = {"materials": ["SiO2", "TiO2"], "thickness_nm": [91.0 if feedback else 90.0, 65.0]}
    text = json.dumps({"candidates": [design]})
    if len(results) == read_count:
        return "write", {"file_path": handoff, "content": text}
    return text


class MockModel(BaseHTTPRequestHandler):
    def do_POST(self):
        try:
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path != "/v1/chat/completions" or request["model"] != MODEL or not request["stream"]:
                raise ValueError("Expected a streaming request to the optical fixture")
            reply = scripted_reply(request["messages"])
        except (ValueError, KeyError, StopIteration) as exc:
            self.send_error(400, str(exc))
            return
        delta = {"role": "assistant"}
        if isinstance(reply, tuple):
            name, args = reply
            delta["tool_calls"] = [{"index": 0, "id": "call_" + uuid4().hex[:12],
                                    "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]
            finish = "tool_calls"
        else:
            delta["content"] = reply
            finish = "stop"
        response_id = "chatcmpl-" + uuid4().hex
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for part, reason in ((delta, None), ({}, finish)):
            chunk = {"id": response_id, "object": "chat.completion.chunk", "model": MODEL,
                     "choices": [{"index": 0, "delta": part, "finish_reason": reason}]}
            self.wfile.write(("data: " + json.dumps(chunk) + "\n\n").encode())
        self.wfile.write(b"data: [DONE]\n\n")


def make_profile(home, port, command):
    home.mkdir(mode=0o700)
    provider = {"displayName": "Optical fixture", "apiKeyEnv": "MOCK_MODEL_KEY", "api": "openai-completions",
                "baseURL": f"http://127.0.0.1:{port}/v1",
                "compat": {"supportsDeveloperRole": False, "maxTokensField": "max_tokens"},
                "models": [{"id": MODEL, "name": MODEL, "contextWindow": 65536, "maxTokens": 4096}]}
    patch = [{"id": "session-title-llm", "disabled": True}, {"id": "session-telemetry-otel", "disabled": True},
             {"id": "llm-pi-ai", "config": {"providers": {"mock": provider}}}]
    (home / "cordis.patch.yml").write_text(json.dumps(patch))
    with os.fdopen(os.open(home / ".credentials.yaml", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as key:
        key.write("MOCK_MODEL_KEY: local-fixture\n")
    subprocess.run([*command, "--profile", "headless", "--dump-config"], cwd=home,
                   env=dict(os.environ, DSH_HOME=str(home)), stdout=subprocess.DEVNULL, check=True)


def verify(run, method):
    summary = json.loads((run / "summary.json").read_text())
    checks = json.loads((run / "execution_check.json").read_text())
    requests = summary["requests"]
    if (summary["status"] != "completed" or summary["request_failures"] or len(requests) < 2
            or not 0 < summary["charged_evaluations"] <= BUDGET or not checks["budget_verified"]
            or checks["validation_issues"] or checks["reference_discrepancies"]):
        raise RuntimeError(f"Search or reference checks failed. Inspect {run}")
    if len(checks["session_ids"]) != 2 * len(requests):
        raise RuntimeError(f"Missing Decider or Writer session records in {run}")
    thicknesses = []
    for index, request in enumerate(requests):
        workspace = Path(request["workspace"])
        actions = [json.loads(line) for line in (workspace / "workspace-tool-access.jsonl").read_text().splitlines()]
        read_archive = any(a["allowed"] and a["name"] == "read" and a["path"] == ARCHIVE for a in actions)
        expected = method == "full" and index > 0
        thickness = json.loads((workspace / "FINAL_RESPONSE.json").read_text())["candidates"][0]["thickness_nm"][0]
        if (read_archive != expected or request["return_context_exposed"] != expected
                or thickness != (91.0 if expected else 90.0) or request["accepted"] != 1
                or request["direct_charged_evaluations"] != 1 or request["refinement_charged_evaluations"] != 404):
            raise RuntimeError(f"Unexpected proposal, refinement or feedback in {workspace}")
        thicknesses.append(thickness)
    return {"rounds": len(requests), "first_layer_nm_by_round": thicknesses,
            "charged_evaluations": summary["charged_evaluations"], "request_failures": summary["request_failures"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New directory for the searches and their evidence")
    args = parser.parse_args()
    command = shlex.split(os.environ.get("RL4CRN_DSH_COMMAND", ""))
    if not command:
        parser.error("Source the pinned Harness installer's env.sh before running this check.")
    if shutil.which("zstd") is None:
        parser.error("Install zstd to read the Harness session journals.")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    home = output / "profile"
    optics = output / "optics"
    cli = [sys.executable, str(ROOT / "reproduce/optics.py")]
    reports = {}
    with ThreadingHTTPServer(("127.0.0.1", 0), MockModel) as server:
        make_profile(home, server.server_port, command)
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            subprocess.run([*cli, "prepare", "--variant", "main", "--output", str(optics), "--model", "mock/" + MODEL,
                            "--dsh-home", str(home), "--evaluations", str(BUDGET)], check=True)
            for method in ("full", "insertion"):
                subprocess.run([*cli, "run", "--output", str(optics), "--target", "dielectric_6", "--seed", "0",
                                "--method", method, "--live"], check=True)
                reports[method] = verify(optics / "targets/dielectric_6/runs" / (method + "-seed-000"), method)
        finally:
            server.shutdown()
            thread.join()
    (output / "verification.json").write_text(json.dumps(reports, indent=2) + "\n")
    print(json.dumps(reports, indent=2))


if __name__ == "__main__":
    main()
