# Set up the Harness for model-assisted searches

The Harness runs the Decider and Writer roles for each proposal round. The Python client starts both roles automatically. You can skip this guide for [offline reproduction](../README.md#reproduce-the-paper-offline) and numerical searches without an LLM.

## Install the runtime

Start in the repository root after completing the [search environment setup](../README.md#search-environment-setup). Use Linux with Bash, Python 3, `curl`, `tar`, `xz` and `sha256sum`. Agent tools need Bubblewrap (`bwrap`) with user namespaces enabled. Optical searches also use `zstd` to read session journals.

```bash
source .venv-search/bin/activate
bwrap --ro-bind / / --dev /dev --proc /proc --unshare-user --unshare-pid /bin/true
bash tools/install_harness.sh --no-gui --skip-api-key
source "$HOME/.local/share/genainet/env.sh"
```

If the Bubblewrap check reports `Operation not permitted`, ask the host administrator about namespace support. The installer needs internet access and makes no model requests. It installs Node 24 locally if needed and uses pnpm 11.7.0 with the [bundled lockfile](harness-runtime/pnpm-lock.yaml) for `@deepseek-ai/dsh@0.1.0-rc.8`. Building native dependencies may require a C/C++ toolchain if prebuilt binaries are unavailable.

In each new terminal, activate the search environment and source `env.sh` again. The installer prints the paths to use if you choose a custom `--prefix` or `--config-dir`.

## Check the setup without an API key

Prepare an RPA request and inspect the generated configuration without calling a model.

```bash
python tools/check_harness_setup.py --dsh-home "$GENAI_DSH_HOME" --backend deepseek
```

The command writes `setup.json` and `harness.patch.yml` in the directory it prints. This checks local preparation. It cannot verify provider credentials or account balance.

To exercise the real Harness and numerical optimizer with scripted responses from a local server, run the optical test. Use a new output directory for each run.

```bash
python reproduce/mock_optics.py --output results/mock-optics
```

The test runs full duplex and insertion only for at least two rounds each, with a ceiling of 24,400 charged evaluations per search. Both settings refine proposals. Only full duplex reads the returned archive in later rounds. See `results/mock-optics/verification.json` for round counts, thickness choices and evaluations.

## Use hosted DeepSeek

To enter a key privately, run the installer again in an interactive terminal.

```bash
bash tools/install_harness.sh --no-gui
source "$HOME/.local/share/genainet/env.sh"
```

The installer preserves existing settings and prompts only if the credentials file is absent. By default it stores the key in `~/.config/genainet-dsh/.credentials.yaml` with owner-only permissions. Keep credentials outside the repository.

**The following command sends billable requests.** It runs one RPA batch with DeepSeek Flash and evaluates the returned proposal.

```bash
python tools/check_harness_setup.py \
  --dsh-home "$GENAI_DSH_HOME" --backend deepseek \
  --model deepseek-v4-flash --candidates 1 --role-timeout 900 --live
```

Inspect `summary.json` for completed roles, returned proposals and valid evaluations. If the batch fails, see `failure.json` and the logs in `workspaces/`. Proposal quality and connection status are separate checks.

## Use a local model server

Start an OpenAI-compatible server that supports tool calls. See the [bundled Qwen deployment instructions](../README.md#hosted-and-local-model-inference). Keep the server running during the search. If it listens on port 8000 on another machine, replace the SSH destination below and keep the tunnel open in a second terminal.

```bash
ssh -N -L 18081:127.0.0.1:8000 YOUR_USER@YOUR_GPU_HOST
```

For a server on the same machine, use its local port directly. The check below assumes an unauthenticated loopback endpoint. Set the model name to the exact identifier returned by `/models`.

```bash
export GENAI_LLM_URL=http://127.0.0.1:18081/v1
curl --fail --silent --show-error "$GENAI_LLM_URL/models" | python -m json.tool
export GENAI_LLM_MODEL='REPLACE_WITH_THE_SERVED_MODEL_ID'
python tools/check_harness_setup.py \
  --dsh-home "$GENAI_DSH_HOME" --backend local \
  --endpoint "$GENAI_LLM_URL" --model "$GENAI_LLM_MODEL" \
  --context-window 32768 --max-output-tokens 4096 --reasoning high
```

Append `--candidates 1 --role-timeout 3600 --live` to the Python command to send a test batch. The example uses smaller token limits for a connection check. The paper’s Qwen runs used a 262,144-token context, a 131,072-token output cap and high reasoning effort. The local adapter assumes the Qwen tool and thinking format.

## Launch a search

The checks above leave your search settings unchanged. Configure the provider, endpoint, limits and credentials in the Harness headless profile before launching. Use `--model PROVIDER/MODEL` to select a configured route and `--dsh-home PATH` to select its profile directory. The local check’s environment variables only supply arguments to the check.

```bash
python reproduce/launch.py rpa-full --prepare-only
```

Review `settings.json` in the printed directory. Once Julia and the model are ready, omit `--prepare-only` to start this search. See [preset examples](../README.md#choose-a-preset-and-edit-its-settings) for other experiments.

## Optional web interface

Run `"$HOME/.local/share/genainet/bin/harness-gui"` and open `http://127.0.0.1:3080`. Stop it with Ctrl-C. Messages sent to a hosted model can incur charges. The Python client works with the interface closed.

For a remote machine, use `bash tools/install_harness.sh --no-open` and forward port 3080 over SSH. Use `--port` to change the port. Run `bash tools/install_harness.sh --help` for all installer options.

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| Missing executable or wrong Harness version | Source the installer’s `env.sh` and check `RL4CRN_DSH_COMMAND`. |
| HTTP 401 or 402 | Check the selected profile and credentials for 401, or the account balance for 402. |
| Local connection refused | Check the server, SSH tunnel, port and `/v1/models`. |
| Context or output limit reached | Check that the transcript and reserved output fit within the context window. Inspect role logs for exhausted output tokens. |
| Rejected proposals | Inspect the Writer output and validation records in the batch workspace. |
