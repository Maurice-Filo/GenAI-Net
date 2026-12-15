# Reproducing the TMLR results

This branch reproduces the 31 figures and 24 tables in manuscript v69. A single-branch clone includes the recorded inputs, analysis code and Linux wheels for offline replay. For fresh searches, the launchers restore the paper’s source snapshots and settings. Installing the search environment requires network access.

This review snapshot includes only the paper workflows, documentation and supporting records. It omits personal metadata and development history. Machine-specific paths in recorded files are relative labels. Archive checksums refer to the distributed copies.

## Launch a paper search in one line

After the [search environment setup](#search-environment-setup), run this from the checkout root to start **full-duplex RPA** with the paper's settings:

```sh
python reproduce/launch.py rpa-full
```

Choose a preset to select the task and communication mode. By default the launcher runs the lowest recorded seed and prints a new output directory under `results/`. Use `--seed` for one seed, `--seeds 1,3-5` for a subset, or `--seeds all` for the whole recorded cohort. Multiple seeds run sequentially with their own configurations. Model-enabled presets call their recorded hosted or local model through your configured Harness profile. Use `--model PROVIDER/MODEL` to change the route and `--dsh-home PATH` to select a profile. The default profile is `$DSH_HOME`, or `~/.config/genainet-dsh` after a standard installation.

**Edit parameters on the same line.** This is the full-duplex RPA command with the recorded numerical settings written out:

```sh
python reproduce/launch.py rpa-full --seed 1 --epochs 100 --batch-size 1023 --evaluation-budget 214793 --search-workers 6 --optimization-workers 2 --llm-every 5 --llm-candidates 10 --llm-timeout 900
```

`--llm-every` sets the interval in epochs, `--llm-candidates` sets the requested batch size per model round, and `--llm-timeout` is in seconds. Omit any flag to inherit its preset value. For a quick CPU-only run with eight evaluations:

```sh
python reproduce/launch.py rpa-ga --evaluation-budget 8 --search-workers 1
```

| Paper setting | One-line example |
| --- | --- |
| Original RPA, Logic, parity, communication ablations, EIL, prompt and local Qwen | `python reproduce/launch.py logic-feedback` |
| Independent RPA union | `python reproduce/launch.py rpa-independent` |
| Four breadth tasks and their communication settings | `python reproduce/launch.py breadth-dose_hill-numerical` |
| 50-seed Logic cohort | `python reproduce/launch.py logic50-logic-full --seeds all` |
| Full-duplex Logic with policy proposals reassigned to the archive GA | `python reproduce/launch.py logic50-logic-full-no-policy --seeds all` |
| Immediate refinement and its ablations | `python reproduce/launch.py immediate-logic-full --workers 7` |
| Evolutionary RPA and matched wall-clock runs | `python reproduce/launch.py timing-full-duplex` |
| Original GenAI-Net policy baselines | `python reproduce/launch.py genainet-dose_hill --epochs 1 --batch-size 8 --search-workers 1` |
| Main optical comparison, including OptoGPT | `python reproduce/launch.py optics-main-full --target dielectric_12` |
| Screened, time-share, SGA and refined-feedback optics | `python reproduce/launch.py optics-screened --target two_band` |

**Find presets and edit defaults.** The first three commands list or print settings. The last launches using the edited JSON file. Explicit flags take precedence.

```sh
python reproduce/launch.py --list
python reproduce/launch.py logic-full --help
python reproduce/launch.py logic-full --show-defaults > logic-settings.json
python reproduce/launch.py logic-full --settings logic-settings.json --seed 2
```

Add `--prepare-only` to write the configured inputs before computation. Use `--output PATH` to select a new directory. Each seed saves its effective `settings.json` alongside the run. Optical presets default to the first target in their recorded protocol. Use `--help` to see the target choices. For example, `python reproduce/launch.py optics-main-numerical --target dielectric_6 --evaluation-budget 808 --output results/optics-check` runs a reduced optical search.

Two comparisons require paired runs. `rpa-independent` runs the numerical and insertion-only arms with the same seed and computes the union using only the insertion arm's direct, supplied-rate proposals. `optics-main-optogpt` first runs full duplex for the same target and seed, then uses its elapsed time as the OptoGPT allowance. This preset requires a configured model. For the paper's matched RPA timings, run `timing-full-duplex` followed by `timing-no-llm` sequentially on the same machine.

## Reproduce the paper offline

Use CPython 3.10 on x86-64 Linux (glibc 2.28 or later). The included wheels support this platform. From the root of the checkout, run

```sh
python3.10 -m venv .venv
. .venv/bin/activate
python -m pip install --no-index --find-links environment/wheels --require-hashes -r environment/requirements.txt
python -m pip check
python reproduce.py verify
python reproduce.py all --output results/v69
```

Choose a new output directory for each replay. The verifier checks both data archives and every member against the SHA-256 manifests. The output contains numbered PDFs and tables in CSV, TeX or plain text. To inspect the inputs directly, extract both archives into the same empty directory.

[Figure and table index](data/coverage.csv) · [Data package](data/tmlr-v69-data.tar.gz) · [Data checksums](data/manifest.json)

### Logic policy ablation (Figure 8, Section 5.4)

To reproduce only Figure 8 and its statistics, use the offline environment above.

```sh
python reproduce.py logic-policy --output results/figure_policy_ablation
```

The comparison pairs seeds 1001–1050 from the October full-duplex cohort with the December 4–5 no-policy cohort. The ablation assigns 75% of numerical proposal slots to archive mutations and 25% to random proposals. It retains two-way LLM communication, AdaGrad refinement, and the recorded per-run worker counts. For a fresh run use `python reproduce/launch.py logic50-logic-full-no-policy`. Use `--seeds all` for the 50-run cohort. The with-policy comparator is `logic50-logic-full`. Both presets accept `--rl-fraction` and `--mutation-fraction` on the same command line.

Replay reconstructs the common allowance from 101 checkpoints per run and counts qualifying and perturbation-robust topologies at matched cost and completion. The archive records membership, reaction IDs, fitted rates, baseline validity and 32-draw masks. Matched checks stop once the 288/320 verdict is determined. Unobserved banks are stored as null. The archive also includes the perturbation directions and the paired counts for the four-arm comparison in Figure 9. The recorded protocol uses the earlier figure numbering.

The full replay writes the paired counts, bootstrap intervals, exact paired tests and retrospective Holm-10 adjustment to `figure_policy_ablation/`. It includes the no-policy cohort in Table 23.

[Logic policy data](data/logic-policy-data.tar.gz) · [Archive and member checksums](data/logic-policy-manifest.json)

### Matched evaluations and output scope

Figures 17 and 18 use the recorded charged evaluations for immediate-refinement Logic runs. See `logic-immediate-matched-per-seed.csv` and `logic-immediate-matched-summary.json` for the matched endpoints and thresholds.

Figure 28 compares four optical settings at a common charged budget per target. The independent union pools the SGA-like and numerical designs from the same run, counting each ordered material sequence once across thickness variants and branches. The `optics-sga` preset runs both independent branches. Use `optics-refined-feedback` for the comparison with refined feedback. See `optical-counts.csv`, `optical-endpoints.csv` and `optical-holm6.csv` for the diversity curves, best errors and six exploratory paired tests against full duplex with refined feedback.

The replay renders 28 figures from observations, trajectories or intermediate summaries. Figures 1, 2 and 26 use the supplied schematics. Tables 1, 5, 6, 23 and 24 preserve descriptions, settings and disclosures. Some regenerated plots differ in layout. Replay recomputes exact maxRPA certificates from 1,453 topologies and reconstructs the 20-seed and 50-seed Logic robustness counts from individual perturbation outcomes. A robust topology passes at least 288 of 320 draws. The package omits raw model sessions and complete candidate databases.

## Search environment setup

From the checkout root, install the search package in a separate CPython 3.10 environment on x86-64 Linux. The requirements file installs the search package and its pinned direct and transitive dependencies from PyPI. [Full version list](environment/search-constraints.txt)

```sh
python3.10 -m venv .venv-search
. .venv-search/bin/activate
python -m pip install -r reproduce/requirements-search.txt
python -m pip check
```

CRN searches that fit reaction rates also require Julia 1.12.6. The following command installs the runtime if needed, instantiates the bundled Julia manifest and checks a fit against an analytic gradient. Source the environment file it prints before running those searches. The numerical optical and RPA genetic algorithm examples below run entirely in Python.

```sh
python tools/setup_julia.py --project numerical_runtime/SynthEvo --install-julia
```

Keep the recorded Julia manifest. Julia may warn about its project hash. The setup command uses `Pkg.instantiate()` to install the pinned versions, including `Qt6Base_jll` 6.10.2+1, which the registry excludes from new resolutions.

The lower-level launchers remain available for multi-seed CRN campaigns, analysis of a prepared run, and separate optical preparation. For example, `python reproduce/search.py prepare --help` lists the cohort and concurrency options.

For a numerical optical smoke test and a separate check of the reference spectra and checkpoint, run

```sh
python reproduce/optics.py prepare --variant main --evaluations 808 --output results/optics
python reproduce/optical_targets.py results/optics
python reproduce/optics.py run --output results/optics --method numerical --target dielectric_6 --seed 0
```

For the paper budget omit `--evaluations`. For each OptoGPT comparison run the paired full-duplex target and seed first in the same prepared directory. Its measured elapsed time sets the OptoGPT time allowance. The data package includes the ordered materials and thicknesses for the six-layer, twelve-layer and metal–dielectric references. The two dielectric stacks were sampled for this study using the OptoGPT material library. The target spectra are stored separately from the generating structures used for verification.

## Hosted and local model inference

The CRN and optical agents use the DeepSeek Harness client runtime pinned to `@deepseek-ai/dsh@0.1.0-rc.8`. On Linux the installer uses Bash, Python, curl, tar, xz and sha256sum. It supplies Node.js 24 and pnpm 11.7.0 and installs the locked Harness packages. Agent tool execution requires Bubblewrap with user namespaces enabled. The client uses Git when available to track its workspace. Optical model runs use the `zstd` command to read compressed Harness session journals. Configure the provider in a private Harness home and load the generated environment. See the [Harness guide](tools/HARNESS_SETUP.md).

To check communication locally, activate the search environment, source the Harness installer's `env.sh`, and run the optical smoke test. It starts a loopback model fixture in a fresh profile and runs full duplex and insertion only on the same target and seed. Each run has a 24,400-evaluation ceiling. The check verifies that both methods refine the submitted coatings and that only the full-duplex model reads the numerical archive on its second round. Results and request workspaces are saved under the chosen directory.

```sh
python reproduce/mock_optics.py --output results/mock-optics
```

The local Qwen inference server uses the llm-deploy runtime and paper profile bundled in [deployment/llm-deploy](deployment/llm-deploy). The `qwen-dflash` profile pins the model, draft model and vLLM container. Inspect the plan before provisioning the server.

```sh
python -m pip install -c environment/search-constraints.txt ./deployment/llm-deploy
python -m pip check
llm-deploy validate --profile qwen-dflash
llm-deploy plan --executor local --profile qwen-dflash
```

Fresh inference requires a provider credential or a reachable model server. Local Qwen serving additionally requires the model and draft weights, the pinned container, Apptainer and an NVIDIA GPU with a compatible driver. The optional Slurm executor also uses the Slurm command-line tools. Runtime installation and initial weight downloads require network access or a populated local cache. Fresh stochastic outputs and timings depend on the model service, hardware and asynchronous execution. Historical endpoints remain available for offline replay.
