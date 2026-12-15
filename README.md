# Searching for Synergy: Language Models and Numerical Optimization in Dialogue

This repository accompanies the paper on full-duplex communication between a numerical optimizer and a large language model (LLM). The experiments cover chemical reaction networks (CRNs) and multilayer optical coatings. **Insertion** lets the LLM add designs to the numerical archive. **Return feedback** shows the LLM designs from that archive. Full duplex enables both channels. In independent operation, both branches run with neither channel enabled.

- **[Reproduce the paper offline](#reproduce-the-paper-offline)** to regenerate all 31 figures and 24 tables from the recorded runs. The data and Python packages are included. No model account, GPU or Julia installation is needed.
- **[Run a new search](#run-a-new-search)** to try one of 57 presets or change its parameters. Installing the search dependencies requires network access. Hosted model calls may incur charges. The evaluation budget does not cap API spending.

Run commands from the repository root. The tested platform is x86-64 Linux with CPython 3.10 and glibc 2.28 or later.

## Reproduce the paper offline

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --no-index --find-links environment/wheels --require-hashes -r environment/requirements.txt
python -m pip check
python reproduce.py verify
python reproduce.py all
```

Open `results/paper/` for the numbered PDFs and tables. For example, Figure 8 is `figure-08.pdf` and Table 18 is `table-18.csv`. The [figure and table index](data/coverage.csv) lists each output and its source records. To repeat the analysis, choose a new directory with `python reproduce.py all --output results/replay-2`.

The replay renders 28 figures from recorded observations, trajectories or intermediate summaries. Figures 1, 2 and 26 are supplied diagrams. Tables 1, 5, 6, 23 and 24 contain the original descriptions, settings and disclosures. The other tables report numerical results, sometimes with extra precision. Plot layouts can differ from the paper.

### Find the supporting data

The verifier checks the SHA-256 digest of each archive and every file inside it. To inspect the inputs, extract both archives into the same empty directory. The index uses paths relative to that directory. Paths recorded inside historical runs are provenance labels.

| Inputs | Archive | Checksums |
| --- | --- | --- |
| CRN and optical experiments, reference stacks, schematics and settings | [Paper data](data/paper-data.tar.gz) | [Manifest](data/manifest.json) |
| Logic policy ablation and paired counts for the joint statistical tests | [Logic policy data](data/logic-policy-data.tar.gz) | [Manifest](data/logic-policy-manifest.json) |

The archives include the records used for the analyses. Raw model sessions and complete candidate databases are excluded. For new searches, `references/` contains the recorded configurations and code snapshots. Some files are named by their SHA-256 digest. The launcher restores their original filenames in each run directory.

### Read the matched comparisons

A **charged evaluation** counts numerical work against the search budget. At matched evaluations, each run is compared at the same allowance for its task or target. A **terminal** result includes work that was still pending when the search stopped.

- **Figure 8** compares full-duplex Logic search with and without the learned policy across the same 50 seeds (1001–1050). The two sets of runs took place on different dates (Table 23). In the no-policy arm, 75% of numerical proposals come from archive mutations and 25% from random generation. Both arms retain LLM communication and AdaGrad refinement. The replay uses 101 checkpoints per run to compare both settings at 138,145 charged evaluations. The terminal robustness test was planned before the no-policy runs. The matched analysis was retrospective.
- **Figure 9** applies Holm correction to six pairwise robustness tests across the four communication settings. Figure 8 combines these six tests with four policy comparisons for a ten-test correction. See `figure_policy_ablation/matched_figure_holm.csv` for the adjusted p-values by test family.
- **Figures 17 and 18** compare immediate refinement across communication settings and elite imitation learning (EIL) weights. See `logic-immediate-matched-per-seed.csv` and `logic-immediate-matched-summary.json`.
- **Table 18** reports paired optical comparisons. Use `p_raw` and `p_holm` for the signed-rank tests in the paper. The `previous_p_*` columns retain the earlier sign-flip tests of mean differences.
- **Figure 28** counts each ordered material sequence once across thickness variants. The independent union combines the designs from the SGA-like LLM branch and its paired numerical branch under one shared budget. See `optical-counts.csv`, `optical-endpoints.csv` and `optical-holm6.csv` for diversity, best errors and the six exploratory comparisons with full duplex using refined feedback.

For Logic, a robust topology passes the loss and classification criteria in at least 288 of 320 kinetic perturbations. Each integer mask records 32 outcomes. A null mask means the remaining draws could no longer change the verdict. For robust perfect adaptation (RPA), the replay checks 1,453 topologies for exact maxRPA certificates (Figure 19).

To reproduce only Figure 8 and its statistics, run `python reproduce.py logic-policy`. This reads only the Logic policy archive and writes to `results/figure_policy_ablation/`.

## Run a new search

### Search environment setup

Create a separate environment for the search code and its [pinned dependencies](environment/search-constraints.txt).

```bash
python3.10 -m venv .venv-search
source .venv-search/bin/activate
python -m pip install -r reproduce/requirements-search.txt
python -m pip check
```

For a quick CPU check, run the RPA genetic algorithm (GA) with eight evaluations.

```bash
python reproduce/launch.py rpa-ga --evaluation-budget 8 --search-workers 1
```

CRN searches that fit rates also need Julia 1.12.6. Run the installer below, then source the `env.sh` file it prints. It installs the recorded dependencies and checks a fit against an analytic gradient.

```bash
python tools/setup_julia.py --project numerical_runtime/SynthEvo --install-julia
```

Keep the bundled Julia manifest if Julia warns about the project hash. The installer uses `Pkg.instantiate()`, which can install the pinned `Qt6Base_jll` 6.10.2+1 build. The registry excludes that build from new dependency resolutions.

For searches that use an LLM, also complete the [Harness setup](tools/HARNESS_SETUP.md). Fresh results and timings depend on the model service, hardware and order in which workers finish.

### Choose a preset and edit its settings

After setup, this one line launches full-duplex RPA with the paper’s defaults.

```bash
python reproduce/launch.py rpa-full
```

By default, the launcher selects the lowest recorded seed and prints the path to a new directory under `results/`. Each run saves its effective `settings.json`. Use `--seed 2` for one seed, `--seeds 1,3-5` for a subset or `--seeds all` for the full cohort. Multiple seeds run sequentially. Optical presets default to the first recorded target. See `python reproduce/search.py prepare --help` for CRN cohort and concurrency options.

List the presets, inspect the available flags or prepare a run without starting any workers or model requests.

```bash
python reproduce/launch.py --list
python reproduce/launch.py rpa-full --help
python reproduce/launch.py rpa-full --show-defaults > rpa-settings.json
python reproduce/launch.py rpa-full --settings rpa-settings.json --prepare-only
```

Edit the JSON file and omit `--prepare-only` to launch. Command-line flags override the file. You can also edit the defaults directly in a single command.

```bash
python reproduce/launch.py rpa-full --seed 1 --epochs 100 --batch-size 1023 --evaluation-budget 214793 --search-workers 6 --optimization-workers 2 --llm-every 5 --llm-candidates 10 --llm-timeout 900
```

Here `--llm-every` sets the interval in epochs, `--llm-candidates` sets the requested proposals per round and `--llm-timeout` is in seconds. Use `--output PATH` to choose a new output directory. Use `--model PROVIDER/MODEL` and `--dsh-home PATH` to select a configured model and Harness profile.

| Experiment | Example command |
| --- | --- |
| Logic with return feedback only | `python reproduce/launch.py logic-feedback` |
| Independent RPA branches | `python reproduce/launch.py rpa-independent` |
| Numerical Hill dose response | `python reproduce/launch.py breadth-dose_hill-numerical` |
| Full-duplex Logic with the policy | `python reproduce/launch.py logic50-logic-full --seeds all` |
| Full-duplex Logic without the policy | `python reproduce/launch.py logic50-logic-full-no-policy --seeds all` |
| Logic with immediate refinement | `python reproduce/launch.py immediate-logic-full --workers 7` |
| GenAI-Net baseline | `python reproduce/launch.py genainet-dose_hill --epochs 1 --batch-size 8 --search-workers 1` |
| Full-duplex optical design | `python reproduce/launch.py optics-main-full --target dielectric_12` |
| Independent branches for Figure 28 | `python reproduce/launch.py optics-sga --target two_band` |
| Refined feedback for Figure 28 | `python reproduce/launch.py optics-refined-feedback --target two_band` |

The two policy ablation presets accept `--rl-fraction` and `--mutation-fraction`. The independent RPA preset pairs the numerical and insertion-only runs by seed. It pools the numerical results with direct LLM proposals evaluated at their supplied rates. For Table 19, run `timing-full-duplex` and then `timing-no-llm` on the same machine.

### Check the optical inputs

The following reduced numerical search and checkpoint check require only the search environment.

```bash
python reproduce/launch.py optics-main-numerical --target dielectric_6 --evaluation-budget 808 --output results/optics-check
python reproduce/optical_targets.py results/optics-check/run
```

The check reconstructs the three spectra from the ordered materials and thicknesses in Table 2 and loads the OptoGPT checkpoint. The six- and twelve-layer stacks were sampled for this study from six dielectrics in the OptoGPT material library. The eight-layer stack includes silver in layer four. Search methods receive the spectra without the generating structures.

For the matched-time comparison, `python reproduce/launch.py optics-main-optogpt --target dielectric_6` first runs full duplex, then gives OptoGPT the same elapsed time for that target and seed. This preset needs a configured LLM.

### Hosted and local model inference

The [Harness guide](tools/HARNESS_SETUP.md) covers hosted DeepSeek, a local model server and a credential-free optical test. The default profile is `$DSH_HOME` or `~/.config/genainet-dsh`.

For local Qwen serving, install the [bundled llm-deploy runtime](deployment/llm-deploy) in the search environment and inspect the deployment plan.

```bash
python -m pip install -c environment/search-constraints.txt ./deployment/llm-deploy
python -m pip check
llm-deploy validate --profile qwen-dflash
llm-deploy plan --executor local --profile qwen-dflash
```

The `qwen-dflash` profile pins the model, draft model and vLLM container. Serving requires their downloads, Apptainer and an NVIDIA GPU with a compatible driver. The optional Slurm executor also requires the Slurm command-line tools.
