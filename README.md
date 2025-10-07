# Halludetect & Chatter

Tools for evaluating hallucinations in consumer grievance chatbots and for generating simulated chat transcripts that feed the detector.

## 🧭 Project at a glance

- `code/halludetect.py` scores real or simulated chats for inconsistencies using a RAG-backed analysis chain.
- `code/chatter.py` spins up multiple conversation agents to synthesize new chats from historical transcripts.
- Data assets live under `data/`, with outputs saved alongside their respective workflows so you can iterate quickly.

## 🔧 Environment setup

The project ships with a conda environment specification. Run the following from the repository root:

```powershell
conda env create -f requirements.yml
conda activate halludetect
```

Both scripts expect access to GPU-accelerated Hugging Face models by default (`llama3`, `deepseek`) but can fall back to CPU or a `dummy` model for dry runs.

## 📁 Key directories

| Path | Purpose |
| --- | --- |
| `data/DetectorEval.csv` | Baseline human ↔ chatbot conversations used by both pipelines. |
| `data/rag_corpus/` | PDF corpus that seeds the retrieval components for analysis and simulation. |
| `data/simulated chats/<llm>/v*.csv` | Auto-generated conversations created by `chatter.py`. |
| `data/halludetect_analysis/<model>/` | Detector outputs for baseline datasets. |
| `data/simulated_analysis/<generator>_<analyzer>/` | Detector outputs when analysing simulated chats. |

## 🚦 Running the hallucination detector (`halludetect.py`)

The detector now exposes a CLI so you can choose between baseline and simulated runs without editing the file.

```powershell
python code/halludetect.py [--run-mode {detector_eval,simulated}] [--generator-llm NAME] [--version VX] [--model MODEL] [--gpu-num N]
```

### Arguments

| Flag | Default | Description |
| --- | --- | --- |
| `--run-mode` | `detector_eval` | Selects the dataset to analyse. Use `simulated` for generated transcripts. |
| `--generator-llm` | `llama3` | Name of the LLM folder under `data/simulated chats/`. Required when `--run-mode simulated` is used. |
| `--version` | `v0` | CSV version (e.g. `v0`, `v1`) within the generator folder. Required in simulated mode. |
| `--model` | `llama3` | Analysis LLM to run inside the detector (`llama3`, `deepseek`, `gemini`, `gpt4omini`, `dummy`). |
| `--gpu-num` | `3` | CUDA device index for analysis. Use `0` for single-GPU setups or `-1` for CPU-only runs. |

### Output locations

- **DetectorEval mode:** `data/halludetect_analysis/<model>/result_df.csv`
- **Simulated mode:** `data/simulated_analysis/<generator>_<model>/<version>.csv`

If a results file already exists, the script resumes from the last processed chat and appends new analyses.

### Examples

Analyse the first chunk of DetectorEval chats with default settings:

```powershell
python code/halludetect.py
```

Score chats simulated by `dummy` version `v2` using `deepseek` on GPU 0:

```powershell
python code/halludetect.py --run-mode simulated --generator-llm dummy --version v2 --model deepseek --gpu-num 0
```

## 🤖 Generating simulated chats (`chatter.py`)

`chatter.py` orchestrates six chatbot variants (see `code/chatbots/app_hall*.py`) to replay DetectorEval conversations and produce fresh transcripts suitable for detector benchmarking.

### Configuration knobs

Inside the script’s `main()` function you can adjust:

- `model`: conversational LLM used for simulation (`llama3`, `deepseek`, `gemini`, `gpt4omini`, `dummy`).
- `device_num`: CUDA device index passed to the Hugging Face pipelines.
- `CHAIN_FACTORIES`: ordered list of chatbot configurations. Each entry yields a `v<i>` CSV under `data/simulated chats/<model>/`.
- `max_turns` (constructor argument in `ChatSimulationRunner`): limits conversation length when simulations run long.

Ensure the required API keys are exported (for `gemini` or `gpt4omini`) and that the RAG corpus PDFs are present.

### Running simulations

```powershell
python code/chatter.py
```

For each chain factory (`app_hall0` … `app_hall5`), the script:

1. Summarises the source chat to seed user behaviour.
2. Runs the simulated dialogue against the RAG-backed chatbot.
3. Writes conversations to `data/simulated chats/<model>/v{i}.csv`.

Any errors encountered per chat are logged, and the run continues so you can review partial outputs.

### Feeding simulations into the detector

Once `chatter.py` finishes, point `halludetect.py` in simulated mode to the generated folder/version. For example, a simulation using `model="llama3"` will output under `data/simulated chats/llama3/`; pass `--generator-llm llama3 --version v0` to evaluate it.

## 🛠️ Troubleshooting & tips

- **Missing dependencies:** Re-run the conda setup or install packages individually (e.g. `pip install langchain langchain-community`).
- **GPU memory pressure:** Switch to the `dummy` model for smoke tests or reduce `max_new_tokens` within the Hugging Face pipelines.
- **Resuming runs:** Both scripts skip completed chats by default; delete the output CSV if you need a clean slate.
- **Custom datasets:** Replace `data/DetectorEval.csv` with your own CSV that includes `chat_no` and `Chat` columns. Keep backups before overwriting.

## 📣 Support

File issues or ideas in your project tracker, or explore the `code/chatbots/` directory to tweak individual assistant behaviours. Happy experimenting!

