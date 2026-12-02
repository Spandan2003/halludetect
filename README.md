# HalluDetect

Hallucination detection and evaluation for multi-turn conversational assistants in the legal domain.

**EMNLP 2025 Industry Track** · [Paper and official citation](https://aclanthology.org/2025.emnlp-industry.128/) · [Repository](https://github.com/Spandan2003/halludetect)

## Problem and method

A conversational assistant can produce an unsupported claim even when it retrieves relevant documents. HalluDetect evaluates a response in the context of its query, dialogue history and retrieved evidence, rather than treating each answer as an isolated sentence.

The implementation combines PDF retrieval, dialogue-context processing, LLM-based analysis and refinement prompts. The publication describes severity filtering to distinguish substantive factual errors from low-severity content.

```mermaid
flowchart LR
    A[Dialogue history, query and response] --> B[Context processing and retrieval]
    C[Legal PDF corpus] --> B
    B --> D[LLM analysis]
    D --> E[Refinement and severity assessment]
    E --> F[Hallucination analysis per turn]
```

Implementation references: [detector](https://github.com/Spandan2003/halludetect/blob/main/code/halludetect.py), [prompts](https://github.com/Spandan2003/halludetect/blob/main/code/prompts.py), [conversation simulator](https://github.com/Spandan2003/halludetect/blob/main/code/chatter.py). The diagram summarizes these components; it does not imply separately deployed services.

## Published results

| System and measurement | Paper-reported result |
|---|---:|
| HalluDetect detector F1 | 68.92% |
| AgentBot chatbot token accuracy | 96.13% |
| AgentBot hallucinations per turn | 0.4159 |

These measurements come from the paper's evaluation setting. AgentBot is a mitigation architecture, and its accuracy is not HalluDetect detector accuracy. These are results from the paper’s evaluation, rather than measurements from a fresh installation. See the paper for datasets, baselines, evaluation protocol and limitations.

## Running the implementation

Run commands from the repository root. The current tree does not provide a complete dependency manifest or lockfile. Imports include PyTorch/Transformers, pandas, PyPDF2, FAISS and several LangChain packages; compatibility must be resolved and recorded before calling the setup reproducible. Some backends require model access or API credentials supplied outside version control.

After configuring that environment, inspect the actual CLI:

```sh
python code/halludetect.py --help
```

The existing CLI supports DetectorEval and simulated conversations. A local-model evaluation example is:

```sh
python code/halludetect.py --run-mode detector_eval --model llama3 --gpu-num 0
```

This requires the expected input data, legal PDF corpus, model access and suitable hardware. It writes result files and may resume an existing output; use a separate working copy for reproduction. The `dummy` option is a development aid and does not reproduce model quality or establish an offline execution path.

## Repository map

| Path | Role |
|---|---|
| `code/halludetect.py` | Detector CLI and conversation processing |
| `code/prompts.py` | Analysis, refinement and memory prompts |
| `code/chatter.py` | Conversation simulation |
| `code/chatbots/` | Assistant variants used in experiments |
| `data/` | Evaluation inputs, retrieval corpus and saved analyses |

To reproduce the paper, first record exact model revisions, dependencies, dataset versions, generation settings, detector settings and scoring procedure. A successful CLI run alone is not a reproduction of the reported F1. An automated smoke-test suite and a pinned environment remain reproducibility work items.

## Attribution and limits

This is collaborative research. Spandan Anaokar is the first-listed paper author and contributed detector/assistant evaluation and repository implementation work; authored commits include detector CLI/documentation updates and simulator changes. Preserve the complete author list and team attribution in the linked publication. The detector inherits LLM errors, and the reported evaluation is specific to the legal consumer-grievance setting.

The repository has an MIT root license. Dataset, corpus and model terms should be reviewed separately. [Spandan's website](https://spandan2003.github.io/)
