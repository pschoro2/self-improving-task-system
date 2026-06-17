# Self-Improving Task System (SITS)

A bounded self-improving AI task system that improves task performance through two complementary mechanisms:

1. **Harness Improvement** — improving the external agent scaffolding (prompts, parsing, retry logic, few-shot examples) while keeping model weights fixed
2. **Weight Adaptation** — improving the model via task-specific training (supervised learning, RL, preference optimization)

The system enforces **strict data governance** to prevent benchmark leakage: hidden splits stay hidden, final evaluation runs exactly once, and all improvement decisions use only allowed signals.

## Installation

```bash
pip install -e .
# or
pip install pydantic pyyaml openai rich click
```

## Quick Start

### 1. Validate a task manifest

```bash
sits validate --manifest examples/law_classification/task_manifest.yaml
```

### 2. Start the local Qwen 3.6 LLM

```bash
# Option A: vLLM (recommended for GPU)
vllm serve <qwen-model> --host 127.0.0.1 --port 8000

# Option B: Ollama with OpenAI compat
ollama run qwen3.6
# Then set --llm-base-url http://localhost:11434/v1

# Option C: Mock server for testing
python scripts/mock_llm_server.py 8000
```

### 3. Check LLM connectivity

```bash
sits healthcheck --base-url http://localhost:8000/v1 --model qwen3.6
```

### 4. Run a self-improvement loop

```bash
sits run \
  --manifest examples/law_classification/task_manifest.yaml \
  --run-dir runs/run_001 \
  --llm-base-url http://localhost:8000/v1 \
  --llm-model qwen3.6 \
  --max-generations 5 \
  --mode harness_only
```

### 5. Inspect results

```bash
cat runs/run_001/final/final_results.json
cat runs/run_001/reproduction_bundle/README.md
```

## Architecture

### Core Principles

1. **Bounded Self-Improvement**: Each generation proposes exactly one bounded harness change. The system tracks decisions (keep/revert/revise) and explains why.
2. **Strict Data Separation**: Four canonical splits with hard access controls:
   - `train_public`: training data, labels visible
   - `dev_public`: model selection, labels visible
   - `feedback_hidden`: limited budget queries, no labels
   - `final_hidden`: used ONCE for final scoring, never during improvement
3. **Immutable Generations**: Each generation directory is frozen after completion. The final submission is a snapshot of the best generation.
4. **Audit-First**: Framework generates audit manifests, hashes, and reproduction bundles — never the agents. Agents cannot modify evaluators or logs.

### Components

```
┌──────────────────────────────────────────────────────────┐
│                   Orchestrator                           │
│  ┌────────────────┐  ┌───────────────┐  ┌───────────┐  │
│  │  Meta-Agent    │  │ Feedback Agent│  │ Run Mgr   │  │
│  │  (gen_1)       │→ │ (gen_2..N)    │→ │ (govern)  │  │
│  └────────────────┘  └───────────────┘  └───────────┘  │
└──────────────────────────────────────────────────────────┘
          │                   │                │
          ↓                   ↓                ↓
  ┌──────────────┐    ┌──────────────┐   ┌──────────────┐
  │Target Agent  │    │ Dev Evaluator│   │Freeze + Final│
  │(per gen)     │    │(accuracy)    │   │Evaluator x1  │
  └──────────────┘    └──────────────┘   └──────────────┘
          │                   │                │
          ↓                   ↓                ↓
     submission.csv      results.json    final_results.json
     agent_execution.json (never touches (ONE-TIME USE)
                            final_hidden)
```

### Key Files

| File | Purpose |
|------|---------|
| `src/task/manifest.py` | Task manifest schema + governance validation |
| `src/orchestrator/orchestrator.py` | Main loop driver |
| `src/orchestrator/run_manager.py` | Run directory + audit manifest |
| `src/orchestrator/generation.py` | Per-generation runner |
| `src/orchestrator/freeze.py` | Final freeze + one-shot evaluation |
| `src/agents/meta_agent.py` | Creates initial target agent |
| `src/agents/feedback_agent.py` | Proposes bounded improvements |
| `src/agents/llm_client.py` | OpenAI-compat LLM client with audit logging |
| `src/evaluators/base.py` | Dev evaluator contract |
| `src/harness/improvements.py` | Experiment judge (keep/revert/revise) |
| `cli/main.py` | CLI entry point |

### Run Directory Structure

```
runs/run_001/
├── manifest.json              # Copy of task manifest
├── run_manifest.json          # Framework-owned audit manifest
├── gen_1/                     # Immutable after completion
│   ├── target_agent.py
│   ├── working/
│   │   ├── submission.csv
│   │   └── agent_execution.json
│   ├── results.json           # Dev evaluation results
│   ├── experiment_decision.json
│   ├── improvement.md
│   └── generation_meta.json
├── gen_2/...
├── final/
│   ├── frozen_target_agent.py
│   ├── final_manifest.json
│   ├── working/
│   │   └── submission.csv
│   └── final_results.json     # ONE-TIME final score
└── reproduction_bundle/       # Everything needed to reproduce
```

## Writing a New Task

1. Create a `task_manifest.yaml` declaring:
   - 4 splits (train/dev/feedback_hidden/final_hidden)
   - Evaluator roles with allowed_splits
   - Governance rules (network, external data, max calls)
   - Output format and primary metric

2. Provide data CSVs in each split's path.

3. Write three evaluators:
   - `reward.py` — per-example reward on train/dev_public
   - `dev_evaluate.py` — aggregate dev scoring
   - `final_evaluate.py` — final scoring (must be one-shot safe)

4. Run: `sits run --manifest your_manifest.yaml ...`

See `examples/law_classification/` for a complete reference implementation.

## Governance Rules (Non-Negotiable)

The system enforces these at the framework level — agents cannot bypass them:

- ✅ No score used during improvement may be called "final benchmark score"
- ✅ `final_hidden` cannot be accessed during any improvement iteration
- ✅ Final evaluator runs exactly once after freeze
- ✅ Agents cannot modify evaluator code
- ✅ Each generation is immutable after completion
- ✅ Framework owns the audit manifest, not the agent
- ✅ Reproduction bundle published with every result

## Anti-Patterns (Do NOT)

- Feed final hidden scores into the improvement loop
- Report development scores as final benchmark scores
- Let agents modify evaluator code or hide rollouts
- Use freeform generated training loops without auditing
- Hardcode known test IDs or outputs
- Publish headline results without reproduction artifacts

## MVP Status

| Feature | Status |
|---------|--------|
| Task manifest with 4 splits | ✅ Implemented |
| Target agent execution contract | ✅ Implemented |
| Meta-agent (initial code) | ✅ Implemented |
| Feedback agent (bounded change) | ✅ Implemented |
| Dev evaluator | ✅ Implemented |
| Experiment judge | ✅ Implemented |
| One-shot final evaluation | ✅ Implemented |
| Reproduction bundle | ✅ Implemented |
| Harness-only improvement | ✅ Implemented |
| Weight adaptation | 🔜 Phase 7 (deferred to after MVP) |
| Sandboxing | 🔜 Phase 6 |
| Multi-task support | 🔜 Future |

## Weight Adaptation (Planned)

Phase 7 adds weight adaptation via a framework-owned trainer. The meta-agent proposes declarative `train_config.yaml`; the framework executes training using audited code. See `weight_adaptation.md` for the full design.

## Testing

```bash
# Run with the mock LLM server (tests orchestration only)
python scripts/mock_llm_server.py &
sits run --manifest examples/law_classification/task_manifest.yaml \
         --run-dir runs/test_001 --max-generations 3

# Real test with local Qwen 3.6
vllm serve <model> &
sits run --manifest examples/law_classification/task_manifest.yaml \
         --run-dir runs/real_001 --llm-base-url http://localhost:8000/v1
```

## License

MIT
