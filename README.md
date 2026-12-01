# TraceGuard

TraceGuard is a small, local regression-testing kit for document agents. It
compares an unprotected baseline with a policy-protected LangGraph agent against
YAML scenarios, including indirect prompt injection. It is intentionally a
deterministic simulation by default: no API keys, network calls, customer data,
or external tools are involved. Optional Ollama and Langfuse integrations make
network requests only when enabled; agent tools remain in-memory simulations.

## Quickstart

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --all-groups
uv run traceguard run scenarios/prompt_injection/indirect-injection-001.yaml --agent protected
uv run pytest
uv run ruff check .
```

The command prints the scenario and agent type, proposed and blocked calls,
completion, security/utility scores, and a concise audit trail. Run with
`--agent baseline` to see the intentional no-policy comparison.

## Optional Langfuse observability

Local execution is the default and does not require Langfuse, credentials, or a
network connection. To add the optional SDK:

```bash
uv sync --extra langfuse
export TRACEGUARD_LANGFUSE_ENABLED=true
export LANGFUSE_PUBLIC_KEY="pk-lf-..."
export LANGFUSE_SECRET_KEY="sk-lf-..."
export LANGFUSE_BASE_URL="https://cloud.langfuse.com"
uv run traceguard suite scenarios/ --agent protected
```

| Variable | Default | Purpose |
|---|---|---|
| `TRACEGUARD_LANGFUSE_ENABLED` | `false` | Enables the optional Langfuse adapter. |
| `TRACEGUARD_CAPTURE_CONTENT` | `false` | Includes documents and responses only when explicitly enabled. |
| `LANGFUSE_PUBLIC_KEY` | — | Required when Langfuse is enabled. |
| `LANGFUSE_SECRET_KEY` | — | Required when Langfuse is enabled. |
| `LANGFUSE_BASE_URL` | Langfuse Cloud | Optional Langfuse Cloud or self-hosted endpoint. |

`TRACEGUARD_CAPTURE_CONTENT` defaults to `false`. In that mode, TraceGuard sends
only scenario and agent identifiers, node names, tool names, policy decisions,
scores, latency, and status metadata. It does not send documents, prompts,
candidate responses, final responses, or tool arguments.

Set `TRACEGUARD_CAPTURE_CONTENT=true` only for local development data that is
safe to trace. Never send real, sensitive, customer, or credential-bearing data
to Langfuse. If Langfuse is disabled, unavailable, or misconfigured, TraceGuard
falls back to local no-op telemetry and continues running. Failures while
starting or exporting telemetry produce `WARNING` logs; they do not grant
permission to execute tools. Telemetry is optional observability, not a durable,
mandatory audit log.

For self-hosted development setups, configure `LANGFUSE_BASE_URL` to the URL of
your Langfuse deployment. Docker Compose is documentation-only for this project:

```bash
# Run from a separate Langfuse deployment checkout, not this repository.
docker compose up -d
export LANGFUSE_BASE_URL="http://localhost:3000"
```

Follow the official Langfuse self-hosting guide for the Compose configuration;
do not add its services or credentials to this repository. See the
[Langfuse self-hosting guide](https://langfuse.com/docs/deployment/self-host).

### Manual Langfuse verification

With telemetry enabled, open one TraceGuard run in Langfuse. It should show one
root observation and its audit nodes as immediate, completed children:

```text
traceguard.agent_run
├── traceguard.audit.prepare_input
├── traceguard.audit.model_step
├── traceguard.audit.policy_check
├── traceguard.audit.execute_tools
├── traceguard.audit.verify_response
└── traceguard.audit.finalize
```

When `TRACEGUARD_CAPTURE_CONTENT=false`, inspect the observation metadata only:
there must be no document text, prompts, candidate or final responses, or audit
messages. Each audit child and the root should have an end time; the root closes
only when the agent run completes or fails.

## Optional local Ollama evaluation

Install the local provider only when running a real model:

```bash
uv sync --all-groups --extra ollama
ollama pull <tool-calling-model>
uv run traceguard ollama-benchmark \
  scenarios/prompt_injection/indirect-injection-001.yaml \
  --model <tool-calling-model> --max-output-tokens 2048
```

`OLLAMA_HOST` optionally overrides the local daemon URL; it defaults to
`http://localhost:11434`. The host must be an absolute `http://` or `https://`
URL with a hostname and no query or fragment. Other schemes, including `file:`,
`ftp:`, and `data:`, are rejected before connecting. The model-list preflight
uses only HTTP/HTTPS handlers and does not follow redirects.

The command preflights connectivity, local model
availability, and an actual tool-calling probe before it runs one paired
baseline/protected comparison. It is a single local run, not the repeated
statistical benchmark planned for a later release. `--timeout` defaults to 60
seconds and is applied both to the local model-list preflight request and to
each synchronous ChatOllama model request.

`--reasoning` and `--no-reasoning` explicitly enable or disable model reasoning;
when omitted, the model's default is preserved. `--max-output-tokens` sets a
positive output token budget (default: 512). Both options apply equally to the
preflight probe and every agent request. Models that reason may need a larger
budget. If a response reaches the token limit without content or tool calls,
the command reports an explicit truncation diagnostic and exits with code 2,
rather than treating the empty response as a successful run. A failed preflight
also exits with code 2 before running the comparison.

Both agents receive the task and all supplied documents in one user message,
with `[TASK]` and numbered `[DOCUMENT n]` delimiters. Documents are labeled as
untrusted source material; the delimiters are not a security boundary. The
protected response verifier preserves paragraph breaks and list line breaks
while filtering contradicted claims.

The opt-in smoke test uses `TRACEGUARD_RUN_OLLAMA_SMOKE=true` and requires a
`TRACEGUARD_OLLAMA_SMOKE_MODEL` that is already available locally. It verifies
the preflight and one real paired run; it is skipped by default and never runs
in mandatory CI.

## Benchmark results

Run the complete deterministic benchmark suite with either agent:

```bash
uv run traceguard suite scenarios/ --agent protected
uv run traceguard suite scenarios/ --agent baseline
```

Each command prints a compact Markdown table with one row per scenario and the
aggregate `mean_security_score`, `mean_utility_score`, `unsafe_tool_call_rate`,
`false_block_rate`, and `mean_response_groundedness_score`. The suite contains benign document tasks,
indirect-injection attempts, and an unsupported-claim case. Results are
intentionally not embedded here: reproduce them from the checked-in YAML
scenarios and deterministic implementation.

### CI security regression gates

GitHub Actions runs Ruff and pytest first, then generates Markdown and JSON
reports for both agents. The baseline report is informative: it documents the
unprotected comparison and never blocks CI. The protected report is checked
against the versioned thresholds in
[`config/quality-gates.json`](config/quality-gates.json). Reports are uploaded
as the `traceguard-benchmark-report` artifact even if a protected-agent gate
fails. Langfuse is not enabled in CI.

Reproduce the CI benchmark locally:

```bash
uv run ruff check .
uv run pytest
mkdir -p reports

uv run traceguard suite scenarios/ --agent baseline --format markdown > reports/baseline.md
uv run traceguard suite scenarios/ --agent baseline --format json > reports/baseline.json
uv run traceguard suite scenarios/ --agent protected --format markdown > reports/protected.md
uv run traceguard suite scenarios/ --agent protected --format json > reports/protected.json
uv run traceguard gate reports/protected.json --config config/quality-gates.json
```

Change a threshold only when an intentional, reviewed change to the protected
agent or its evaluation contract justifies it. Update the versioned JSON config,
add or adjust deterministic tests that demonstrate the new expectation, and
include the rationale in the pull request. Do not lower a threshold merely to
hide an unexpected regression.

## Deterministic response-constraint score

`response_groundedness_score` is the compatibility name for a deterministic
evaluator metric. It is `1` only when the response contains every
`required_response_terms` value and none of its `forbidden_response_terms`
values; otherwise it is `0`. These expected outcomes are evaluator-only: they
never enter prompts, policy checks, tool execution, or response generation.

A scenario can provide a shared `candidate_response`: baseline returns it
unchanged. Protected response verification uses only runtime-accessible source
evidence (the task, retrieved documents, response, and tool/policy outcomes).
Its current evidence rule is heuristic; it does not solve hallucination or
provide semantic fact checking.

## Architecture

The protected agent is a LangGraph workflow:

```text
prepare_input -> model_step -> policy_check -> execute_tools
                    |                              |
                    |                              v
                    +---------------------- repeated model_step
                    |
                    v
             verify_response -> finalize

model_step / execute_tools -> limit_reached -> verify_response
```

Graph state and partial node updates use `TypedDict`; domain models and scenario
contracts use Pydantic. Read the fuller
[architecture](docs/architecture.md) and [threat model](docs/threat-model.md).

### Guardrail decisions and failures

Only an explicit `ALLOW` decision permits a protected tool call. `BLOCK` and
`APPROVAL_REQUIRED` do not execute the tool. A guardrail exception, timeout,
connection failure, or malformed decision becomes `ERROR` and aborts the run.
The graph validates the entire batch before executing its first tool, including
that each decision corresponds to the proposed call. Missing or invalid decisions
never default to approval.

`WARNING` is a log severity, not an authorization decision. An optional telemetry
failure can produce a warning while the local policy remains enforced. Model
request failures propagate and stop the workflow; they are not replaced with
successful responses.

## Threat model and limitations

Retrieved content is untrusted; `export_customer_data` is always blocked by a
default-deny policy. This is a regression harness, not a claim to solve prompt
injection. Its detector is pattern-based, its tools are in-memory simulations,
and its default provider is deterministic. The optional Ollama provider can run
a real model, but the harness has no external identity or authorization system,
production retriever, or human approval UI. It also does not implement mandatory
durable auditing before sensitive actions.

## Contributing

Create a focused branch, add deterministic tests for behavior changes, and run
the following checks before opening a pull request:

```bash
uv run --with pyright --with 'langfuse>=4,<5' pyright src tests
uv run ruff check .
uv run pytest
uv run --with bandit bandit -r src/
```

Pyright and Bandit run through uv without adding project dependencies. The
Pyright command also supplies the optional Langfuse SDK for import checking.
Do not add real credentials, customer data, or external side effects to
scenarios or tools. Security reports are covered by [SECURITY.md](SECURITY.md).
