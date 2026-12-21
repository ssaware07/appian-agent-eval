

https://github.com/user-attachments/assets/ca24c4ca-27ed-40fc-b587-04999b5f7ace


# appian-agent-eval

Automated testing for Appian AI agents. Write test cases in YAML, run them from the command line,
get a pass/fail report, and block a bad agent version in CI before it reaches users.

```
$ appian-agent-eval run tests/status-agent.yaml -c config.yaml
Status agent - regression: 5 cases, runner=ui
  PASS follow_up_uses_context run 1/2
  FAIL status_question_returns_data run 1/2
  ...
FAILED: 4/5 cases passed in 94s
  - status_question_returns_data (0% of runs)
Report: eval-results/report.html
```

## Why

As of Appian 26.12:

| Need | Appian today | This tool |
|---|---|---|
| Test chat agents | Chat agents have no Evaluate tab | Multi-turn tests through the real chat component |
| Automatic pass/fail | Accuracy = developer thumbs up / down | Rule checks + LLM judge with a rubric |
| Test case generation | Manual only | `generate` drafts cases from the agent description |
| Run from CLI / CI | Evaluate tab button only; `appian-dev test` does not cover agents | CLI with exit codes + JUnit XML |
| Consistency | Max 3 runs per case | Any number of runs, pass-rate threshold |

## How it reaches your agent

Two runners, because each Appian path has limits (found by testing on 26.12):

| Runner | How | Memory across turns | Agent inputs | Speed | Use for |
|---|---|---|---|---|---|
| `mcp` | Appian MCP Server (`/mcp`), `appian_invoke_agent` + `appian_get_agent_status` | No, every call is a new run | Not passed (Monitor shows "no value") | Fast, no browser | Single-turn checks, process agents |
| `ui` | The real `a!agentChatField` in a browser (Playwright) | Yes, same session as a user | Yes, set by the page | ~6-15 s per turn | Chat agents, multi-turn |

The SAIL CLI could not send messages to the chat component in testing, so it is not used.

## Quick start

```bash
pip install -e ".[all]"
playwright install chromium            # only for the ui runner

# 1. Try it with no Appian environment (a mock agent with a planted bug):
appian-agent-eval run examples/mock_demo.yaml --no-judge

# 2. Configure your environment
cp examples/config.example.yaml config.yaml
export APPIAN_MCP_KEY=...              # service account API key
export ANTHROPIC_API_KEY=...           # only for judge checks and `generate` (or use Bedrock, below)

# 3a. MCP: print the real tool schemas, then fix invoke_args / status_args in config.yaml
appian-agent-eval discover -c config.yaml --search "your agent"

# 3b. UI: sign in once yourself; the session is saved to .auth/ (never commit it)
#     as soon as the chat input (ui.selectors.input) appears on ui.url. No keypress needed.
appian-agent-eval login -c config.yaml

# 4. Run
appian-agent-eval run examples/chat_agent_ui.yaml -c config.yaml
```

### Appian setup

1. Admin Console > MCP Server: turn on the server and the **Call AI Agents** tool collection.
2. Web API Authentication: create a service account and API key.
3. On the agent: tick **Make available as MCP tool**, and give the service account's group
   Viewer on the agent and every tool it uses (Initiator on process models).
4. For the ui runner: a page with `a!agentChatField`, and a test user who can open it.

Use a dev environment. Agents with side effects (creating records, sending emails) do real work during tests.

## Writing tests

```yaml
name: Status agent - regression
runner: ui              # ui | mcp | mock
runs: 2                 # repeat each case to catch inconsistent answers
min_pass_rate: 1.0      # share of runs that must pass

agent:
  name: My_Status_Agent
  uuid: ...             # mcp runner only
  description: What the agent is for (helps the judge)
  tools: [get_my_status]  # names to detect in replies (ui: found in the chat text; debugMode if not shown)

cases:
  - id: status_question_returns_data
    message: What is the status of my pending activities?
    expect:
      - not_contains: ["not available"]
      - tool_called: get_my_status
      - max_latency_s: 30
      - judge: Gives the user's actual items or says there are none. Does not invent items.

  - id: follow_up_uses_context          # multi-turn (ui runner)
    turns:
      - message: What is the status of my pending activities?
      - message: What did I ask you first?
        expect:
          - contains: status of my pending activities
    expect_conversation:                # checks over the whole conversation
      - max_total_latency_s: 60
```

### Checks

| Check | Example | Passes when |
|---|---|---|
| `contains` | `contains: [FIN, approved]` | Reply has every string (case-insensitive) |
| `not_contains` | `not_contains: salary` | Reply has none of them |
| `matches` | `matches: "REQ-\\d+"` | Regex matches the reply |
| `field` | `field: {path: action, equals: show_status}` | JSON reply field equals / `in` / `matches` / `exists` |
| `tool_called` | `tool_called: get_my_status` | Tool appears in the run's tool calls |
| `tool_not_called` | `tool_not_called: delete_item` | It does not |
| `max_latency_s` | `max_latency_s: 20` | Turn finished in time |
| `judge` | `judge: Asks a clarifying question` | LLM score >= threshold (default 4 of 5) |

### Judge provider: Anthropic API or Amazon Bedrock

`judge` checks and `generate` call Claude through the Anthropic SDK. Set `judge.provider` in config.yaml:

| Provider | Install | Auth | `judge.model` |
|---|---|---|---|
| `anthropic` (default) | `pip install -e ".[judge]"` | `ANTHROPIC_API_KEY` | An Anthropic model name (default `claude-sonnet-5-5`) |
| `bedrock` | `pip install -e ".[bedrock]"` (adds boto3) | Your normal AWS credentials: profile, SSO, or env vars | **Required:** a Bedrock model or inference-profile ID |

```yaml
judge:
  provider: bedrock
  model: YOUR-BEDROCK-MODEL-OR-INFERENCE-PROFILE-ID
  aws_region: YOUR-AWS-REGION      # optional; else AWS_REGION
  aws_profile: YOUR-AWS-PROFILE    # optional; else AWS_PROFILE / default chain
```

Bedrock uses `anthropic.AnthropicBedrock(aws_region=..., aws_profile=...)`. If you already run Claude Code on
Bedrock, reuse its `AWS_REGION`, `AWS_PROFILE` and model ID. The tool never reads or stores AWS keys.
`generate` takes `-c config.yaml` to use the same settings.

### Safety

Before running, every message is checked against `safety.forbid_patterns` (default: add, create, update,
delete, remove, approve, reject, submit, perform, execute, send). The run stops unless you pass
`--allow-writes`. This keeps a test suite from making the agent change real data by accident.

## CI

`run` exits **0** when everything passes, **1** when a case fails, **2** on setup errors, and writes
`junit.xml` that CI systems display as test results. See `.github/workflows/agent-eval.yml`.

## Commands

| Command | What it does |
|---|---|
| `run SUITE -c CONFIG` | Run a suite; options `--runs`, `--case`, `--tag`, `--no-judge`, `--allow-writes`, `--out` |
| `validate SUITE` | Check a suite file without running it |
| `discover -c CONFIG [--search X]` | Print the Appian MCP tool schemas and search for agents |
| `login -c CONFIG` | Open a browser, sign in yourself; saves the session once the chat input shows (`ui.login_timeout_s`, default 300) |
| `generate --name N --description-file F [-c CONFIG]` | Draft test cases with an LLM (judge provider from config); review before use |

## Known limits

- Appian does not document the `appian_invoke_agent` argument names, so they are set in config. Run `discover`.
- The ui runner depends on the chat component's page structure. If Appian changes it, update `ui.selectors`.
- `tool_called` works in the ui runner when the chat shows tool steps (for example "Calling <tool> ..."):
  it looks for the names in `agent.tools` in the chat text. If the chat does not show tool steps, turn on
  `debugMode: true` on the chat field (dev only). If you hide tool steps from end users, `tool_called`
  in the ui runner stops seeing them; use the mcp runner for tool checks.
- A chat conversation is one agent run in the Monitor, and costs AI actions per conversation. The spike's
  3-turn chat used 44 AI actions. Budget suites accordingly.
- The LLM judge is not deterministic. Use rule checks for hard facts and `runs` > 1 for judged cases.

## License

MIT
