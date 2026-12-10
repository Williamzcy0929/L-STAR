# Maintenance

## Default OpenAI mainline model

L-STAR's default LLM is OpenAI's **Sol-tier mainline (go-to / everyday) model**, not the Astra flagship, Luna efficiency tier, Terra visual tier, or specialized models (cyber, image, realtime, etc.).

### Single source of truth

Change the default in exactly one place:

```python
# lstar/config.py
DEFAULT_MODEL_NAME = "gpt-6.2-sol"
```

Runtime code imports `DEFAULT_MODEL_NAME` (annotation uses `DEFAULT_ANNOTATION_MODEL`, which aliases the same constant). Documentation examples may show the literal id for copy-paste, but upgrades start in `lstar/config.py`.

### Mainline selection rules

Implemented in `lstar/model_policy.py` and enforced by `scripts/check_default_openai_model.py`:

1. Candidate ids must match `gpt-<major>[.<minor>]-sol` or a dated snapshot `gpt-<major>[.<minor>]-sol-YYYY-MM-DD`.
2. Reject ids containing specialty tokens such as `astra`, `terra`, `luna`, `mini`, `nano`, `preview`, `pro`, `cyber`, `image`, `realtime`, `audio`, `oss`, `moderation`, `embedding`.
3. Prefer the newest undated `*-sol` alias over dated snapshots.
4. Compare against `DEFAULT_MODEL_NAME` and report when a newer Sol version exists.

Official positioning references:

- [Models overview](https://platform.openai.com/docs/models) — Astra is flagship; Sol is the go-to everyday model.
- [GPT-6.2 Sol](https://platform.openai.com/docs/models/gpt-6.2-sol)
- [Introducing GPT-6.2 Astra and Sol](https://openai.com/index/introducing-gpt-6-2-astra-sol/)

### Upgrade checklist

1. Confirm the new Sol model id from OpenAI's models page or Models API.
2. Set `DEFAULT_MODEL_NAME` in `lstar/config.py`.
3. Review Responses API differences (reasoning effort values, temperature support) via helpers in `lstar/config.py`.
4. Update README / ARGUMENTS examples if they show a literal model id.
5. Run:

   ```bash
   export PATH="$HOME/.local/bin:$PATH"
   pytest
   python scripts/check_default_openai_model.py
   ```

6. Open a PR that cites the official model page.

### Local check script

```bash
# Uses OPENAI_API_KEY and optionally merges the official models markdown page.
python scripts/check_default_openai_model.py --include-docs

# Offline / CI unit style:
python scripts/check_default_openai_model.py --fixture path/to/models.json --json
```

Exit code `1` means a newer Sol mainline was detected. Exit code `2` means configuration or network failure.

### Weekly GitHub Action

Workflow: `.github/workflows/check-default-openai-model.yml`

- Runs every Monday at 14:00 UTC and on `workflow_dispatch`.
- Reads `OPENAI_API_KEY` from repository Actions secrets (never commit the key).
- When a newer Sol mainline exists, opens or comments on a maintenance issue.

Required repository setup:

1. GitHub → Settings → Secrets and variables → Actions.
2. Create secret `OPENAI_API_KEY` with a key that can call `GET /v1/models`.
3. Ensure the workflow can create issues (`issues: write` is declared in the workflow). If your org blocks label creation, create a `maintenance` label or remove the `--label` flag.
