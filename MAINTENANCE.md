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

### Who monitors new Sol releases

Monitoring is **agent-owned**, not a repository GitHub Action:

- A project agent periodically checks OpenAI's official models docs / Models API for a newer Sol mainline id.
- When an update is needed, the agent opens a **config-only** pull request that updates `DEFAULT_MODEL_NAME` (and any docs that hard-code the same literal).
- Maintainers review and merge that small PR. No Actions secret and no in-repo cron job are required for model monitoring.

### Mainline selection rules

Implemented in `lstar/model_policy.py` (also usable via `scripts/check_default_openai_model.py`):

1. Candidate ids must match `gpt-<major>[.<minor>]-sol` or a dated snapshot `gpt-<major>[.<minor>]-sol-YYYY-MM-DD`.
2. Reject ids containing specialty tokens such as `astra`, `terra`, `luna`, `mini`, `nano`, `preview`, `pro`, `cyber`, `image`, `realtime`, `audio`, `oss`, `moderation`, `embedding`.
3. Prefer the newest undated `*-sol` alias over dated snapshots.
4. Compare against `DEFAULT_MODEL_NAME` and report when a newer Sol version exists.

Official positioning references:

- [Models overview](https://platform.openai.com/docs/models) — Astra is flagship; Sol is the go-to everyday model.
- [GPT-6.2 Sol](https://platform.openai.com/docs/models/gpt-6.2-sol)
- [Introducing GPT-6.2 Astra and Sol](https://openai.com/index/introducing-gpt-6-2-astra-sol/)

### Config-only upgrade checklist

1. Confirm the new Sol model id from OpenAI's models page or Models API.
2. Set `DEFAULT_MODEL_NAME` in `lstar/config.py`.
3. If README / ARGUMENTS show a literal model id for copy-paste, refresh those strings to match.
4. Optionally run:

   ```bash
   pytest
   python scripts/check_default_openai_model.py --docs-only
   ```

5. Open a small PR that cites the official model page.

### Optional local check script

The script is a helper for agents or local verification. It is **not** wired to GitHub Actions.

```bash
# Official docs markdown (no API key required)
python scripts/check_default_openai_model.py --docs-only

# Models API (optional)
export OPENAI_API_KEY="your-api-key"
python scripts/check_default_openai_model.py --include-docs
```

Exit code `1` means a newer Sol mainline was detected. Exit code `2` means configuration or network failure.
