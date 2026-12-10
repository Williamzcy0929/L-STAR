"""Default configuration and constants for L-STAR.

DEFAULT_MODEL_NAME is the single source of truth for the package default OpenAI
mainline (Sol / go-to) model. Import this constant everywhere else; do not
hard-code model ids in runtime code.
"""

import re

# Default LLM model (OpenAI Sol-tier mainline / go-to model).
DEFAULT_MODEL_NAME = "gpt-6.2-sol"

# Default hyperparameters for pairwise comparisons
DEFAULT_PAIRWISE_TEMPERATURE = 1.0
DEFAULT_PAIRWISE_REASONING_EFFORT = "medium"

# Default hyperparameters for second-round reasoning
DEFAULT_SECOND_ROUND_TEMPERATURE = 1.0
DEFAULT_SECOND_ROUND_REASONING_EFFORT = "high"

# Default output directory structure
DEFAULT_OUTPUT_DIR = "lstar_output"
PAIRWISE_SUBDIR = "pairwise"
RANKING_CSV_NAME = "ranking.csv"
CONSENSUS_CSV_NAME = "L_STAR_consensus.csv"
RUN_MANIFEST_NAME = "lstar_run_manifest.json"

# Default H&E image basename
DEFAULT_HE_BASENAME = "he.png"

# Default consensus parameters
DEFAULT_REPS = 5
DEFAULT_TOP_K = 5
DEFAULT_K_RANGE = range(2, 30)

_GPT6_REASONING_RE = re.compile(r"^gpt-6(?:\.\d+)?-(?:astra|sol)(?:-|$)")


def is_gpt6_reasoning_model(model_name: str) -> bool:
    """Return True for GPT-6 Sol/Astra models that use reasoning controls."""
    return bool(_GPT6_REASONING_RE.match(model_name.strip().lower()))


def model_supports_temperature(model_name: str) -> bool:
    """Return whether temperature should be sent for this model id."""
    # GPT-6 Sol/Astra sampling is controlled via reasoning effort, not temperature.
    return not is_gpt6_reasoning_model(model_name)


def normalize_reasoning_effort(model_name: str, effort: str) -> str:
    """Translate legacy effort settings for GPT-6 Sol/Astra models.

    The API rejects reasoning effort ``none`` for these models; map ``none`` and
    legacy ``minimal`` to ``low``.
    """
    if is_gpt6_reasoning_model(model_name) and effort in ("none", "minimal"):
        return "low"
    return effort
