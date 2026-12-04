"""Default configuration and constants for L-STAR."""

# Default LLM model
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


def normalize_reasoning_effort(model_name: str, effort: str) -> str:
    """Translate legacy effort settings for GPT-6.2."""
    if model_name.startswith("gpt-6.2-") and effort in ("none", "minimal"):
        return "low"
    return effort
