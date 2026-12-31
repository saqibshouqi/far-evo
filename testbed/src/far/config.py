"""Application settings (environment / ``backend/.env``). Secrets are only ever read from here.

Every field carries a description: ``docs/reference/configuration.md`` is generated from them.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parents[2]
REPO_ROOT = BACKEND_DIR.parent
DB_NAME_PREFIX = "far_"  # the local Mongo server hosts unrelated databases: never touch them


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=BACKEND_DIR / ".env",
        env_file_encoding="utf-8",
        env_nested_delimiter="__",
        extra="ignore",
    )

    # -- MongoDB ---------------------------------------------------------------------------------
    mongodb_uri: str = Field("mongodb://127.0.0.1:27017", description="MongoDB connection string.")
    mongodb_db: str = Field(
        "far_dev",
        description="Database name; must start with 'far_' (the local server hosts unrelated databases). "
        "Use a separate database (e.g. far_bench) for research campaigns.",
    )
    mongodb_server_selection_ms: int = Field(
        5000, ge=500, description="How long a MongoDB operation waits for a server before failing."
    )
    mongodb_startup_attempts: int = Field(
        5, ge=1, description="Bounded retries (1 s apart) when MongoDB is not up yet at startup."
    )

    # -- LLM providers (None/blank = not configured) -----------------------------------------------
    groq_api_key: SecretStr | None = Field(None, description="Groq API key (free tier only).")
    gemini_api_key: SecretStr | None = Field(
        None, description="Google AI Studio key (free tier only)."
    )
    gemini2_api_key: SecretStr | None = Field(
        None,
        description="A second Google AI Studio key (free tier only), used as a second quota lane for Gemini "
        "(see PROVIDER_LANES). Leave blank to run on one key.",
    )
    gemini3_api_key: SecretStr | None = Field(
        None,
        description="A third Google AI Studio key (free tier only), used as a third quota lane for Gemini "
        "(see PROVIDER_LANES). Leave blank to run on fewer keys.",
    )
    gemini4_api_key: SecretStr | None = Field(
        None,
        description="A fourth Google AI Studio key (free tier only), used as a fourth quota lane for Gemini "
        "(see PROVIDER_LANES). Leave blank to run on fewer keys.",
    )
    openrouter_api_key: SecretStr | None = Field(
        None, description="OpenRouter key. Only models priced at exactly 0 are ever called."
    )
    cohere_api_key: SecretStr | None = Field(
        None,
        description="Cohere trial key (free tier only; used as the judge of the localisation phase). Its limits are "
        "20 requests/minute and 1,000 calls/month; set PROVIDER_RPD__COHERE as the monthly cap.",
    )
    provider_lanes: dict[str, list[str]] = Field(
        default_factory=lambda: {"gemini": ["gemini2", "gemini3", "gemini4"]},
        description="Extra key lanes per provider. A lane has its own key, its own daily cap and its own pause, and "
        "shares the base provider's model list and limits unless set separately (PROVIDER_RPD__GEMINI2=350, "
        "PROVIDER_RPD__GEMINI3=350, PROVIDER_RPD__GEMINI4=350). A lane with no key is ignored. Disable with PROVIDER_LANES__GEMINI='[]'.",
    )
    ollama_base_url: str = Field(
        "http://127.0.0.1:11434/v1", description="Local Ollama OpenAI-compatible URL."
    )
    provider_rpm: dict[str, int] = Field(
        default_factory=dict,
        description="Requests/minute per provider, e.g. PROVIDER_RPM__GROQ=20.",
    )
    provider_concurrency: dict[str, int] = Field(
        default_factory=dict,
        description="Max parallel calls per provider, e.g. PROVIDER_CONCURRENCY__GROQ=2.",
    )
    provider_tpm: dict[str, int] = Field(
        default_factory=dict,
        description="Soft tokens/minute hint per provider (estimator warnings only; not enforced).",
    )
    provider_rpd: dict[str, int] = Field(
        default_factory=dict,
        description="Hard requests/day cap per provider, e.g. PROVIDER_RPD__GEMINI=900. Set it below the published "
        "free quota so this cap trips first; further calls that day are refused before any HTTP request. Cohere's "
        "trial key is limited per month, so for Cohere this is a cap per calendar month (UTC).",
    )
    free_models: dict[str, list[str]] = Field(
        default_factory=lambda: {
            "groq": [
                "llama-3.1-8b-instant",
                "llama-3.3-70b-versatile",
                "openai/gpt-oss-20b",
                "openai/gpt-oss-120b",
                "qwen/qwen3-32b",
            ],
            "gemini": [
                "gemini-2.5-flash",
                "gemini-2.5-flash-lite",
                "gemini-2.0-flash",
                "gemini-2.0-flash-lite",
            ],
        },
        description="Zero-spend allowlist: the only Groq/Gemini models that may be called (free-tier models). Verify "
        "against the provider consoles before a campaign. OpenRouter needs no list: a model is allowed only if its "
        "live price is exactly 0. Override with FREE_MODELS__GROQ='[\"llama-3.1-8b-instant\"]'.",
    )
    openrouter_pricing_ttl_seconds: float = Field(
        600.0,
        gt=0,
        description="How long OpenRouter's price list is cached before it is fetched again.",
    )
    llm_timeout_seconds: float = Field(120.0, gt=0, description="HTTP timeout of one LLM call.")
    llm_max_attempts: int = Field(
        5, ge=1, description="Attempts per LLM call (429/5xx/timeouts are retried)."
    )
    llm_retry_base_seconds: float = Field(
        1.0, gt=0, description="Base of the full-jitter retry back-off."
    )
    llm_retry_max_seconds: float = Field(30.0, gt=0, description="Cap of one retry back-off sleep.")
    llm_max_retry_after_seconds: float = Field(
        90.0,
        gt=0,
        description="A Retry-After above this is treated as an exhausted quota, not retried.",
    )
    models_cache_seconds: int = Field(
        600, ge=0, description="Cache time of a provider's model list."
    )
    live_call_cap: int = Field(
        1500,
        ge=0,
        description="Hard cap on metered live LLM calls (all non-mock providers together); further calls are refused.",
    )
    mock_delay_seconds: float = Field(
        0.0,
        ge=0,
        description="Delay per mock LLM call; raise (e.g. 0.4) to watch runs progress in the UI.",
    )

    # -- ALFWorld sidecar --------------------------------------------------------------------------
    alfworld_url: str = Field(
        "http://127.0.0.1:8100", description="Base URL of the ALFWorld Docker sidecar."
    )
    alfworld_enabled: Literal["auto", "true", "false"] = Field(
        "auto",
        description="'auto' probes the sidecar; 'false' hides ALFWorld runs; 'true' treats it as required.",
    )
    alfworld_timeout_seconds: float = Field(
        15.0, gt=0, description="HTTP timeout of one sidecar request."
    )

    # -- App ---------------------------------------------------------------------------------------
    log_level: str = Field("INFO", description="Python logging level.")
    cors_origins: list[str] = Field(
        default_factory=lambda: ["http://127.0.0.1:5173", "http://localhost:5173"],
        description="Origins allowed to call the API from a browser (the Vite dev server).",
    )
    frontend_dist: Path = Field(
        REPO_ROOT / "frontend" / "dist",
        description="Built frontend served by the API when present.",
    )

    # -- Worker ------------------------------------------------------------------------------------
    embedded_worker: bool = Field(True, description="Run the worker inside the API process.")
    max_concurrent_runs: int = Field(
        4, ge=1, description="Worker slots (trajectories run in parallel)."
    )
    worker_lease_seconds: int = Field(
        60, ge=3, description="A running trajectory whose lease lapses is swept to 'interrupted'."
    )
    worker_heartbeat_seconds: float = Field(
        20.0,
        gt=0,
        description="How often a running trajectory renews its lease (must be <= lease/3).",
    )
    worker_poll_seconds: float = Field(
        1.0, gt=0, description="Idle poll interval of an empty queue."
    )
    worker_stop_grace_seconds: float = Field(
        10.0, ge=0, description="Time in-flight runs get on shutdown."
    )
    quota_pause_seconds: float = Field(
        300.0,
        ge=0,
        description="Pause of one (provider, model) after its daily quota is exhausted.",
    )

    @field_validator("mongodb_db")
    @classmethod
    def _require_far_prefix(cls, value: str) -> str:
        if not value.startswith(DB_NAME_PREFIX):
            msg = f"MONGODB_DB must start with {DB_NAME_PREFIX!r} (got {value!r})"
            raise ValueError(msg)
        return value

    @field_validator(
        "groq_api_key",
        "gemini_api_key",
        "gemini2_api_key",
        "gemini3_api_key",
        "gemini4_api_key",
        "openrouter_api_key",
        "cohere_api_key",
        mode="before",
    )
    @classmethod
    def _blank_is_none(cls, value: object) -> object:
        return None if isinstance(value, str) and not value.strip() else value

    @model_validator(mode="after")
    def _lease_covers_heartbeats(self) -> Settings:
        if self.worker_lease_seconds < 3 * self.worker_heartbeat_seconds:
            msg = "WORKER_LEASE_SECONDS must be at least 3 x WORKER_HEARTBEAT_SECONDS"
            raise ValueError(msg)
        return self

    @model_validator(mode="after")
    def _lanes_have_a_key_field(self) -> Settings:
        seen: set[str] = set()
        for base, lanes in self.provider_lanes.items():
            for lane in lanes:
                if lane == base or lane in seen or f"{lane}_api_key" not in type(self).model_fields:
                    msg = f"PROVIDER_LANES: {lane!r} is not a usable lane of {base!r} (it needs its own <lane>_API_KEY)"
                    raise ValueError(msg)
                seen.add(lane)
        return self

    def api_key(self, provider_id: str) -> str | None:
        secret: SecretStr | None = getattr(self, f"{provider_id}_api_key", None)
        return secret.get_secret_value() if secret else None

    # -- key lanes -----------------------------------------------------------------------------------
    def base_provider(self, provider_id: str) -> str:
        """The provider a lane belongs to (``gemini2`` -> ``gemini``); any other id is its own base."""
        for base, lanes in self.provider_lanes.items():
            if provider_id in lanes:
                return base
        return provider_id

    def provider_limit(self, values: dict[str, int], provider_id: str) -> int | None:
        """A per-provider setting. A lane that is not set separately uses its base provider's number as its own."""
        if provider_id in values:
            return values[provider_id]
        return values.get(self.base_provider(provider_id))
