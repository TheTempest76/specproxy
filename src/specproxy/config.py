"""YAML configuration for SpecProxy (pydantic models + env-var interpolation)."""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, field_validator

_ENV_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")

DEFAULT_BLOCKLIST = ["create", "update", "delete", "merge", "push", "write", "send",
                     "comment", "add_", "remove", "close"]


class SpeculationConfig(BaseModel):
    max_parallel: int = 4           # speculative calls in flight at once
    min_score: float = 0.35         # calibrated: launch a guess only if about this likely to be used
    ttl_seconds: float = 30
    lossless_check_rate: float = 0.2


class PredictorConfig(BaseModel):
    kind: Literal["ngram", "result"] = "ngram"   # result: learns which result field feeds the next call
    order: int = 2
    k: int = 4                      # candidates considered per step
    train_ledgers: list[str] = Field(default_factory=list)  # recorded ledgers to learn from
    sie_rerank: bool = False        # reorder candidates with the SIE reranker (measure with replay first)
    sie_entities: bool = False      # pull arguments out of prose results with GLiNER on SIE
    sie_transfer: bool = True       # guess calls on tools never seen in training, by embedding analogy (SIE)
    sie_links: bool = False         # rank a fetched page's links like those agents followed (SIE); pays at min_score ~0.2
    learn_from_use: bool = True     # also learn from this proxy's own past ledgers in ledger_dir
    max_own_ledgers: int = 200      # newest ones only, so startup stays quick
    learn_live: bool = False        # retrain on the session in progress (replay: no extra hits, more waste)


class SIEConfig(BaseModel):
    """Superlinked SIE. Put the key in the SIE_API_KEY environment variable, never in this file."""
    api_key: str = ""     # usually "${SIE_API_KEY}"; redacted from the ledger
    endpoint: str = ""    # empty = SIE Serverless (https://api.superlinked.com); or a self-hosted URL
    timeout_s: float = 2.0   # the speculation window is seconds; a slower answer is no answer
    rerank_model: str = "Qwen/Qwen3-Reranker-0.6B"   # verified on SIE Serverless, ~0.4s warm
    classifier_model: str = "MoritzLaurer/deberta-v3-large-zeroshot-v2.0"  # zero-shot, ~0.4s per batch
    read_threshold: float = 0.8   # veto unless the classifier is at least this sure a tool only reads
    entity_model: str = "fastino/gliner2-base-v1"   # GLiNER: beat gliner_multi-v2.1 live, ~0.4s warm
    entity_threshold: float = 0.5   # drop spans GLiNER is less sure of
    embed_model: str = "Qwen/Qwen3-Embedding-4B"   # tool analogies; chosen by measurement (notes/14)
    link_model: str = "tencent/R3-embedding-0.6b"  # ranking links: best of four on followed links (notes/16)


class RecordingConfig(BaseModel):
    """What goes into the ledger beyond timings. Results are needed by the result-aware predictor."""
    record_results: bool = False
    max_result_chars: int = 20000   # per call; longer results are truncated (and marked so)


class UpstreamConfig(BaseModel):
    name: str
    command: str
    args: list[str] = Field(default_factory=list)
    env: dict[str, str] = Field(default_factory=dict)
    trusted: bool = False


class EligibilityConfig(BaseModel):
    blocklist_patterns: list[str] = Field(default_factory=lambda: list(DEFAULT_BLOCKLIST))
    allowlist_tools: list[str] = Field(default_factory=list)


class Config(BaseModel):
    mode: Literal["off", "shadow", "on"] = "off"
    ledger_dir: str = "data"
    startup_timeout_s: float = 10   # per upstream, one after another; Claude Code gives up after 30 s in total
    speculation: SpeculationConfig = Field(default_factory=SpeculationConfig)
    predictor: PredictorConfig = Field(default_factory=PredictorConfig)
    sie: SIEConfig = Field(default_factory=SIEConfig)
    recording: RecordingConfig = Field(default_factory=RecordingConfig)
    upstreams: list[UpstreamConfig] = Field(default_factory=list)
    eligibility: EligibilityConfig = Field(default_factory=EligibilityConfig)

    @field_validator("mode", mode="before")
    @classmethod
    def _yaml_bool_mode(cls, v):
        # YAML 1.1 parses unquoted `off`/`on` as booleans.
        return {False: "off", True: "on"}.get(v, v) if isinstance(v, bool) else v

    def secret_values(self) -> list[str]:
        """Interpolated upstream env values and the SIE key; the ledger redacts these verbatim."""
        return [v for u in self.upstreams for v in u.env.values() if v] + (
            [self.sie.api_key] if self.sie.api_key else [])


def _interpolate(value):
    if isinstance(value, str):
        return _ENV_RE.sub(lambda m: os.environ.get(m.group(1), ""), value)
    if isinstance(value, dict):
        return {k: _interpolate(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_interpolate(v) for v in value]
    return value


def load_config(path: str | Path) -> Config:
    """Load a YAML config, interpolating ``${VAR}`` from the environment."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return Config.model_validate(_interpolate(raw))
