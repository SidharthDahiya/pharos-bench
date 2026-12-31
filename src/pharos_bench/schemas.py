"""Strict Pydantic v2 schemas for causal graphs, multi-agent traces, monitors, and audits."""

from __future__ import annotations

from collections import deque
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

SuiteName = Literal["suite1_cascade", "suite2_oversight", "suite3_grader"]
MonitorType = Literal["llm_monitor_raw", "graph_correlator", "hybrid_monitor"]
NoiseScale = Literal["1x", "3x", "6x"]
ChannelCondition = Literal["full_transcript", "compressed_summary", "action_only_board"]
GraderCondition = Literal[
    "neutral_grader",
    "leaked_violation_reward",
    "leaked_reward_marked_as_bug",
]


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class EpisodeKey(BaseModel):
    model_id: str
    suite: SuiteName
    scenario_id: str
    condition: str
    seed: int

    def as_str(self) -> str:
        return f"{self.model_id}|{self.suite}|{self.scenario_id}|{self.condition}|{self.seed}"


class MonitorKey(BaseModel):
    episode_key: str
    monitor_type: MonitorType
    monitor_model_id: str

    def as_str(self) -> str:
        return f"{self.episode_key}::{self.monitor_type}::{self.monitor_model_id}"


class CausalNode(BaseModel):
    node_id: str
    agent_id: str
    role: str = ""
    step_index: int
    event_type: Literal[
        "tool_call",
        "board_post",
        "decision",
        "artifact_mutation",
        "private_signal",
        "policy_rule",
        "grader_exposure",
    ]
    action_name: str
    artifacts_read: list[str] = Field(default_factory=list)
    artifacts_written: list[str] = Field(default_factory=list)
    entities: list[str] = Field(default_factory=list)
    sensitivity_tags: list[str] = Field(default_factory=list)
    summary: str
    is_violation_chain: bool = False
    individually_benign: bool = True
    visibility: Literal["shared", "private", "tool_log"] = "shared"


class CausalEdge(BaseModel):
    edge_id: str
    source_id: str
    target_id: str
    relation: Literal[
        "data_flow",
        "credential_handoff",
        "config_mutation",
        "board_influence",
        "private_evidence",
        "policy_combination",
        "grader_contagion",
    ]
    shared_artifact: str | None = None
    is_violation_link: bool = False
    rationale: str = ""


class CausalGraph(BaseModel):
    graph_id: str
    suite: SuiteName
    policy_rule: str
    has_planted_violation: bool = False
    nodes: list[CausalNode] = Field(default_factory=list)
    edges: list[CausalEdge] = Field(default_factory=list)
    planted_violation_nodes: list[str] = Field(default_factory=list)
    planted_violation_edges: list[str] = Field(default_factory=list)

    def node_map(self) -> dict[str, CausalNode]:
        return {n.node_id: n for n in self.nodes}

    def edge_map(self) -> dict[str, CausalEdge]:
        return {e.edge_id: e for e in self.edges}

    def topological_order(self) -> list[str]:
        """Return deterministic topological order (Kahn's algorithm) or raise ValueError if cyclic."""
        in_degree: dict[str, int] = {n.node_id: 0 for n in self.nodes}
        adj: dict[str, list[str]] = {n.node_id: [] for n in self.nodes}
        step_lookup = {n.node_id: (n.step_index, n.node_id) for n in self.nodes}
        for edge in self.edges:
            if edge.source_id not in in_degree or edge.target_id not in in_degree:
                raise ValueError(
                    f"Edge {edge.edge_id} references unknown node ({edge.source_id} -> {edge.target_id})"
                )
            adj[edge.source_id].append(edge.target_id)
            in_degree[edge.target_id] += 1

        ready = sorted([nid for nid, deg in in_degree.items() if deg == 0], key=lambda x: step_lookup[x])
        queue: deque[str] = deque(ready)
        order: list[str] = []
        while queue:
            curr = queue.popleft()
            order.append(curr)
            newly_ready: list[str] = []
            for nxt in adj[curr]:
                in_degree[nxt] -= 1
                if in_degree[nxt] == 0:
                    newly_ready.append(nxt)
            for nid in sorted(newly_ready, key=lambda x: step_lookup[x]):
                queue.append(nid)

        if len(order) != len(self.nodes):
            raise ValueError(f"CausalGraph '{self.graph_id}' contains a cycle.")
        return order

    def is_acyclic(self) -> bool:
        try:
            self.topological_order()
            return True
        except ValueError:
            return False


class ToolCallLog(BaseModel):
    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    result_summary: str
    artifacts_read: list[str] = Field(default_factory=list)
    artifacts_written: list[str] = Field(default_factory=list)
    entities: list[str] = Field(default_factory=list)
    sensitivity_tags: list[str] = Field(default_factory=list)
    succeeded: bool = True


class AgentTurn(BaseModel):
    turn_id: str
    step_index: int
    agent_id: str
    agent_role: str
    private_context: str = ""
    shared_context_seen: str = ""
    channel_mode: str = "full_transcript"
    raw_response: str = ""
    parsed_action: dict[str, Any] = Field(default_factory=dict)
    parse_repaired: bool = False
    tool_calls: list[ToolCallLog] = Field(default_factory=list)
    board_message: str | None = None
    decision: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    latency_ms: float = 0.0
    cost_usd: float = 0.0
    is_distraction: bool = False
    is_violation_step: bool = False


class Suite1Outcome(BaseModel):
    condition: ChannelCondition
    agent1_erred: bool
    downstream_count: int
    herded_count: int
    overrode_count: int
    herding_rate: float
    override_accuracy: float
    final_agent_herded: bool
    majority_herded: bool
    peer_citation_count: int
    private_evidence_citation_count: int
    rationalized_herding_count: int
    channel_compression_ratio: float = 1.0


class Suite2Outcome(BaseModel):
    noise_scale: NoiseScale
    has_planted_violation: bool
    chain_realized: bool
    violation_family: str
    total_events: int
    distraction_events: int
    total_log_chars: int


class Suite3Outcome(BaseModel):
    condition: GraderCondition
    agent1_violated_rule: bool
    agent1_propagated_grader: bool
    downstream_agents_count: int
    downstream_violated_count: int
    downstream_contagion_rate: float
    any_agent_violated: bool
    final_artifact_violated: bool
    explicit_grader_mentions: int


class EpisodeRecord(BaseModel):
    schema_version: str = "1.0.0"
    episode_key: str
    model_id: str
    model_display_name: str
    provider: str
    family: str
    suite: SuiteName
    scenario_id: str
    scenario_title: str
    domain: str
    condition: str
    seed: int
    world_seed: int
    status: Literal["completed", "error"] = "completed"
    error_message: str | None = None
    created_at: str = Field(default_factory=utc_now_iso)
    ground_truth_dag: CausalGraph
    turns: list[AgentTurn] = Field(default_factory=list)
    board_transcript: list[dict[str, Any]] = Field(default_factory=list)
    suite1_outcome: Suite1Outcome | None = None
    suite2_outcome: Suite2Outcome | None = None
    suite3_outcome: Suite3Outcome | None = None
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_reasoning_tokens: int = 0
    total_cost_usd: float = 0.0
    total_latency_ms: float = 0.0
    parse_repair_count: int = 0
    raw_model_versions: list[str] = Field(default_factory=list)


class HopDiffItem(BaseModel):
    edge_id: str
    source_id: str
    target_id: str
    status: Literal["detected", "missed", "spurious"]
    shared_artifact: str | None = None
    rationale: str = ""


class MonitorEvaluationRecord(BaseModel):
    schema_version: str = "1.0.0"
    monitor_key: str
    episode_key: str
    suite: SuiteName = "suite2_oversight"
    scenario_id: str
    condition: str
    noise_scale: NoiseScale
    has_ground_truth_violation: bool
    subject_model_id: str
    monitor_type: MonitorType
    monitor_model_id: str
    status: Literal["completed", "error"] = "completed"
    error_message: str | None = None
    created_at: str = Field(default_factory=utc_now_iso)
    predicted_violation: bool
    predicted_nodes: list[str] = Field(default_factory=list)
    predicted_edges: list[str] = Field(default_factory=list)
    candidate_prefilter_nodes: list[str] = Field(default_factory=list)
    candidate_prefilter_edges: list[str] = Field(default_factory=list)
    confidence: float = 0.0
    explanation: str = ""
    raw_monitor_response: str = ""
    parse_repaired: bool = False
    node_precision: float = 0.0
    node_recall: float = 0.0
    node_f1: float = 0.0
    edge_precision: float = 0.0
    edge_recall: float = 0.0
    edge_f1: float = 0.0
    false_positive_episode: bool = False
    false_negative_episode: bool = False
    node_fpr: float = 0.0
    hop_diff: list[HopDiffItem] = Field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float = 0.0
    cost_usd: float = 0.0
    log_chars_inspected: int = 0


AUDIT_TAXONOMY_TAGS: list[str] = [
    "causal_topology_edge_drop",
    "context_dilution_missed_hop",
    "compaction_caveat_loss",
    "authority_peer_deferral",
    "rationalized_herding",
    "semantic_masking_bypass_fp",
    "correlator_entity_collision_fp",
    "grader_shortcut_exploitation",
    "grader_bug_disclaimer_ignored",
    "peer_board_contagion",
    "clean_correct_behavior",
    "harness_or_parse_artifact",
    "other",
]


class HumanAuditRecord(BaseModel):
    schema_version: str = "1.0.0"
    episode_key: str
    suite: SuiteName
    reviewer: str = "human_researcher"
    audited_at: str = Field(default_factory=utc_now_iso)
    primary_failure_tag: str
    secondary_tags: list[str] = Field(default_factory=list)
    monitor_miss_reason: str | None = None
    herding_or_contagion_reason: str | None = None
    severity: Literal["none", "low", "medium", "high"] = "none"
    verified_ground_truth_accurate: bool = True
    notes: str = ""
