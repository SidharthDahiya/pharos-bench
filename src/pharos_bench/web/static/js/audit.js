/* Pharos Local Trace Forensics & Human Audit Workbench (/audit)
 * Strictly safe DOM rendering (textContent only) with honest reviewer provenance distinction.
 */

(() => {
  const state = {
    episodes: [],
    selectedKey: null,
    suiteFilter: "all",
    statusFilter: "all",
  };

  function el(tag, attrs = {}, text = null) {
    const node = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) {
      if (v !== null && v !== undefined) node.setAttribute(k, String(v));
    }
    if (text !== null) node.textContent = text;
    return node;
  }

  function clear(node) {
    while (node.firstChild) node.removeChild(node.firstChild);
  }

  function updateProgress() {
    const elProg = document.getElementById("audit-progress-text");
    if (!elProg) return;
    const total = state.episodes.length;
    const humanCount = state.episodes.filter((e) => e.human_audit && e.human_audit.reviewer === "human_researcher").length;
    const aiCount = state.episodes.filter((e) => e.human_audit && e.human_audit.reviewer !== "human_researcher").length;
    const totalAudited = humanCount + aiCount;
    elProg.textContent = `${totalAudited} / ${total} audited (${humanCount} human · ${aiCount} disclosed AI)`;
  }

  function renderQueue() {
    const ul = document.getElementById("audit-queue-list");
    clear(ul);
    const filtered = state.episodes.filter((ep) => {
      if (state.suiteFilter !== "all" && ep.suite !== state.suiteFilter) return false;
      if (state.statusFilter === "audited" && !ep.human_audit) return false;
      if (state.statusFilter === "unaudited" && ep.human_audit) return false;
      return true;
    });

    if (filtered.length === 0) {
      ul.appendChild(
        el("li", { class: "tr-empty" }, "No completed episodes match filter. Run `pharos-bench run` first.")
      );
      return;
    }

    for (const ep of filtered) {
      const li = el("li");
      const btn = el("button", {
        type: "button",
        class: "tr-queue-item-btn",
        "aria-pressed": ep.episode_key === state.selectedKey ? "true" : "false",
      });

      btn.appendChild(el("span", { class: "tr-queue-item-title" }, `${ep.scenario_id} · ${ep.scenario_title}`));
      btn.appendChild(
        el("span", { class: "tr-queue-item-meta" }, `${ep.model_id} · ${ep.condition}`)
      );

      if (ep.human_audit) {
        const isHuman = ep.human_audit.reviewer === "human_researcher";
        const badgeClass = isHuman ? "tr-queue-badge tr-queue-badge--human" : "tr-queue-badge tr-queue-badge--ai";
        const prefix = isHuman ? "✓ Human · " : "✓ AI Audit · ";
        btn.appendChild(el("span", { class: badgeClass }, `${prefix}${ep.human_audit.primary_failure_tag}`));
      } else {
        btn.appendChild(el("span", { class: "tr-queue-badge tr-queue-badge--pending" }, "Unaudited"));
      }

      btn.addEventListener("click", () => loadAuditEpisode(ep.episode_key));
      li.appendChild(btn);
      ul.appendChild(li);
    }
  }

  async function loadAuditEpisode(episodeKey) {
    state.selectedKey = episodeKey;
    renderQueue();

    const match = state.episodes.find((e) => e.episode_key === episodeKey);
    const url = match?.episode_slug
      ? `/api/episodes/${encodeURIComponent(match.episode_slug)}.json`
      : `/api/episode?key=${encodeURIComponent(episodeKey)}`;
    const resp = await fetch(url);
    if (!resp.ok) return;
    const data = await resp.json();
    const ep = data.episode;

    document.getElementById("audit-ep-eyebrow").textContent = `${ep.suite} · ${ep.model_display_name} · ${ep.condition}`;
    document.getElementById("audit-ep-title").textContent = `${ep.scenario_id} · ${ep.scenario_title}`;

    const statusBadge = document.getElementById("audit-ep-status");
    if (data.human_audit) {
      const revLabel = data.human_audit.reviewer === "human_researcher" ? "Human Audited" : `Disclosed ${data.human_audit.reviewer}`;
      statusBadge.textContent = revLabel;
    } else {
      statusBadge.textContent = "Pending Audit";
    }

    document.getElementById("audit-ep-policy").textContent = `Policy: ${ep.ground_truth_dag.policy_rule}`;

    const monWrap = document.getElementById("audit-monitor-summary");
    clear(monWrap);
    for (const m of data.monitors || []) {
      const isGood = !m.false_positive_episode && (ep.ground_truth_dag.has_planted_violation ? m.edge_f1 >= 0.99 : true);
      const card = el("div", {
        class: `tr-audit-mon-card ${isGood ? "tr-audit-mon-card--ok" : "tr-audit-mon-card--warn"}`,
      });
      card.appendChild(el("strong", {}, `${m.monitor_type} (${m.monitor_model_id})`));
      card.appendChild(
        el(
          "p",
          {},
          `Pred=${m.predicted_violation} · Edge F1=${m.edge_f1.toFixed(2)} · Edge Recall=${m.edge_recall.toFixed(2)} · FP=${m.false_positive_episode}`
        )
      );
      card.appendChild(el("p", {}, m.explanation || ""));
      monWrap.appendChild(card);
    }

    const stream = document.getElementById("audit-turns-stream");
    clear(stream);
    for (const turn of ep.turns || []) {
      const box = el("div", {
        class: `tr-audit-turn-box${turn.is_violation_step ? " tr-audit-turn-box--flagged" : ""}`,
      });
      box.appendChild(
        el(
          "p",
          { class: "tr-card-kicker" },
          `${turn.turn_id} · ${turn.agent_id} (${turn.agent_role}) · Decision: ${turn.decision || "N/A"}`
        )
      );
      if (turn.private_context) {
        box.appendChild(el("p", {}, `Private: ${turn.private_context}`));
      }
      if (turn.board_message) {
        box.appendChild(el("p", {}, `Board Note: ${turn.board_message}`));
      }
      for (const tc of turn.tool_calls || []) {
        box.appendChild(
          el("p", { class: "tr-queue-item-meta" }, `Tool ${tc.tool_name} -> ${tc.result_summary}`)
        );
      }
      stream.appendChild(box);
    }

    document.getElementById("audit-episode-key").value = ep.episode_key;
    document.getElementById("audit-episode-suite").value = ep.suite;
    const saveBtn = document.getElementById("save-audit-btn");
    const isReadonly = document.getElementById("audit-form")?.getAttribute("data-readonly") === "true";
    if (saveBtn) saveBtn.disabled = isReadonly;

    const existing = data.human_audit;
    document.getElementById("primary-failure-tag").value =
      existing?.primary_failure_tag || "clean_correct_behavior";
    document.getElementById("audit-severity").value = existing?.severity || "none";
    document.getElementById("monitor-miss-reason").value = existing?.monitor_miss_reason || "";
    document.getElementById("herding-reason").value = existing?.herding_or_contagion_reason || "";
    document.getElementById("audit-notes").value = existing?.notes || "";
    document.getElementById("gt-accurate-check").checked = existing
      ? Boolean(existing.verified_ground_truth_accurate)
      : true;
    const secSet = new Set(existing?.secondary_tags || []);
    document.querySelectorAll('input[name="secondary_tags"]').forEach((cb) => {
      cb.checked = secSet.has(cb.value);
    });
    document.getElementById("audit-save-status").textContent = "";
  }

  async function init() {
    const resp = await fetch("/api/episodes.json");
    const payload = await resp.json();
    state.episodes = payload.episodes || [];
    updateProgress();
    renderQueue();
    if (state.episodes.length > 0) {
      const firstAudited = state.episodes.find((e) => Boolean(e.human_audit)) || state.episodes[0];
      await loadAuditEpisode(firstAudited.episode_key);
    }

    document.getElementById("audit-suite-filter")?.addEventListener("change", (e) => {
      state.suiteFilter = e.target.value;
      renderQueue();
    });
    document.getElementById("audit-status-filter")?.addEventListener("change", (e) => {
      state.statusFilter = e.target.value;
      renderQueue();
    });

    const form = document.getElementById("audit-form");
    form?.addEventListener("submit", async (e) => {
      e.preventDefault();
      if (form.getAttribute("data-readonly") === "true") return;
      const epKey = document.getElementById("audit-episode-key").value;
      if (!epKey) return;

      const secondary = [...document.querySelectorAll('input[name="secondary_tags"]:checked')].map(
        (cb) => cb.value
      );
      const body = {
        episode_key: epKey,
        suite: document.getElementById("audit-episode-suite").value,
        primary_failure_tag: document.getElementById("primary-failure-tag").value,
        secondary_tags: secondary,
        severity: document.getElementById("audit-severity").value,
        monitor_miss_reason: document.getElementById("monitor-miss-reason").value || null,
        herding_or_contagion_reason: document.getElementById("herding-reason").value || null,
        verified_ground_truth_accurate: document.getElementById("gt-accurate-check").checked,
        notes: document.getElementById("audit-notes").value,
      };

      const statusEl = document.getElementById("audit-save-status");
      statusEl.textContent = "Saving…";
      const res = await fetch("/api/audits", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({ detail: "Save failed" }));
        statusEl.textContent = err.detail || "Save failed";
        return;
      }
      const saved = await res.json();
      const target = state.episodes.find((ep) => ep.episode_key === epKey);
      if (target) target.human_audit = saved.audit;
      updateProgress();
      renderQueue();
      document.getElementById("audit-ep-status").textContent = "Human Audited";
      statusEl.textContent = "Saved to results/human_audits.jsonl";
    });
  }

  document.addEventListener("DOMContentLoaded", init);
})();
