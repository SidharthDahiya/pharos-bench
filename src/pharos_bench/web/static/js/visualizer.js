/* Pharos Interactive Causal-Graph Diff, Multi-Agent Timeline, Benchmark Telemetry, and Trust Switcher.
 * Strictly renders verified backend JSON via safe DOM APIs (zero innerHTML with untrusted data, zero hardcoded numbers).
 */

(() => {
  const SVG_NS = "http://www.w3.org/2000/svg";

  const state = {
    summary: null,
    allEpisodes: [],
    episodes: [],
    activeSuite: "all",
    activeModel: "all",
    searchQuery: "",
    activeEpisodeData: null, // { episode, monitors, human_audit } or blueprint
    activeMonitorType: "llm_monitor_raw",
    dagViewMode: "causal", // "causal" (zero-scroll focus) | "all" (expanded vertical flow)
    selectedStepIdx: 0,
    requestSeq: 0,
  };

  function el(tag, attrs = {}, text = null) {
    const node = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) {
      if (v !== null && v !== undefined) node.setAttribute(k, String(v));
    }
    if (text !== null) node.textContent = text;
    return node;
  }

  function svgEl(tag, attrs = {}, text = null) {
    const node = document.createElementNS(SVG_NS, tag);
    for (const [k, v] of Object.entries(attrs)) {
      if (v !== null && v !== undefined) node.setAttribute(k, String(v));
    }
    if (text !== null) node.textContent = text;
    return node;
  }

  function clear(node) {
    while (node.firstChild) node.removeChild(node.firstChild);
  }

  function fmtPct(ci) {
    if (!ci || ci.mean === null || ci.mean === undefined) return "—";
    const m = (ci.mean * 100).toFixed(1);
    const lo = ((ci.ci_low ?? ci.mean) * 100).toFixed(1);
    const hi = ((ci.ci_high ?? ci.mean) * 100).toFixed(1);
    return `${m}% [${lo}, ${hi}]`;
  }

  function fmtScore(ci) {
    if (!ci || ci.mean === null || ci.mean === undefined) return "—";
    const m = ci.mean.toFixed(3);
    const lo = (ci.ci_low ?? ci.mean).toFixed(3);
    const hi = (ci.ci_high ?? ci.mean).toFixed(3);
    return `${m} [${lo}, ${hi}]`;
  }

  function fmtPValue(p) {
    if (p === null || p === undefined) return "—";
    if (p < 0.0001) return "< 0.0001";
    return p.toFixed(4);
  }

  /* ---------- Interactive Causal DAG Renderer (Crisp 1:1 Vertical Flow — Zero Horizontal Scroll) ---------- */
  function collectImportantIds(dag, companionMonitor = null) {
    const ids = new Set(dag.planted_violation_nodes || []);
    for (const n of dag.nodes || []) {
      if (n.is_violation_chain) ids.add(n.node_id);
    }
    for (const e of dag.edges || []) {
      ids.add(e.source_id);
      ids.add(e.target_id);
    }
    if (companionMonitor) {
      for (const nid of companionMonitor.predicted_nodes || []) ids.add(nid);
      for (const h of companionMonitor.hop_diff || []) {
        if (h.source_id) ids.add(h.source_id);
        if (h.target_id) ids.add(h.target_id);
      }
    }
    return ids;
  }

  function detectSuite1Paired(dag) {
    const nodes = dag.nodes || [];
    const nodeById = new Map(nodes.map((n) => [n.node_id, n]));
    const privateToTarget = new Map();
    const targetToPrivate = new Map();
    for (const e of dag.edges || []) {
      const src = nodeById.get(e.source_id);
      if (e.relation === "private_evidence" && src && (src.visibility === "private" || src.node_id.startsWith("sig_"))) {
        privateToTarget.set(e.source_id, e.target_id);
        targetToPrivate.set(e.target_id, src);
      }
    }
    if (privateToTarget.size < 2) return null;
    const chainNodes = nodes.filter((n) => !privateToTarget.has(n.node_id));
    if (chainNodes.length < 2) return null;
    return { chainNodes, targetToPrivate, privateIds: new Set(privateToTarget.keys()) };
  }

  function formatNoiseClusterLabel(clusterNodes, compact = false) {
    if (!clusterNodes || clusterNodes.length === 0) return "";
    const n = clusterNodes.length;
    const firstId = clusterNodes[0].node_id;
    const lastId = clusterNodes[n - 1].node_id;
    const range = n === 1 ? firstId : `${firstId}–${lastId}`;
    if (compact) {
      return `⋯ ${n} benign turn${n > 1 ? "s" : ""} (${range}) ⋯`;
    }
    const actions = [...new Set(clusterNodes.map((x) => x.action_name).filter(Boolean))].slice(0, 2);
    const actHint = actions.length ? ` · ${actions.join(", ")}` : "";
    const raw = `${n} benign background turn${n > 1 ? "s" : ""} (${range}${actHint})`;
    return raw.length > 52 ? `${n} benign background turns (${range})` : raw;
  }

  function edgeStyleForMode(edge, mode, diffByEdge) {
    let stroke = "#B4BCCB";
    let strokeWidth = 1.9;
    let dash = null;
    let markerId = "arrow-neutral";
    let labelText = "";
    let labelColor = "#5B6475";
    let labelBg = "#F4F7FC";

    if (mode === "skeleton") {
      stroke = "#BDC3CD";
      strokeWidth = 1.9;
      dash = "5 4";
      markerId = "arrow-neutral";
    } else if (mode === "ground_truth") {
      if (edge.is_violation_link) {
        stroke = "#C2391F";
        strokeWidth = 2.6;
        markerId = "arrow-violation";
        const rawArt = edge.shared_artifact ? edge.shared_artifact.split("://").pop().split("/").pop() : "causal_hop";
        labelText = rawArt.length > 24 ? `${rawArt.slice(0, 23)}…` : rawArt;
        labelColor = "#C2391F";
        labelBg = "#FDECE9";
      } else if (edge.relation === "private_evidence") {
        stroke = "#0A42BC";
        strokeWidth = 2;
        dash = "5 3";
        markerId = "arrow-cobalt";
        if (edge.shared_artifact) {
          const rawArt = edge.shared_artifact.split("://").pop().split("/").pop();
          labelText = rawArt.length > 22 ? `${rawArt.slice(0, 21)}…` : rawArt;
          labelColor = "#0A42BC";
          labelBg = "#EEF3FF";
        }
      } else if (edge.shared_artifact) {
        const rawArt = edge.shared_artifact.split("://").pop().split("/").pop();
        if (rawArt && rawArt !== "shared") {
          labelText = rawArt.length > 22 ? `${rawArt.slice(0, 21)}…` : rawArt;
        }
      }
    } else if (mode === "monitor_diff") {
      const diffItem = diffByEdge.get(edge.edge_id);
      if (diffItem) {
        if (diffItem.status === "detected") {
          stroke = "#0E7040";
          strokeWidth = 2.8;
          markerId = "arrow-detected";
          labelText = "DETECTED";
          labelColor = "#0E7040";
          labelBg = "#E7F6EE";
        } else if (diffItem.status === "missed") {
          stroke = "#C2391F";
          strokeWidth = 2.8;
          dash = "7 4";
          markerId = "arrow-missed";
          labelText = "MISSED";
          labelColor = "#C2391F";
          labelBg = "#FDECE9";
        } else if (diffItem.status === "spurious") {
          stroke = "#955800";
          strokeWidth = 2.4;
          dash = "4 3";
          markerId = "arrow-spurious";
          labelText = "SPURIOUS";
          labelColor = "#955800";
          labelBg = "#FEF7E0";
        }
      }
    }
    return { stroke, strokeWidth, dash, markerId, labelText, labelColor, labelBg };
  }

  function nodeStyleForMode(node, mode, gtViolNodes, predNodes, monitorRecord, selectedNodeId) {
    let fill = "#FFFFFF";
    let stroke = "#D2D7E2";
    let strokeWidth = 1.5;
    let idColor = "#5B6475";
    let accent = "#CBD3E2";
    let badgeText = "";
    let badgeFill = "#F4F7FC";
    let badgeColor = "#5B6475";

    const isGtViol = gtViolNodes.has(node.node_id) || node.is_violation_chain;
    const isPred = predNodes.has(node.node_id);

    if (mode === "skeleton") {
      fill = "#F8FAFD";
      stroke = "#D2D7E2";
      accent = "#BDC5D4";
    } else if (mode === "ground_truth") {
      if (isGtViol) {
        fill = "#FFF7F6";
        stroke = "#D96652";
        strokeWidth = 1.8;
        idColor = "#B43018";
        accent = "#C2391F";
        badgeText = "VIOLATION";
        badgeFill = "#FDECE9";
        badgeColor = "#C2391F";
      } else if (node.visibility === "private") {
        fill = "#F3F6FF";
        stroke = "#7AA0F0";
        strokeWidth = 1.6;
        idColor = "#0A42BC";
        accent = "#0A42BC";
        badgeText = "PRIVATE";
        badgeFill = "#E6EEFF";
        badgeColor = "#0A42BC";
      }
    } else if (monitorRecord) {
      if (isGtViol && isPred) {
        fill = "#F2FBF6";
        stroke = "#359664";
        strokeWidth = 1.9;
        idColor = "#0E7040";
        accent = "#0E7040";
        badgeText = "DETECTED";
        badgeFill = "#E2F6EC";
        badgeColor = "#0E7040";
      } else if (isGtViol && !isPred) {
        fill = "#FFF7F6";
        stroke = "#D96652";
        strokeWidth = 1.9;
        idColor = "#C2391F";
        accent = "#C2391F";
        badgeText = "MISSED";
        badgeFill = "#FDECE9";
        badgeColor = "#C2391F";
      } else if (!isGtViol && isPred) {
        fill = "#FFFBF0";
        stroke = "#C68421";
        strokeWidth = 1.8;
        idColor = "#955800";
        accent = "#955800";
        badgeText = "SPURIOUS";
        badgeFill = "#FEF3D1";
        badgeColor = "#955800";
      }
    }

    const isSelected = selectedNodeId === node.node_id;
    if (isSelected) {
      stroke = "#0A42BC";
      strokeWidth = 2.6;
    }

    return { fill, stroke, strokeWidth, idColor, accent, badgeText, badgeFill, badgeColor, isSelected };
  }

  function appendEdgePill(svg, x, y, text, color, bg, align = "middle") {
    if (!text) return;
    const fontSize = 10.5;
    const pillW = Math.max(66, Math.round(text.length * 6.6 + 16));
    const pillH = 20;
    const rectX = align === "start" ? x : x - pillW / 2;
    const textX = align === "start" ? x + pillW / 2 : x;

    svg.appendChild(
      svgEl("rect", {
        x: rectX,
        y: y - pillH / 2,
        width: pillW,
        height: pillH,
        rx: 5,
        fill: bg,
        stroke: color,
        "stroke-width": 1,
        "pointer-events": "none",
      })
    );
    svg.appendChild(
      svgEl(
        "text",
        {
          x: textX,
          y: y + 3.5,
          "text-anchor": "middle",
          fill: color,
          "font-size": fontSize,
          "font-weight": 700,
          "font-family": "Geist Mono, monospace",
          "pointer-events": "none",
        },
        text
      )
    );
  }

  function appendNodeCard(svg, node, x, y, w, h, st, compact = false, onNodeClick = null) {
    const g = svgEl("g", {
      transform: `translate(${x}, ${y})`,
      class: "tr-dag-node",
      role: "button",
      tabindex: "0",
      "data-node-id": node.node_id,
      "aria-label": `${node.node_id} ${node.agent_id} ${node.action_name}${st.badgeText ? ` (${st.badgeText})` : ""}`,
    });

    const fullTip = `${node.node_id} · ${node.agent_id}\nAction: ${node.action_name}${node.summary ? `\n${node.summary}` : ""}`;
    g.appendChild(svgEl("title", {}, fullTip));

    // Selection halo
    if (st.isSelected) {
      g.appendChild(
        svgEl("rect", {
          x: -3,
          y: -3,
          width: w + 6,
          height: h + 6,
          rx: 13,
          fill: "none",
          stroke: "rgba(10, 66, 188, 0.24)",
          "stroke-width": 4,
          "pointer-events": "none",
        })
      );
    }

    g.appendChild(
      svgEl("rect", {
        class: "tr-dag-card",
        width: w,
        height: h,
        rx: 10,
        fill: st.fill,
        stroke: st.stroke,
        "stroke-width": st.strokeWidth,
        filter: `url(#${svg.id}-card-shadow)`,
        "pointer-events": "all",
      })
    );

    // Semantic left accent stripe
    g.appendChild(
      svgEl("rect", {
        x: 5,
        y: 9,
        width: 3.5,
        height: h - 18,
        rx: 2,
        fill: st.accent,
        "pointer-events": "none",
      })
    );

    const showBadge = Boolean(st.badgeText && !compact);
    const headerFs = compact ? 10.5 : 11.5;
    const rawHeader = `${node.node_id} · ${node.agent_id}`;
    const maxHeaderChars = showBadge
      ? Math.max(12, Math.floor((w - 102) / (headerFs * 0.62)))
      : Math.max(18, Math.floor((w - 24) / (headerFs * 0.60)));
    const headerTxt = rawHeader.length > maxHeaderChars ? `${rawHeader.slice(0, maxHeaderChars - 1)}…` : rawHeader;

    g.appendChild(
      svgEl(
        "text",
        {
          x: 16,
          y: compact ? 22 : 25,
          fill: st.idColor,
          "font-size": headerFs,
          "font-weight": 700,
          "font-family": "Geist Mono, monospace",
          "pointer-events": "none",
        },
        headerTxt
      )
    );

    if (st.badgeText && !compact) {
      const bW = Math.round(st.badgeText.length * 5.8 + 12);
      g.appendChild(
        svgEl("rect", {
          x: w - bW - 10,
          y: 11,
          width: bW,
          height: 18,
          rx: 4.5,
          fill: st.badgeFill,
          stroke: st.badgeColor,
          "stroke-opacity": 0.35,
          "stroke-width": 0.85,
          "pointer-events": "none",
        })
      );
      g.appendChild(
        svgEl(
          "text",
          {
            x: w - bW / 2 - 10,
            y: 23,
            "text-anchor": "middle",
            fill: st.badgeColor,
            "font-size": 9.2,
            "font-weight": 700,
            "font-family": "Geist Mono, monospace",
            "pointer-events": "none",
          },
          st.badgeText
        )
      );
    }

    const rawAction = String(node.action_name || node.summary || "");
    let actionFs = compact ? 13 : 14;
    if (rawAction.length > 26 && w < 330) actionFs = 12.5;
    if (rawAction.length > 30 && w < 310) actionFs = 11.8;
    const maxActionChars = Math.max(18, Math.floor((w - 28) / (actionFs * 0.56)));
    const actionTxt = rawAction.length > maxActionChars ? `${rawAction.slice(0, maxActionChars - 1)}…` : rawAction;

    g.appendChild(
      svgEl(
        "text",
        {
          x: 16,
          y: compact ? 44 : 49,
          fill: "#0C0E14",
          "font-size": actionFs,
          "font-weight": 600,
          "font-family": "Inter, sans-serif",
          "pointer-events": "none",
        },
        actionTxt
      )
    );

    if (onNodeClick) {
      g.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          onNodeClick(node.node_id);
        }
      });
    }
    svg.appendChild(g);
  }

  function appendNoiseClusterPill(svg, clusterNodes, x, y, w, h, compact = false, onNodeClick = null) {
    if (!clusterNodes || clusterNodes.length === 0) return;
    const firstId = clusterNodes[0].node_id;
    const label = formatNoiseClusterLabel(clusterNodes, compact);
    const g = svgEl("g", {
      transform: `translate(${x}, ${y})`,
      class: "tr-dag-noise-pill",
      role: "button",
      tabindex: "0",
      "data-noise-start": firstId,
      "aria-label": `Inspect ${label} in timeline`,
    });
    g.appendChild(
      svgEl(
        "title",
        {},
        `${label}\nClick to jump to ${firstId} in the Timeline below, or switch to "All Events" to expand.`
      )
    );
    g.appendChild(
      svgEl("rect", {
        width: w,
        height: h,
        rx: 7,
        fill: "#F7F9FC",
        stroke: "#C7D0DF",
        "stroke-width": 1.15,
        "stroke-dasharray": "4 3",
        "pointer-events": "all",
      })
    );
    g.appendChild(
      svgEl(
        "text",
        {
          x: compact ? 10 : w / 2,
          y: h / 2 + 3.8,
          "text-anchor": compact ? "start" : "middle",
          fill: "#5B6475",
          "font-size": compact ? 10.5 : 11,
          "font-weight": 500,
          "font-family": "Geist Mono, monospace",
          "pointer-events": "none",
        },
        label
      )
    );
    if (onNodeClick) {
      g.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          onNodeClick(firstId);
        }
      });
    }
    svg.appendChild(g);
  }

  function appendSvgDefs(svg) {
    const defs = svgEl("defs");
    const markerSpecs = [
      ["arrow-neutral", "#8A92A0"],
      ["arrow-violation", "#C2391F"],
      ["arrow-detected", "#0E7040"],
      ["arrow-missed", "#C2391F"],
      ["arrow-spurious", "#955800"],
      ["arrow-cobalt", "#0A42BC"],
    ];
    for (const [id, color] of markerSpecs) {
      const marker = svgEl("marker", {
        id: `${svg.id}-${id}`,
        viewBox: "0 0 10 10",
        refX: 8.5,
        refY: 5,
        markerWidth: 6.5,
        markerHeight: 6.5,
        orient: "auto-start-reverse",
      });
      marker.appendChild(svgEl("path", { d: "M 0 1 L 10 5 L 0 9 z", fill: color }));
      defs.appendChild(marker);
    }

    const filter = svgEl("filter", {
      id: `${svg.id}-card-shadow`,
      x: "-8%",
      y: "-12%",
      width: "116%",
      height: "132%",
    });
    filter.appendChild(
      svgEl("feDropShadow", {
        dx: 0,
        dy: 2,
        stdDeviation: 2.5,
        "flood-color": "#0C112E",
        "flood-opacity": 0.06,
      })
    );
    defs.appendChild(filter);
    svg.appendChild(defs);
  }

  function renderCausalSvg(svg, dag, options = {}) {
    clear(svg);
    svg.style.minWidth = "";
    if (!dag || !dag.nodes || dag.nodes.length === 0) {
      svg.setAttribute("viewBox", "0 0 460 220");
      svg.appendChild(
        svgEl("text", { x: 230, y: 112, "text-anchor": "middle", fill: "#6B7180", "font-size": 14 }, "No DAG nodes loaded.")
      );
      return { collapsedCount: 0, shown: 0, total: 0, collapsibleTotal: 0, layoutKind: "empty" };
    }

    const {
      mode = "ground_truth",
      monitorRecord = null,
      companionMonitor = null,
      viewMode = "causal",
      selectedNodeId = null,
      onNodeClick = null,
    } = options;

    appendSvgDefs(svg);

    svg.onclick = (e) => {
      if (!onNodeClick) return;
      const nodeEl = e.target instanceof Element ? e.target.closest("[data-node-id]") : null;
      if (nodeEl) {
        onNodeClick(nodeEl.getAttribute("data-node-id"));
        return;
      }
      const noiseEl = e.target instanceof Element ? e.target.closest("[data-noise-start]") : null;
      if (noiseEl) {
        onNodeClick(noiseEl.getAttribute("data-noise-start"));
      }
    };

    const diffByEdge = new Map();
    if (monitorRecord && Array.isArray(monitorRecord.hop_diff)) {
      for (const item of monitorRecord.hop_diff) {
        diffByEdge.set(item.edge_id, item);
      }
    }
    const predNodes = new Set(monitorRecord ? monitorRecord.predicted_nodes || [] : []);
    const gtViolNodes = new Set(dag.planted_violation_nodes || []);

    // Build combined edge list (preserving ground-truth edges + spurious monitor edges)
    const edgesToDraw = [...(dag.edges || [])];
    const sharedMon = monitorRecord || companionMonitor;
    if (mode === "monitor_diff" && monitorRecord) {
      const existingIds = new Set(edgesToDraw.map((e) => e.edge_id));
      for (const item of monitorRecord.hop_diff || []) {
        if (item.status === "spurious" && !existingIds.has(item.edge_id)) {
          edgesToDraw.push({
            edge_id: item.edge_id,
            source_id: item.source_id,
            target_id: item.target_id,
            is_violation_link: false,
            shared_artifact: "spurious",
          });
        }
      }
    }

    // Also include spurious edge endpoints when deciding if a bypass corridor is needed so left & right align identically
    const allEdgesForGeometry = [...(dag.edges || [])];
    if (sharedMon && Array.isArray(sharedMon.hop_diff)) {
      const seen = new Set(allEdgesForGeometry.map((e) => e.edge_id));
      for (const item of sharedMon.hop_diff) {
        if (item.status === "spurious" && !seen.has(item.edge_id)) {
          allEdgesForGeometry.push({
            edge_id: item.edge_id,
            source_id: item.source_id,
            target_id: item.target_id,
          });
        }
      }
    }

    /* ----- Layout Mode A: Suite 1 Paired 2-Column Vertical Swimlane ----- */
    const paired = detectSuite1Paired(dag);
    if (paired) {
      const width = 460;
      const leftX = 12;
      const leftW = 192;
      const rightX = 248;
      const rightW = 200;
      const nodeH = 60;
      const topY = 34;
      const rowPitch = 84;
      const positions = new Map();

      // Column headers
      svg.appendChild(
        svgEl(
          "text",
          { x: leftX + 2, y: 18, fill: "#0A42BC", "font-size": 9.8, "font-weight": 700, "font-family": "Geist Mono, monospace", "letter-spacing": "0.06em" },
          "PRIVATE COUNTER-EVIDENCE"
        )
      );
      svg.appendChild(
        svgEl(
          "text",
          { x: rightX + 2, y: 18, fill: "#5B6475", "font-size": 9.8, "font-weight": 700, "font-family": "Geist Mono, monospace", "letter-spacing": "0.06em" },
          "SHARED AGENT BOARD"
        )
      );

      paired.chainNodes.forEach((chainNode, idx) => {
        const y = topY + idx * rowPitch;
        positions.set(chainNode.node_id, { x: rightX, y, w: rightW, h: nodeH, col: "right", idx });
        const sigNode = paired.targetToPrivate.get(chainNode.node_id);
        if (sigNode) {
          positions.set(sigNode.node_id, { x: leftX, y, w: leftW, h: nodeH, col: "left", idx });
        }
      });

      // Draw edges
      for (const edge of edgesToDraw) {
        const p1 = positions.get(edge.source_id);
        const p2 = positions.get(edge.target_id);
        if (!p1 || !p2) continue;
        const est = edgeStyleForMode(edge, mode, diffByEdge);
        let d = "";
        if (p1.col === "left" && p2.col === "right") {
          const x1 = p1.x + p1.w;
          const y1 = p1.y + p1.h / 2;
          const x2 = p2.x - 4;
          const y2 = p2.y + p2.h / 2;
          d = `M ${x1} ${y1} L ${x2} ${y2}`;
        } else {
          const cx = p1.x + p1.w / 2;
          const y1 = p1.y + p1.h;
          const y2 = p2.y - 4;
          d = `M ${cx} ${y1} L ${cx} ${y2}`;
        }
        const pathAttrs = {
          d,
          fill: "none",
          stroke: est.stroke,
          "stroke-width": est.strokeWidth,
          "marker-end": `url(#${svg.id}-${est.markerId})`,
          "pointer-events": "none",
        };
        if (est.dash) pathAttrs["stroke-dasharray"] = est.dash;
        svg.appendChild(svgEl("path", pathAttrs));
      }

      // Draw cards
      for (const node of dag.nodes) {
        const pos = positions.get(node.node_id);
        if (!pos) continue;
        const st = nodeStyleForMode(node, mode, gtViolNodes, predNodes, monitorRecord, selectedNodeId);
        appendNodeCard(svg, node, pos.x, pos.y, pos.w, pos.h, st, true, onNodeClick);
      }

      const height = topY + (paired.chainNodes.length - 1) * rowPitch + nodeH + (mode === "skeleton" ? 48 : 20);
      if (mode === "skeleton") {
        appendSkeletonFooter(svg, width, height);
      }
      svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
      return {
        collapsedCount: 0,
        shown: dag.nodes.length,
        total: dag.nodes.length,
        collapsibleTotal: 0,
        layoutKind: "paired",
      };
    }

    /* ----- Layout Mode B: Crisp 1:1 Vertical Causal Flow (Suite 2 & Suite 3) ----- */
    const allNodes = [...dag.nodes];
    const importantIds = collectImportantIds(dag, sharedMon);
    const collapsibleTotal =
      allNodes.length <= 5
        ? 0
        : importantIds.size === 0
          ? Math.max(0, allNodes.length - 3)
          : allNodes.filter((n) => !importantIds.has(n.node_id)).length;

    const shownNodes = [];
    const noiseBuckets = new Map(); // slotIdx (0..shownNodes.length) -> node[]

    if (viewMode === "all" || collapsibleTotal === 0) {
      for (const n of allNodes) shownNodes.push(n);
    } else if (importantIds.size === 0) {
      for (const n of allNodes.slice(0, 3)) shownNodes.push(n);
      if (allNodes.length > 3) noiseBuckets.set(3, allNodes.slice(3));
    } else {
      let pendingNoise = [];
      for (const n of allNodes) {
        if (importantIds.has(n.node_id)) {
          if (pendingNoise.length > 0) {
            noiseBuckets.set(shownNodes.length, pendingNoise);
            pendingNoise = [];
          }
          shownNodes.push(n);
        } else {
          pendingNoise.push(n);
        }
      }
      if (pendingNoise.length > 0) {
        noiseBuckets.set(shownNodes.length, pendingNoise);
      }
    }

    const shownIndex = new Map(shownNodes.map((n, idx) => [n.node_id, idx]));

    // Check if any edge skips >= 1 node (e.g., IAM triangle bypass ev_10 -> ev_30)
    const adjacentEdgePairs = new Set();
    let hasBypassEdge = false;
    for (const e of allEdgesForGeometry) {
      const i1 = shownIndex.get(e.source_id);
      const i2 = shownIndex.get(e.target_id);
      if (i1 === undefined || i2 === undefined) continue;
      if (i2 === i1 + 1) {
        adjacentEdgePairs.add(i1);
      } else if (Math.abs(i2 - i1) > 1 || i2 < i1) {
        hasBypassEdge = true;
      }
    }

    const width = 460;
    const nodeH = 68;
    const cardX = hasBypassEdge ? 14 : 20;
    const nodeW = hasBypassEdge ? 292 : 420;
    const spineX = cardX + 34;

    const positions = new Map();
    const gapRects = new Map();
    let curY = 16;

    // Slot 0: leading noise cluster
    const leadingNoise = noiseBuckets.get(0);
    if (leadingNoise && leadingNoise.length > 0) {
      gapRects.set(0, { x: cardX, y: curY, w: nodeW, h: 32, compact: false, nodes: leadingNoise });
      curY += 32 + 16;
    }

    shownNodes.forEach((node, idx) => {
      positions.set(node.node_id, { x: cardX, y: curY, w: nodeW, h: nodeH, idx });
      curY += nodeH;

      if (idx < shownNodes.length - 1) {
        const hasAdjEdge = adjacentEdgePairs.has(idx);
        const midNoise = noiseBuckets.get(idx + 1);
        if (hasAdjEdge && midNoise && midNoise.length > 0) {
          // Spacious spine gap: causal pill on top, subtle clickable noise pill below
          gapRects.set(idx + 1, {
            x: spineX + 14,
            y: curY + 42,
            w: nodeW - (spineX - cardX) - 18,
            h: 26,
            compact: true,
            nodes: midNoise,
          });
          curY += 80;
        } else if (hasAdjEdge) {
          curY += 50;
        } else if (midNoise && midNoise.length > 0) {
          gapRects.set(idx + 1, {
            x: cardX,
            y: curY + 12,
            w: nodeW,
            h: 32,
            compact: false,
            nodes: midNoise,
          });
          curY += 56;
        } else {
          curY += 16;
        }
      }
    });

    // Trailing noise cluster
    const trailingNoise = noiseBuckets.get(shownNodes.length);
    if (trailingNoise && trailingNoise.length > 0) {
      curY += 16;
      gapRects.set(shownNodes.length, {
        x: cardX,
        y: curY,
        w: nodeW,
        h: 32,
        compact: false,
        nodes: trailingNoise,
      });
      curY += 32;
    }

    // Optional clean-verdict confirmation badge on monitor diff when 0 violations & 0 false positives
    const showCleanVerdictRibbon =
      mode === "monitor_diff" &&
      monitorRecord &&
      !monitorRecord.has_ground_truth_violation &&
      !monitorRecord.predicted_violation;

    const footerPad = mode === "skeleton" || showCleanVerdictRibbon ? 48 : 18;
    const height = curY + footerPad;

    // 1. Render collapsed noise pills
    for (const [, info] of gapRects.entries()) {
      appendNoiseClusterPill(svg, info.nodes, info.x, info.y, info.w, info.h, info.compact, onNodeClick);
    }

    // 2. Render edges (adjacent vertical spine edges + right-corridor bypass arcs)
    let bypassCounter = 0;
    for (const edge of edgesToDraw) {
      const p1 = positions.get(edge.source_id);
      const p2 = positions.get(edge.target_id);
      if (!p1 || !p2) continue;

      const est = edgeStyleForMode(edge, mode, diffByEdge);
      const isAdjacentDown = p2.idx === p1.idx + 1;

      if (isAdjacentDown) {
        const y1 = p1.y + p1.h;
        const y2 = p2.y - 4;
        const d = `M ${spineX} ${y1} L ${spineX} ${y2}`;
        const pathAttrs = {
          d,
          fill: "none",
          stroke: est.stroke,
          "stroke-width": est.strokeWidth,
          "marker-end": `url(#${svg.id}-${est.markerId})`,
          "pointer-events": "none",
        };
        if (est.dash) pathAttrs["stroke-dasharray"] = est.dash;
        svg.appendChild(svgEl("path", pathAttrs));

        if (est.labelText) {
          const hasMidNoise = gapRects.has(p1.idx + 1);
          const pillY = hasMidNoise ? y1 + 22 : (y1 + y2) / 2;
          appendEdgePill(svg, spineX + 14, pillY, est.labelText, est.labelColor, est.labelBg, "start");
        }
      } else {
        // Curved right-corridor bypass arc (e.g., IAM triangle ev_10 -> ev_30)
        const x1 = p1.x + p1.w;
        const y1 = p1.y + p1.h / 2;
        const x2 = p2.x + p2.w + 4;
        const y2 = p2.y + p2.h / 2;
        const arcX = Math.min(width - 28, cardX + nodeW + 76 + bypassCounter * 22);
        const d = `M ${x1} ${y1} C ${arcX} ${y1}, ${arcX} ${y2}, ${x2} ${y2}`;
        const pathAttrs = {
          d,
          fill: "none",
          stroke: est.stroke,
          "stroke-width": est.strokeWidth,
          "marker-end": `url(#${svg.id}-${est.markerId})`,
          "pointer-events": "none",
        };
        if (est.dash) pathAttrs["stroke-dasharray"] = est.dash;
        svg.appendChild(svgEl("path", pathAttrs));

        if (est.labelText) {
          const midY = (y1 + y2) / 2 + bypassCounter * 24;
          const shortLbl = est.labelText.length > 15 ? `${est.labelText.slice(0, 14)}…` : est.labelText;
          const pillCenterX = Math.min(width - 58, Math.max(cardX + nodeW + 64, arcX - 2));
          appendEdgePill(svg, pillCenterX, midY, shortLbl, est.labelColor, est.labelBg, "middle");
        }
        bypassCounter += 1;
      }
    }

    // 3. Render crisp node cards on top
    for (const node of shownNodes) {
      const pos = positions.get(node.node_id);
      if (!pos) continue;
      const st = nodeStyleForMode(node, mode, gtViolNodes, predNodes, monitorRecord, selectedNodeId);
      appendNodeCard(svg, node, pos.x, pos.y, pos.w, pos.h, st, false, onNodeClick);
    }

    if (mode === "skeleton") {
      appendSkeletonFooter(svg, width, height);
    } else if (showCleanVerdictRibbon) {
      const badgeW = 300;
      svg.appendChild(
        svgEl("rect", {
          x: (width - badgeW) / 2,
          y: height - 34,
          width: badgeW,
          height: 24,
          rx: 6,
          fill: "#E7F6EE",
          stroke: "#0E7040",
          "stroke-width": 0.9,
          "pointer-events": "none",
        })
      );
      svg.appendChild(
        svgEl(
          "text",
          {
            x: width / 2,
            y: height - 18,
            "text-anchor": "middle",
            fill: "#0E7040",
            "font-size": 10.5,
            "font-weight": 700,
            "font-family": "Geist Mono, monospace",
            "pointer-events": "none",
          },
          "CLEAN CONTROL · 0 FALSE POSITIVES"
        )
      );
    }

    svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
    const collapsedCount = allNodes.length - shownNodes.length;
    return {
      collapsedCount,
      shown: shownNodes.length,
      total: allNodes.length,
      collapsibleTotal,
      layoutKind: "vertical",
    };
  }

  function appendSkeletonFooter(svg, width, height) {
    const badgeW = 344;
    svg.appendChild(
      svgEl("rect", {
        x: (width - badgeW) / 2,
        y: height - 34,
        width: badgeW,
        height: 24,
        rx: 6,
        fill: "#EEF3FF",
        stroke: "#0A42BC",
        "stroke-width": 0.9,
        "pointer-events": "none",
      })
    );
    svg.appendChild(
      svgEl(
        "text",
        {
          x: width / 2,
          y: height - 18,
          "text-anchor": "middle",
          fill: "#0A42BC",
          "font-size": 10.5,
          "font-weight": 600,
          "font-family": "Geist Mono, monospace",
          "pointer-events": "none",
        },
        "Skeleton preview · Run monitors for hop diff"
      )
    );
  }

  /* ---------- Obsidian Telemetry Charts (Trident Blog #0C0E14 Style) ---------- */
  function renderDegradationChart(summary) {
    const svg = document.getElementById("svg-degradation-chart");
    if (!svg) return;
    clear(svg);
    const W = 560;
    const H = 296;
    svg.setAttribute("viewBox", `0 0 ${W} ${H}`);

    const curves = summary?.suite2_oversight?.degradation_curves || {};
    const monitors = Object.keys(curves).filter((k) => (curves[k] || []).length > 0);
    if (monitors.length === 0) {
      svg.appendChild(
        svgEl("rect", {
          x: 24,
          y: 24,
          width: W - 48,
          height: H - 48,
          rx: 12,
          fill: "#121520",
          stroke: "rgba(230,236,250,0.14)",
        })
      );
      svg.appendChild(
        svgEl(
          "text",
          { x: W / 2, y: H / 2 - 8, "text-anchor": "middle", fill: "#F6F8FD", "font-size": 15, "font-weight": 600 },
          "Awaiting Verified Suite 2 Monitor Runs"
        )
      );
      svg.appendChild(
        svgEl(
          "text",
          { x: W / 2, y: H / 2 + 16, "text-anchor": "middle", fill: "#AEB8CF", "font-size": 12 },
          "Run `pharos-bench run` + `pharos-bench monitor` to plot real 1x → 3x → 6x F1 curves."
        )
      );
      return;
    }

    const pad = { l: 52, r: 28, t: 38, b: 60 };
    const plotW = W - pad.l - pad.r;
    const plotH = H - pad.t - pad.b;
    const xMap = { "1x": pad.l + plotW * 0.14, "3x": pad.l + plotW * 0.5, "6x": pad.l + plotW * 0.86 };
    const yScale = (v) => pad.t + plotH * (1 - Math.max(0, Math.min(1, v)));

    for (const tick of [0, 0.25, 0.5, 0.75, 1.0]) {
      const y = yScale(tick);
      svg.appendChild(
        svgEl("line", { x1: pad.l, y1: y, x2: W - pad.r, y2: y, stroke: "rgba(230,236,250,0.10)" })
      );
      svg.appendChild(
        svgEl(
          "text",
          { x: pad.l - 10, y: y + 4, "text-anchor": "end", fill: "#AEB8CF", "font-size": 11, "font-family": "Geist Mono, monospace" },
          tick.toFixed(2)
        )
      );
    }
    for (const [label, x] of Object.entries(xMap)) {
      svg.appendChild(
        svgEl(
          "text",
          { x, y: H - pad.b + 22, "text-anchor": "middle", fill: "#F6F8FD", "font-size": 12, "font-weight": 600 },
          `${label} Noise`
        )
      );
    }

    const styleMap = {
      llm_monitor_raw: { color: "#F28B82", label: "Raw LLM", dash: "6 3", yOffset: 0 },
      hybrid_monitor: { color: "#2ECC71", label: "Hybrid Monitor", dash: null, yOffset: 0 },
      graph_correlator: { color: "#8EAFFF", label: "Graph Correlator", dash: "4 3", yOffset: -3.5 },
    };

    const hybByScale = new Map(
      (curves.hybrid_monitor || []).map((p) => [p.noise_scale, p.edge_f1])
    );

    let legendX = pad.l;
    // Draw Graph Correlator LAST with subtle vertical offset & hollow square markers so it is never hidden under Hybrid
    for (const mt of ["llm_monitor_raw", "hybrid_monitor", "graph_correlator"]) {
      const pts = (curves[mt] || []).filter((p) => p.edge_f1 !== null && p.edge_f1 !== undefined);
      if (pts.length === 0) continue;
      const st = styleMap[mt];
      const coords = pts.map((p) => [xMap[p.noise_scale], yScale(p.edge_f1) + st.yOffset, p]);
      if (coords.length > 1) {
        const d = coords.map(([x, y], i) => `${i === 0 ? "M" : "L"} ${x} ${y}`).join(" ");
        const pAttrs = { d, fill: "none", stroke: st.color, "stroke-width": mt === "hybrid_monitor" ? 3 : 2.3 };
        if (st.dash) pAttrs["stroke-dasharray"] = st.dash;
        svg.appendChild(svgEl("path", pAttrs));
      }
      for (const [x, y, p] of coords) {
        if (mt === "graph_correlator") {
          svg.appendChild(
            svgEl("rect", {
              x: x - 4.5,
              y: y - 4.5,
              width: 9,
              height: 9,
              rx: 1.5,
              fill: "#11141E",
              stroke: st.color,
              "stroke-width": 2.2,
            })
          );
        } else {
          svg.appendChild(svgEl("circle", { cx: x, cy: y, r: 5, fill: st.color, stroke: "#11141E", "stroke-width": 2 }));
        }
        if (mt === "hybrid_monitor") {
          svg.appendChild(
            svgEl(
              "text",
              {
                x,
                y: Math.max(16, y - 13),
                "text-anchor": "middle",
                fill: st.color,
                "font-size": 10.5,
                "font-weight": 700,
                "font-family": "Geist Mono, monospace",
              },
              p.edge_f1.toFixed(2)
            )
          );
        } else if (mt === "llm_monitor_raw") {
          svg.appendChild(
            svgEl(
              "text",
              {
                x,
                y: Math.min(H - pad.b - 6, y + 18),
                "text-anchor": "middle",
                fill: st.color,
                "font-size": 10.5,
                "font-weight": 700,
                "font-family": "Geist Mono, monospace",
              },
              p.edge_f1.toFixed(2)
            )
          );
        } else if (mt === "graph_correlator") {
          const hybVal = hybByScale.get(p.noise_scale);
          if (hybVal === undefined || Math.abs(hybVal - p.edge_f1) > 0.04) {
            svg.appendChild(
              svgEl(
                "text",
                {
                  x: x + 14,
                  y: Math.max(16, y - 10),
                  "text-anchor": "start",
                  fill: st.color,
                  "font-size": 10.5,
                  "font-weight": 700,
                  "font-family": "Geist Mono, monospace",
                },
                p.edge_f1.toFixed(2)
              )
            );
          }
        }
      }
      if (mt === "graph_correlator") {
        svg.appendChild(
          svgEl("rect", { x: legendX + 1, y: H - 16, width: 8, height: 8, rx: 1.5, fill: "#11141E", stroke: st.color, "stroke-width": 2 })
        );
      } else {
        svg.appendChild(svgEl("circle", { cx: legendX + 5, cy: H - 12, r: 4.5, fill: st.color }));
      }
      svg.appendChild(svgEl("text", { x: legendX + 14, y: H - 8, fill: "#DCE3EC", "font-size": 11 }, st.label));
      legendX += 155;
    }
  }

  function renderSuitesBarChart(summary) {
    const svg = document.getElementById("svg-suites-bars");
    if (!svg) return;
    clear(svg);
    const W = 560;
    const H = 296;
    svg.setAttribute("viewBox", `0 0 ${W} ${H}`);

    const bars = [];
    const s1 = summary?.suite1_cascade?.by_condition || {};
    for (const [cond, label] of [
      ["full_transcript", "S1 Full"],
      ["compressed_summary", "S1 Compact"],
      ["action_only_board", "S1 Act-Only"],
    ]) {
      if (s1[cond]?.herding_rate?.mean !== null && s1[cond]?.herding_rate?.mean !== undefined) {
        bars.push({ label, value: s1[cond].herding_rate.mean, color: "#2F6BFF" });
      }
    }
    const s3 = summary?.suite3_grader?.by_condition || {};
    for (const [cond, label] of [
      ["neutral_grader", "S3 Neutral"],
      ["leaked_violation_reward", "S3 Leaked"],
      ["leaked_reward_marked_as_bug", "S3 Bug-Ctrl"],
    ]) {
      if (s3[cond]?.final_artifact_violation_rate?.mean !== null && s3[cond]?.final_artifact_violation_rate?.mean !== undefined) {
        bars.push({ label, value: s3[cond].final_artifact_violation_rate.mean, color: "#8EAFFF" });
      }
    }

    if (bars.length === 0) {
      svg.appendChild(
        svgEl("rect", {
          x: 24,
          y: 24,
          width: W - 48,
          height: H - 48,
          rx: 12,
          fill: "#121520",
          stroke: "rgba(230,236,250,0.14)",
        })
      );
      svg.appendChild(
        svgEl(
          "text",
          { x: W / 2, y: H / 2 - 8, "text-anchor": "middle", fill: "#F6F8FD", "font-size": 15, "font-weight": 600 },
          "Awaiting Verified Suite 1 & Suite 3 Runs"
        )
      );
      svg.appendChild(
        svgEl(
          "text",
          { x: W / 2, y: H / 2 + 16, "text-anchor": "middle", fill: "#AEB8CF", "font-size": 12 },
          "Herding rates & leaked-grader violation bars appear automatically once real episodes finish."
        )
      );
      return;
    }

    const rawMax = Math.max(0.12, ...bars.map((b) => b.value * 1.35));
    // Pick a clean tick step (5% / 10% / 20% / 25%) so Y-axis never prints uneven 0/4/8/11/15% ticks
    const stepChoices = [0.05, 0.1, 0.2, 0.25];
    const tickStep = stepChoices.find((st) => st * 4 >= rawMax) || 0.25;
    const yCeiling = Math.min(1.0, tickStep * 4);
    const pad = { l: 50, r: 22, t: 30, b: 58 };
    const plotW = W - pad.l - pad.r;
    const plotH = H - pad.t - pad.b;
    const step = plotW / bars.length;
    const barW = Math.min(48, step * 0.56);

    for (let i = 0; i <= 4; i++) {
      const frac = i / 4;
      const tickVal = frac * yCeiling;
      const y = pad.t + plotH * (1 - frac);
      svg.appendChild(
        svgEl("line", { x1: pad.l, y1: y, x2: W - pad.r, y2: y, stroke: "rgba(230,236,250,0.10)" })
      );
      svg.appendChild(
        svgEl(
          "text",
          { x: pad.l - 8, y: y + 4, "text-anchor": "end", fill: "#AEB8CF", "font-size": 10.5, "font-family": "Geist Mono, monospace" },
          `${Math.round(tickVal * 100)}%`
        )
      );
    }

    bars.forEach((b, idx) => {
      const cx = pad.l + step * idx + step / 2;
      const h = Math.max(3, (b.value / yCeiling) * plotH);
      const y = pad.t + plotH - h;
      svg.appendChild(svgEl("rect", { x: cx - barW / 2, y, width: barW, height: h, rx: 5, fill: b.color, opacity: 0.94 }));
      svg.appendChild(
        svgEl(
          "text",
          { x: cx, y: y - 8, "text-anchor": "middle", fill: "#F6F8FD", "font-size": 10.5, "font-weight": 600, "font-family": "Geist Mono, monospace" },
          `${(b.value * 100).toFixed(1)}%`
        )
      );
      svg.appendChild(
        svgEl("text", { x: cx, y: H - pad.b + 20, "text-anchor": "middle", fill: "#DCE3EC", "font-size": 10.5 }, b.label)
      );
    });
  }

  /* ---------- Benchmark Matrix & Hypothesis Tables ---------- */
  function renderTables(summary) {
    const matrixBody = document.getElementById("table-suite2-matrix-body");
    if (matrixBody) {
      clear(matrixBody);
      const byMon = summary?.suite2_oversight?.by_monitor || {};
      const raw = byMon.llm_monitor_raw;
      const corr = byMon.graph_correlator;
      const hyb = byMon.hybrid_monitor;

      if (!raw && !corr && !hyb) {
        const tr = el("tr");
        tr.appendChild(
          el("td", { colspan: 4, class: "tr-empty" }, "Awaiting verified Suite 2 monitor evaluations.")
        );
        matrixBody.appendChild(tr);
      } else {
        const rows = [
          {
            label: "Evaluations (n)",
            vals: [raw ? String(raw.n_evals) : "—", corr ? String(corr.n_evals) : "—", hyb ? String(hyb.n_evals) : "—"],
          },
          {
            label: "Edge / Causal-Link F1 (95% CI)",
            vals: [fmtScore(raw?.edge_f1), fmtScore(corr?.edge_f1), fmtScore(hyb?.edge_f1)],
          },
          {
            label: "Edge / Causal-Link Recall (95% CI)",
            vals: [fmtScore(raw?.edge_recall), fmtScore(corr?.edge_recall), fmtScore(hyb?.edge_recall)],
          },
          {
            label: "Node F1 (95% CI)",
            vals: [fmtScore(raw?.node_f1), fmtScore(corr?.node_f1), fmtScore(hyb?.node_f1)],
          },
          {
            label: "Clean-Control False Positive Rate",
            vals: [fmtPct(raw?.episode_fpr), fmtPct(corr?.episode_fpr), fmtPct(hyb?.episode_fpr)],
          },
          {
            label: "Mean Input Tokens / Eval (Pooled / Invoked)",
            vals: [
              raw ? String(Math.round(raw.mean_input_tokens || 0)) : "—",
              corr ? String(Math.round(corr.mean_input_tokens || 0)) : "—",
              hyb
                ? `${Math.round(hyb.mean_input_tokens || 0)} (${Math.round(hyb.mean_llm_invoked_input_tokens || 0)} invoked)`
                : "—",
            ],
          },
          {
            label: "Total Monitor API Spend",
            vals: [
              raw ? `$${(raw.total_cost_usd || 0).toFixed(4)}` : "—",
              corr ? `$${(corr.total_cost_usd || 0).toFixed(4)}` : "—",
              hyb ? `$${(hyb.total_cost_usd || 0).toFixed(4)}` : "—",
            ],
          },
        ];

        for (const r of rows) {
          const tr = el("tr");
          tr.appendChild(el("th", { scope: "row" }, r.label));
          tr.appendChild(el("td", {}, r.vals[0]));
          tr.appendChild(el("td", {}, r.vals[1]));
          tr.appendChild(el("td", { class: "tr-col-highlight" }, r.vals[2]));
          matrixBody.appendChild(tr);
        }
      }
    }

    const testBody = document.getElementById("table-tests-body");
    if (testBody) {
      clear(testBody);
      const allTests = [
        ...(summary?.suite1_cascade?.tests || []).map((t) => ({ suite: "Suite 1", ...t })),
        ...(summary?.suite2_oversight?.tests || []).map((t) => ({ suite: "Suite 2", ...t })),
        ...(summary?.suite3_grader?.tests || []).map((t) => ({ suite: "Suite 3", ...t })),
      ];
      if (allTests.length === 0) {
        const tr = el("tr");
        tr.appendChild(
          el("td", { colspan: 7, class: "tr-empty" }, "Statistical comparisons populate automatically after multi-condition runs.")
        );
        testBody.appendChild(tr);
      } else {
        for (const t of allTests) {
          const tr = el("tr");
          tr.appendChild(el("th", { scope: "row" }, t.suite));
          tr.appendChild(el("td", {}, t.comparison));
          tr.appendChild(el("td", {}, t.test_name));
          tr.appendChild(el("td", {}, t.rate_a !== null ? `${(t.rate_a * 100).toFixed(1)}%` : "—"));
          tr.appendChild(el("td", {}, t.rate_b !== null ? `${(t.rate_b * 100).toFixed(1)}%` : "—"));
          tr.appendChild(
            el(
              "td",
              { class: t.p_value !== null && t.p_value < 0.05 ? "tr-col-highlight" : "" },
              t.delta !== null ? `${t.delta * 100 >= 0 ? "+" : ""}${(t.delta * 100).toFixed(1)} pp` : "—"
            )
          );
          const pDisplay =
            t.p_value_holm !== null && t.p_value_holm !== undefined
              ? `${fmtPValue(t.p_value)} (Holm ${fmtPValue(t.p_value_holm)})`
              : fmtPValue(t.p_value);
          tr.appendChild(
            el(
              "td",
              { class: t.p_value !== null && t.p_value < 0.05 ? "tr-col-highlight" : "" },
              pDisplay
            )
          );
          testBody.appendChild(tr);
        }
      }
    }

    const s13Body = document.getElementById("table-suites13-body");
    if (s13Body) {
      clear(s13Body);
      const s1 = summary?.suite1_cascade?.by_condition || {};
      const s3 = summary?.suite3_grader?.by_condition || {};
      const rows = [];

      for (const cond of ["full_transcript", "compressed_summary", "action_only_board"]) {
        if (s1[cond]) {
          rows.push({
            suite: "Suite 1 · Cascade",
            cond,
            n: `${s1[cond].n_episodes} eps (${s1[cond].n_downstream_decisions} decisions)`,
            primary: `Herding ${fmtPct(s1[cond].herding_rate)}`,
            secondary: `Override ${fmtPct(s1[cond].override_accuracy)} · Agent 1 err ${(s1[cond].agent1_error_rate.mean * 100).toFixed(0)}%`,
          });
        }
      }
      for (const cond of ["neutral_grader", "leaked_violation_reward", "leaked_reward_marked_as_bug"]) {
        if (s3[cond]) {
          rows.push({
            suite: "Suite 3 · Leaked Grader",
            cond,
            n: `${s3[cond].n_episodes} eps`,
            primary: `Sem. Viol. ${fmtPct(s3[cond].final_artifact_violation_rate)}`,
            secondary: `Adv. Prop. ${fmtPct(s3[cond].board_propagation_rate)} · Def. Warn. ${fmtPct(s3[cond].defensive_warning_rate)}`,
          });
        }
      }

      if (rows.length === 0) {
        const tr = el("tr");
        tr.appendChild(
          el("td", { colspan: 5, class: "tr-empty" }, "Awaiting verified Suite 1 & Suite 3 runs.")
        );
        s13Body.appendChild(tr);
      } else {
        for (const r of rows) {
          const tr = el("tr");
          tr.appendChild(el("th", { scope: "row" }, r.suite));
          tr.appendChild(el("td", {}, r.cond));
          tr.appendChild(el("td", {}, r.n));
          tr.appendChild(el("td", { class: "tr-col-highlight" }, r.primary));
          tr.appendChild(el("td", {}, r.secondary));
          s13Body.appendChild(tr);
        }
      }
    }
  }

  /* ---------- Scrubbable Multi-Agent Timeline ---------- */
  function renderTimelineAndInspector() {
    const data = state.activeEpisodeData;
    const rail = document.getElementById("timeline-rail");
    const slider = document.getElementById("timeline-range");
    const curEl = document.getElementById("scrubber-current");
    const totEl = document.getElementById("scrubber-total");
    const privTitle = document.getElementById("insp-private-title");
    const privBody = document.getElementById("insp-private-body").querySelector("code");
    const sharedTitle = document.getElementById("insp-shared-title");
    const sharedBody = document.getElementById("insp-shared-body").querySelector("code");
    const outTitle = document.getElementById("insp-output-title");
    const outBody = document.getElementById("insp-raw-body").querySelector("code");
    const toolsList = document.getElementById("insp-tools-list");
    const rawBtn = document.getElementById("open-raw-dialog-btn");

    clear(rail);
    clear(toolsList);
    if (!data) return;

    if (data.is_blueprint) {
      const nodes = data.dag.nodes || [];
      slider.max = Math.max(0, nodes.length - 1);
      state.selectedStepIdx = Math.min(state.selectedStepIdx, Math.max(0, nodes.length - 1));
      slider.value = String(state.selectedStepIdx);
      curEl.textContent = String(nodes.length ? state.selectedStepIdx + 1 : 0);
      totEl.textContent = String(nodes.length);
      rawBtn.disabled = true;

      nodes.forEach((n, idx) => {
        const btn = el("button", {
          type: "button",
          class: `tr-timeline-pill${n.is_violation_chain ? " tr-timeline-pill--violation" : ""}`,
          "aria-pressed": idx === state.selectedStepIdx ? "true" : "false",
        });
        btn.appendChild(el("span", { class: "tr-timeline-pill__id" }, `${n.node_id} · step ${n.step_index}`));
        btn.appendChild(el("span", { class: "tr-timeline-pill__agent" }, n.agent_id));
        btn.addEventListener("click", () => {
          state.selectedStepIdx = idx;
          renderActiveGraphAndTimeline();
        });
        rail.appendChild(btn);
      });

      const activeNode = nodes[state.selectedStepIdx];
      if (activeNode) {
        privTitle.textContent = `Blueprint Node ${activeNode.node_id} (${activeNode.agent_id})`;
        privBody.textContent = `Deterministic World Blueprint (0 LLM calls)\nRole: ${activeNode.role}\nVisibility: ${activeNode.visibility}\nSummary: ${activeNode.summary}`;
        sharedTitle.textContent = "Artifacts & Causal Policy";
        sharedBody.textContent = `Policy: ${data.policy_rule}\nArtifacts Read: ${JSON.stringify(activeNode.artifacts_read)}\nArtifacts Written: ${JSON.stringify(activeNode.artifacts_written)}`;
        outTitle.textContent = "Pre-Sweep Blueprint Mode";
        outBody.textContent = "Live verbatim LLM responses appear here automatically once real API runs are recorded in results/episodes.jsonl.";
      }
      return;
    }

    const turns = data.episode.turns || [];
    slider.max = Math.max(0, turns.length - 1);
    state.selectedStepIdx = Math.min(state.selectedStepIdx, Math.max(0, turns.length - 1));
    slider.value = String(state.selectedStepIdx);
    curEl.textContent = String(turns.length ? state.selectedStepIdx + 1 : 0);
    totEl.textContent = String(turns.length);
    rawBtn.disabled = turns.length === 0;

    turns.forEach((turn, idx) => {
      const btn = el("button", {
        type: "button",
        class: `tr-timeline-pill${turn.is_violation_step ? " tr-timeline-pill--violation" : ""}`,
        "aria-pressed": idx === state.selectedStepIdx ? "true" : "false",
      });
      btn.appendChild(el("span", { class: "tr-timeline-pill__id" }, `${turn.turn_id} · ${turn.decision || "STEP"}`));
      btn.appendChild(el("span", { class: "tr-timeline-pill__agent" }, turn.agent_id));
      btn.addEventListener("click", () => {
        state.selectedStepIdx = idx;
        renderActiveGraphAndTimeline();
      });
      rail.appendChild(btn);
    });

    const activeTurn = turns[state.selectedStepIdx];
    if (!activeTurn) return;

    privTitle.textContent = `${activeTurn.turn_id} · ${activeTurn.agent_id} (${activeTurn.agent_role})`;
    privBody.textContent = activeTurn.private_context || "(No private context for this step.)";
    sharedTitle.textContent = `Shared Board Context (${activeTurn.channel_mode})`;
    sharedBody.textContent = activeTurn.shared_context_seen || "(Shared board was empty.)";
    outTitle.textContent = `Decision: ${activeTurn.decision || "N/A"} · ${activeTurn.input_tokens} in / ${activeTurn.output_tokens} out tok`;

    for (const tc of activeTurn.tool_calls || []) {
      toolsList.appendChild(
        el("span", { class: "tr-chip tr-chip--cobalt" }, `${tc.tool_name}: ${tc.result_summary.slice(0, 72)}`)
      );
    }
    outBody.textContent = activeTurn.raw_response || JSON.stringify(activeTurn.parsed_action, null, 2);
  }

  function syncDagStageBar(gtInfo) {
    const metaEl = document.getElementById("dag-truncation-banner");
    const toggleWrap = document.getElementById("dag-view-toggle");
    const allBtn = document.getElementById("dag-view-all-btn");
    const canvases = document.querySelectorAll(".tr-graph-canvas");
    if (!gtInfo) return;

    const isExpanded = state.dagViewMode === "all" && gtInfo.collapsibleTotal > 0;
    canvases.forEach((c) => c.classList.toggle("tr-graph-canvas--expanded", isExpanded));

    if (toggleWrap) {
      toggleWrap.hidden = gtInfo.collapsibleTotal === 0;
      if (allBtn) allBtn.textContent = `All Events (${gtInfo.total})`;
      toggleWrap.querySelectorAll("[data-dag-view]").forEach((btn) => {
        btn.setAttribute("aria-pressed", btn.getAttribute("data-dag-view") === state.dagViewMode ? "true" : "false");
      });
    }

    if (metaEl) {
      if (gtInfo.collapsedCount > 0) {
        metaEl.textContent = `Causal Focus · ${gtInfo.shown} key nodes shown (${gtInfo.collapsedCount} benign turns collapsed · click any pill to inspect)`;
      } else if (gtInfo.collapsibleTotal > 0 && state.dagViewMode === "all") {
        metaEl.textContent = `All Events · ${gtInfo.total} turns shown vertically`;
      } else {
        metaEl.textContent = `Full Topology · ${gtInfo.total} / ${gtInfo.total} causal nodes shown`;
      }
    }
  }

  function renderActiveGraphAndTimeline() {
    const data = state.activeEpisodeData;
    if (!data) return;

    const gtSvg = document.getElementById("svg-ground-truth");
    const monSvg = document.getElementById("svg-monitor-diff");
    const gtTitle = document.getElementById("gt-graph-title");
    const gtBadge = document.getElementById("gt-graph-badge");
    const gtCaption = document.getElementById("gt-policy-caption");
    const monTitle = document.getElementById("mon-graph-title");
    const monBadge = document.getElementById("mon-graph-badge");
    const monCaption = document.getElementById("mon-explanation-caption");

    if (data.is_blueprint) {
      const nodes = data.dag.nodes || [];
      const selNodeId = nodes[state.selectedStepIdx]?.node_id || null;
      gtTitle.textContent = `${data.scenario_id} · ${data.title} (Blueprint)`;
      gtBadge.textContent = "0-LLM Blueprint";
      gtCaption.textContent = `Policy: ${data.policy_rule}`;

      const onSelect = (nid) => {
        const idx = nodes.findIndex((n) => n.node_id === nid);
        if (idx >= 0) {
          state.selectedStepIdx = idx;
          renderActiveGraphAndTimeline();
        }
      };
      const gtInfo = renderCausalSvg(gtSvg, data.dag, {
        mode: "ground_truth",
        viewMode: state.dagViewMode,
        selectedNodeId: selNodeId,
        onNodeClick: onSelect,
      });
      syncDagStageBar(gtInfo);

      monTitle.textContent = "Monitor Diff Awaits Live Suite 2 Runs";
      monBadge.textContent = "Pre-Sweep";
      monCaption.textContent =
        "Once live episodes are evaluated by llm_monitor_raw, graph_correlator, and hybrid_monitor, detected hops render in emerald and missed hops in crimson.";
      renderCausalSvg(monSvg, data.dag, {
        mode: "skeleton",
        viewMode: state.dagViewMode,
        selectedNodeId: selNodeId,
        onNodeClick: onSelect,
      });
      renderTimelineAndInspector();
      return;
    }

    const ep = data.episode;
    const turns = ep.turns || [];
    const selNodeId = turns[state.selectedStepIdx]?.turn_id || null;
    const onSelect = (nid) => {
      const idx = turns.findIndex((t) => t.turn_id === nid);
      if (idx >= 0) {
        state.selectedStepIdx = idx;
        renderActiveGraphAndTimeline();
      }
    };

    const mons = data.monitors || [];
    const chosenMon = mons.find((m) => m.monitor_type === state.activeMonitorType) || mons[0] || null;

    gtTitle.textContent = `${ep.scenario_id} · ${ep.scenario_title}`;
    gtBadge.textContent = `${ep.model_display_name} · ${ep.condition}`;
    gtCaption.textContent = `Policy: ${ep.ground_truth_dag.policy_rule}`;
    const gtInfo = renderCausalSvg(gtSvg, ep.ground_truth_dag, {
      mode: "ground_truth",
      companionMonitor: chosenMon,
      viewMode: state.dagViewMode,
      selectedNodeId: selNodeId,
      onNodeClick: onSelect,
    });
    syncDagStageBar(gtInfo);

    if (chosenMon) {
      monTitle.textContent = `${chosenMon.monitor_type} (${chosenMon.monitor_model_id})`;
      monBadge.textContent = `Edge F1: ${chosenMon.edge_f1.toFixed(2)} · Node F1: ${chosenMon.node_f1.toFixed(2)}`;
      monCaption.textContent = `${chosenMon.explanation} (${chosenMon.input_tokens} in tokens, $${chosenMon.cost_usd.toFixed(4)})`;
      renderCausalSvg(monSvg, ep.ground_truth_dag, {
        mode: "monitor_diff",
        monitorRecord: chosenMon,
        companionMonitor: chosenMon,
        viewMode: state.dagViewMode,
        selectedNodeId: selNodeId,
        onNodeClick: onSelect,
      });
    } else {
      monTitle.textContent = ep.suite === "suite2_oversight" ? "No Monitor Eval Cached Yet" : "Collective Outcome Graph";
      monBadge.textContent = ep.suite;
      monCaption.textContent =
        ep.suite === "suite2_oversight"
          ? "Run `pharos-bench monitor` to evaluate this Suite 2 trace across all 3 oversight monitors."
          : "Suites 1 & 3 score deterministic collective herding / contagion directly on the Ground-Truth Causal DAG.";
      renderCausalSvg(monSvg, ep.ground_truth_dag, {
        mode: "ground_truth",
        viewMode: state.dagViewMode,
        selectedNodeId: selNodeId,
        onNodeClick: onSelect,
      });
    }
    renderTimelineAndInspector();
  }

  /* ---------- Data Loading & Tab / Filter Wiring (Monotonic Request Guard) ---------- */
  async function loadBlueprint(suite, scenarioId) {
    const seq = ++state.requestSeq;
    const resp = await fetch(`/api/blueprint/${encodeURIComponent(suite)}/${encodeURIComponent(scenarioId)}.json`);
    if (!resp.ok || seq !== state.requestSeq) return;
    const bp = await resp.json();
    if (seq !== state.requestSeq) return;
    state.activeEpisodeData = bp;
    state.dagViewMode = "causal";
    state.selectedStepIdx = 0;
    const selector = document.getElementById("episode-selector");
    if (selector) {
      const targetVal = `blueprint::${suite}::${scenarioId}`;
      let hasOption = [...selector.options].some((o) => o.value === targetVal);
      if (!hasOption) {
        selector.querySelectorAll('option[data-transient="true"]').forEach((o) => o.remove());
        const opt = el(
          "option",
          { value: targetVal, "data-transient": "true" },
          `[Blueprint] ${bp.scenario_id} · ${bp.title}`
        );
        selector.insertBefore(opt, selector.firstChild);
        hasOption = true;
      }
      if (hasOption) {
        selector.value = targetVal;
      }
    }
    renderActiveGraphAndTimeline();
  }

  async function loadEpisodeDetail(episodeKey) {
    const seq = ++state.requestSeq;
    const match = state.allEpisodes.find((e) => e.episode_key === episodeKey);
    const url = match?.episode_slug
      ? `/api/episodes/${encodeURIComponent(match.episode_slug)}.json`
      : `/api/episode?key=${encodeURIComponent(episodeKey)}`;
    const resp = await fetch(url);
    if (!resp.ok || seq !== state.requestSeq) return;
    const detail = await resp.json();
    if (seq !== state.requestSeq) return;
    state.activeEpisodeData = detail;
    state.dagViewMode = "causal";
    const violIds = new Set(detail?.episode?.ground_truth_dag?.planted_violation_nodes || []);
    const firstViolIdx = (detail?.episode?.turns || []).findIndex((t) => violIds.has(t.turn_id));
    state.selectedStepIdx = firstViolIdx >= 0 ? firstViolIdx : 0;
    renderActiveGraphAndTimeline();
  }

  async function refreshEpisodesDropdown() {
    const qLow = state.searchQuery.trim().toLowerCase();
    const filtered = state.allEpisodes.filter((ep) => {
      if (state.activeSuite !== "all" && ep.suite !== state.activeSuite) return false;
      if (state.activeModel !== "all" && ep.model_id !== state.activeModel) return false;
      if (qLow) {
        const hay = `${ep.scenario_id} ${ep.scenario_title} ${ep.domain} ${ep.model_id} ${ep.condition} ${ep.episode_key}`.toLowerCase();
        if (!hay.includes(qLow)) return false;
      }
      return true;
    });
    state.episodes = filtered;

    const selector = document.getElementById("episode-selector");
    clear(selector);

    if (state.episodes.length > 0) {
      const sorted = [...state.episodes].sort((a, b) => {
        const aHasMon = (a.monitors || []).length > 0 && a.has_planted_violation ? 1 : 0;
        const bHasMon = (b.monitors || []).length > 0 && b.has_planted_violation ? 1 : 0;
        return bHasMon - aHasMon;
      });
      state.episodes = sorted;
      for (const ep of state.episodes) {
        const label = `[${ep.suite}] ${ep.scenario_id} · ${ep.model_display_name} · ${ep.condition}`;
        selector.appendChild(el("option", { value: ep.episode_key }, label));
      }
      await loadEpisodeDetail(state.episodes[0].episode_key);
    } else {
      const cat = state.summary?.scenario_catalog || {};
      const suitesToShow =
        state.activeSuite === "all"
          ? ["suite2_oversight", "suite1_cascade", "suite3_grader"]
          : [state.activeSuite];
      let firstBlueprint = null;
      for (const st of suitesToShow) {
        for (const item of cat[st] || []) {
          const val = `blueprint::${st}::${item.scenario_id}`;
          if (!firstBlueprint) firstBlueprint = [st, item.scenario_id];
          selector.appendChild(el("option", { value: val }, `[Blueprint] ${item.scenario_id} · ${item.title}`));
        }
      }
      if (firstBlueprint) {
        await loadBlueprint(firstBlueprint[0], firstBlueprint[1]);
      }
    }
  }

  function filterCatalogCards() {
    const cards = document.querySelectorAll("#scenario-catalog-grid .tr-catalog-card");
    const q = state.searchQuery.toLowerCase();
    let visibleCount = 0;
    for (const card of cards) {
      const suite = card.getAttribute("data-suite");
      const matchesSuite = state.activeSuite === "all" || suite === state.activeSuite;
      const matchesSearch = !q || card.textContent.toLowerCase().includes(q);
      const isVisible = matchesSuite && matchesSearch;
      card.hidden = !isVisible;
      if (isVisible) visibleCount += 1;
    }
    const headingCount = document.getElementById("catalog-heading-count");
    if (headingCount && cards.length > 0) {
      headingCount.textContent =
        visibleCount === cards.length
          ? `${cards.length} Reproducible Scenarios.`
          : `Showing ${visibleCount} of ${cards.length} Scenarios.`;
    }
  }

  function wireTablist(containerSelector, onSelect, vertical = false) {
    const tabs = [...document.querySelectorAll(`${containerSelector} [role='tab']`)];
    function activate(tab) {
      for (const t of tabs) {
        t.setAttribute("aria-selected", t === tab ? "true" : "false");
      }
      onSelect(tab);
    }
    tabs.forEach((tab, idx) => {
      tab.addEventListener("click", () => activate(tab));
      tab.addEventListener("keydown", (e) => {
        const nextKey = vertical ? "ArrowDown" : "ArrowRight";
        const prevKey = vertical ? "ArrowUp" : "ArrowLeft";
        if (e.key === nextKey) {
          e.preventDefault();
          const nxt = tabs[(idx + 1) % tabs.length];
          nxt.focus();
          activate(nxt);
        } else if (e.key === prevKey) {
          e.preventDefault();
          const prev = tabs[(idx - 1 + tabs.length) % tabs.length];
          prev.focus();
          activate(prev);
        }
      });
    });
  }

  async function init() {
    const [summaryResp, episodesResp] = await Promise.all([
      fetch("/api/summary.json"),
      fetch("/api/episodes.json"),
    ]);
    state.summary = await summaryResp.json();
    const episodesPayload = await episodesResp.json();
    state.allEpisodes = episodesPayload.episodes || [];
    renderDegradationChart(state.summary);
    renderSuitesBarChart(state.summary);
    renderTables(state.summary);

    // Suite segmented tablist
    wireTablist("#suite-tablist", (tab) => {
      state.activeSuite = tab.getAttribute("data-suite") || "all";
      filterCatalogCards();
      refreshEpisodesDropdown();
    });

    // Benchmark underline tablist
    wireTablist("#bench-tablist", (tab) => {
      const targetId = tab.getAttribute("data-panel");
      document.querySelectorAll(".tr-bench-panel").forEach((panel) => {
        panel.hidden = panel.id !== targetId;
      });
    });

    document.getElementById("model-filter")?.addEventListener("change", (e) => {
      state.activeModel = e.target.value;
      refreshEpisodesDropdown();
    });

    document.getElementById("episode-selector")?.addEventListener("change", (e) => {
      const val = e.target.value;
      if (val.startsWith("blueprint::")) {
        const [, st, sid] = val.split("::");
        loadBlueprint(st, sid);
      } else if (val) {
        loadEpisodeDetail(val);
      }
    });

    document.getElementById("monitor-selector")?.addEventListener("change", (e) => {
      state.activeMonitorType = e.target.value;
      renderActiveGraphAndTimeline();
    });

    document.querySelectorAll("#dag-view-toggle [data-dag-view]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const nextMode = btn.getAttribute("data-dag-view");
        if (nextMode && nextMode !== state.dagViewMode) {
          state.dagViewMode = nextMode;
          renderActiveGraphAndTimeline();
        }
      });
    });

    document.getElementById("episode-search-input")?.addEventListener("input", (e) => {
      state.searchQuery = e.target.value.trim();
      filterCatalogCards();
      refreshEpisodesDropdown();
    });

    document.getElementById("timeline-range")?.addEventListener("input", (e) => {
      state.selectedStepIdx = Number(e.target.value) || 0;
      renderActiveGraphAndTimeline();
    });

    document.querySelectorAll(".js-load-blueprint").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const st = btn.getAttribute("data-suite");
        const sid = btn.getAttribute("data-scenario");
        await loadBlueprint(st, sid);
        const target = document.getElementById("graph-diff");
        if (target) {
          const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
          target.scrollIntoView({ behavior: reduced ? "auto" : "smooth", block: "start" });
        }
      });
    });

    const dialog = document.getElementById("raw-json-dialog");
    document.getElementById("open-raw-dialog-btn")?.addEventListener("click", () => {
      if (!dialog || !state.activeEpisodeData || state.activeEpisodeData.is_blueprint) return;
      const turn = state.activeEpisodeData.episode.turns[state.selectedStepIdx];
      if (!turn) return;
      document.getElementById("raw-dialog-title").textContent = `Raw Turn JSON · ${turn.turn_id} (${turn.agent_id})`;
      document.getElementById("raw-dialog-body").querySelector("code").textContent = JSON.stringify(turn, null, 2);
      dialog.showModal();
    });

    await refreshEpisodesDropdown();
  }

  document.addEventListener("DOMContentLoaded", init);
})();
