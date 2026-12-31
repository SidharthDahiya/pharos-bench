/* SwarmGlass Studio Motion Engine — Faithful to https://trident.security/
 * 1. Exact Bayer-dithered animated pixel-wave announcement bar (<canvas class="tr-ann-wave">)
 * 2. Real Scroll-Spy highlighting active navbar section cleanly as user scrolls
 * 3. Pixel-button ScrambleText micro-interaction on hover/focus
 * 4. Living HTML5 <canvas> coastal bay animation (waves, sun glints, drifting sailboat, pulsing lighthouse beacon, parallax)
 * 5. Trust section 5.2s auto-advance progress bar + mouse 3D tilt card
 * Respects prefers-reduced-motion cleanly throughout.
 */

(() => {
  const prefersReduced = () => window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  /* ---------- 0. Mobile Menu Toggle ---------- */
  function initMobileNav() {
    const navToggle = document.getElementById("nav-toggle");
    const primaryNav = document.getElementById("primary-nav");
    if (!navToggle || !primaryNav) return;

    navToggle.addEventListener("click", () => {
      const expanded = navToggle.getAttribute("aria-expanded") === "true";
      navToggle.setAttribute("aria-expanded", String(!expanded));
      primaryNav.classList.toggle("is-open", !expanded);
    });
    primaryNav.querySelectorAll("a").forEach((link) => {
      link.addEventListener("click", () => {
        navToggle.setAttribute("aria-expanded", "false");
        primaryNav.classList.remove("is-open");
      });
    });
  }

  /* ---------- 1. Exact Trident Bayer-Dithered Pixel-Wave Announcement Bar ---------- */
  function initAnnouncementWaves() {
    const bar = document.getElementById("tr-ann-bar");
    const msg = document.getElementById("tr-ann-msg");
    if (!bar || !msg) return;
    const canvases = [...bar.querySelectorAll("canvas.tr-ann-wave")];
    if (canvases.length === 0) return;

    const styles = getComputedStyle(bar);
    const palette = [
      styles.getPropertyValue("--ann-wave-1").trim() || "#dde3ee",
      styles.getPropertyValue("--ann-wave-2").trim() || "#b4c8ff",
      styles.getPropertyValue("--ann-wave-3").trim() || "#7fa0ff",
      styles.getPropertyValue("--ann-wave-4").trim() || "#4c7dff",
      styles.getPropertyValue("--ann-wave-5").trim() || "#2f6bff",
      styles.getPropertyValue("--ann-wave-6").trim() || "#0a42bc",
    ];

    const BAYER = [
      [0, 8, 2, 10],
      [12, 4, 14, 6],
      [3, 11, 1, 9],
      [15, 7, 13, 5],
    ];

    const smoothstep = (u) => (u <= 0 ? 0 : u >= 1 ? 1 : u * u * (3 - 2 * u));
    const clamp = (lo, v, hi) => Math.max(lo, Math.min(hi, v));

    const states = canvases.map((canvas) => ({
      canvas,
      ctx: canvas.getContext("2d"),
      side: canvas.getAttribute("data-side") || "left",
      cssW: 0,
      dpr: 1,
    }));

    function layout() {
      const barRect = bar.getBoundingClientRect();
      const msgRect = msg.getBoundingClientRect();
      const gapPad = barRect.width < 720 ? 14 : 28;
      const dpr = Math.min(window.devicePixelRatio || 1, 2);

      for (const st of states) {
        const avail =
          st.side === "left"
            ? Math.max(0, msgRect.left - barRect.left)
            : Math.max(0, barRect.right - msgRect.right);
        const cssW = Math.max(0, 4 * Math.floor((avail - gapPad) / 4));
        st.cssW = cssW;
        st.dpr = dpr;
        st.canvas.style.width = `${cssW}px`;
        st.canvas.style.height = "40px";
        st.canvas.width = Math.max(1, Math.round(cssW * dpr));
        st.canvas.height = Math.round(40 * dpr);
        if (st.ctx) st.ctx.imageSmoothingEnabled = false;
      }
    }

    let hoverTarget = 0;
    let hoverGain = 0;
    msg.addEventListener("pointerenter", () => {
      hoverTarget = 1;
    });
    msg.addEventListener("pointerleave", () => {
      hoverTarget = 0;
    });
    msg.addEventListener("focus", () => {
      hoverTarget = 1;
    });
    msg.addEventListener("blur", () => {
      hoverTarget = 0;
    });

    function drawFrame(t) {
      hoverGain += (hoverTarget - hoverGain) * 0.06;
      if (Math.abs(hoverTarget - hoverGain) < 0.002) hoverGain = hoverTarget;

      for (const st of states) {
        const { ctx, cssW, dpr } = st;
        if (!ctx || cssW < 8) continue;

        ctx.clearRect(0, 0, st.canvas.width, st.canvas.height);
        const cols = Math.floor(cssW / 4);
        const pxBlock = Math.max(1, Math.round(3 * dpr));

        const v = clamp(76, 0.34 * cssW, 208);
        const yLen = 0.43 * v;
        const fadeSpan = clamp(24, 0.3 * cssW, 128);

        for (let col = 0; col < cols; col++) {
          const cx = 4 * col;
          const xDraw = Math.round(cx * dpr);
          const maskO = smoothstep((cssW - cx) / fadeSpan);
          if (maskO <= 0.01) continue;

          const n = cx / cssW;
          const amp = 3.4 + 3.0 * smoothstep(n / 0.8) + 0.9 * hoverGain * smoothstep(n / 0.6);

          const u = 2 * Math.PI * (cx / v - t / 10);
          const primary = 0.5 + 0.5 * Math.sin(u - 0.7 * Math.sin(u));
          const f = 2 * Math.PI * (cx / yLen - t / 5) + 1.3;
          const secondary = 0.5 + 0.5 * Math.sin(f - 0.6 * Math.sin(f));
          const p = 0.86 * Math.pow(primary, 1.3) + 0.14 * secondary * secondary;
          const waveHeight = Math.floor(1.6 + amp * p);

          for (let row = 0; row < 9; row++) {
            const thr = (BAYER[row & 3][col & 3] + 0.5) / 16;
            if (thr >= maskO) continue;

            const rel = waveHeight - (8 - row);
            let colorIdx = 0;
            if (rel < 0) {
              colorIdx = 0;
            } else if (rel === 0) {
              colorIdx = p > 0.82 && amp > 5.2 && thr < 0.5 ? 5 : 4;
            } else if (rel === 1) {
              colorIdx = 3;
            } else if (rel < 4) {
              colorIdx = 2;
            } else {
              colorIdx = 1;
            }

            ctx.fillStyle = palette[colorIdx];
            const yDraw = Math.round((2 + 4 * row) * dpr);
            ctx.fillRect(xDraw, yDraw, pxBlock, pxBlock);
          }
        }
      }
    }

    layout();
    const ro = new ResizeObserver(() => {
      layout();
      if (prefersReduced()) drawFrame(3.4);
    });
    ro.observe(bar);
    ro.observe(msg);

    if (prefersReduced()) {
      drawFrame(3.4);
      return;
    }

    let rafId = null;
    let visible = true;
    const t0 = performance.now();

    function tick(now) {
      if (!visible) return;
      drawFrame((now - t0) / 1000);
      rafId = requestAnimationFrame(tick);
    }

    const io = new IntersectionObserver((entries) => {
      visible = Boolean(entries[0]?.isIntersecting);
      if (visible && !rafId) {
        rafId = requestAnimationFrame(tick);
      } else if (!visible && rafId) {
        cancelAnimationFrame(rafId);
        rafId = null;
      }
    });
    io.observe(bar);
    rafId = requestAnimationFrame(tick);
  }

  /* ---------- 2. Live Navbar Scroll-Spy Active Section Highlight ---------- */
  function initScrollSpy() {
    const navLinks = [...document.querySelectorAll("#primary-nav a[data-nav-section]")];
    if (navLinks.length === 0) return;

    const pairs = navLinks
      .map((link) => {
        const id = link.getAttribute("data-nav-section");
        const sec = id ? document.getElementById(id) : null;
        return sec ? { link, sec, id } : null;
      })
      .filter(Boolean);

    if (pairs.length === 0) return;

    let lockedId = null;
    let lockTimer = null;

    function setActive(activeId) {
      for (const { link, id } of pairs) {
        if (id === activeId) {
          link.setAttribute("aria-current", "page");
        } else {
          link.removeAttribute("aria-current");
        }
      }
    }

    function syncFromScroll() {
      if (lockedId) return;
      const offset = 155;
      let current = pairs[0].id;
      for (const { sec, id } of pairs) {
        const top = sec.getBoundingClientRect().top;
        if (top <= offset) {
          current = id;
        }
      }
      // If scrolled near the bottom, highlight the last tracked section cleanly
      if (window.scrollY + window.innerHeight >= document.documentElement.scrollHeight - 120) {
        current = pairs[pairs.length - 1].id;
      }
      setActive(current);
    }

    for (const { link, id } of pairs) {
      link.addEventListener("click", () => {
        lockedId = id;
        setActive(id);
        clearTimeout(lockTimer);
        lockTimer = setTimeout(() => {
          lockedId = null;
          syncFromScroll();
        }, 700);
      });
    }

    let scheduled = false;
    window.addEventListener(
      "scroll",
      () => {
        if (scheduled) return;
        scheduled = true;
        requestAnimationFrame(() => {
          scheduled = false;
          syncFromScroll();
        });
      },
      { passive: true }
    );
    window.addEventListener("hashchange", syncFromScroll);
    syncFromScroll();
  }

  /* ---------- 3. Trident ScrambleText Hover Micro-Effect ---------- */
  function initScrambleButtons() {
    if (prefersReduced()) return;
    const CHARS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";
    const buttons = document.querySelectorAll("[data-scramble]");

    buttons.forEach((btn) => {
      const face = btn.querySelector(".tr-notch-btn__face") || btn;
      const original = btn.getAttribute("data-scramble") || face.textContent.trim();
      let raf = null;

      function runScramble() {
        cancelAnimationFrame(raf);
        const start = performance.now();
        const duration = 340;
        const len = original.length;

        function step(now) {
          const progress = Math.min(1, (now - start) / duration);
          const resolved = Math.floor(progress * len);
          let out = "";
          for (let i = 0; i < len; i++) {
            const ch = original[i];
            if (ch === " " || i < resolved) {
              out += ch;
            } else {
              const seed = Math.floor((now / 38 + i * 7) % CHARS.length);
              out += CHARS[seed];
            }
          }
          face.textContent = out;
          if (progress < 1) {
            raf = requestAnimationFrame(step);
          } else {
            face.textContent = original;
          }
        }
        raf = requestAnimationFrame(step);
      }

      btn.addEventListener("pointerenter", runScramble);
      btn.addEventListener("focus", runScramble);
    });
  }

  /* ---------- 4. Living Animated Closing Coastal Bay Canvas (Trident Section 7) ---------- */
  function initClosingCoastCanvas() {
    const wrap = document.getElementById("closing-coast-wrap");
    const img = document.getElementById("closing-coast-img");
    const canvas = document.getElementById("closing-coast-canvas");
    if (!wrap || !img || !canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    // Offscreen clean copy of the source painting for crisp wave-slice sampling
    const srcCanvas = document.createElement("canvas");
    const srcCtx = srcCanvas.getContext("2d");

    // Precompute deterministic specular sun-glint coordinates across the open bay
    const glints = [];
    for (let i = 0; i < 68; i++) {
      const h1 = Math.sin(i * 127.1 + 311.7) * 43758.5453;
      const h2 = Math.sin(i * 269.5 + 183.3) * 43758.5453;
      const fx = h1 - Math.floor(h1);
      const fy = h2 - Math.floor(h2);
      glints.push({
        nx: 0.22 + fx * 0.56,
        ny: 0.725 + fy * 0.24,
        freq: 0.7 + fx * 1.4,
        phase: fy * 90.0,
        size: 1.8 + fy * 3.8,
      });
    }

    let ready = false;
    let visible = false;
    let rafId = null;
    let prevNow = 0;
    let simTime = 0;

    let targetLeanX = 0;
    let leanX = 0;
    let targetLeanY = 0;
    let leanY = 0;

    function sizeCanvas() {
      const rect = wrap.getBoundingClientRect();
      if (rect.width < 10 || rect.height < 10) return;
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const scale = Math.min(1, 2000 / (rect.width * dpr));
      canvas.width = Math.max(1, Math.round(rect.width * dpr * scale));
      canvas.height = Math.max(1, Math.round(rect.height * dpr * scale));
    }

    function computeCoverTransform(W, H, iw, ih) {
      // 1.032x overscan prevents edge gaps during mouse/scroll parallax
      const s = Math.max(W / iw, H / ih) * 1.032;
      const dw = iw * s;
      const dh = ih * s;
      // Anchor toward lower 78% of image (matching CSS object-position: center 78%)
      const dx = (W - dw) * 0.5 + leanX;
      const dy = (H - dh) * 0.78 + leanY;
      return { s, dw, dh, dx, dy };
    }

    function drawSailboat(W, H, t, xf, iw, ih) {
      // 96-second slow rightward drift across open center bay (exact Trident cadence)
      const cycle = (t + 26) % 96;
      const prog = cycle / 96;
      const fadeIn = Math.min(1, cycle / 8);
      const fadeOut = Math.min(1, (96 - cycle) / 9);
      const alpha = fadeIn * fadeOut * 0.94;
      if (alpha <= 0.01) return;

      const normX = 0.27 + prog * 0.44;
      const normY = 0.742 + Math.sin(prog * Math.PI) * 0.016;
      const bx = xf.dx + normX * iw * xf.s;
      const by = xf.dy + normY * ih * xf.s + Math.sin(t * 1.2) * 1.25 * xf.s;
      const roll = Math.sin(t * 0.95 + 0.6) * 0.028;
      const sc = Math.max(0.65, xf.s * 0.95);

      ctx.save();
      ctx.translate(bx, by);
      ctx.rotate(roll);
      ctx.globalAlpha = alpha;

      // Subtle shimmering water reflection below hull
      ctx.save();
      ctx.scale(1, -0.45);
      ctx.globalAlpha = alpha * 0.26;
      ctx.fillStyle = "#f9f5eb";
      ctx.beginPath();
      ctx.moveTo(0, -4 * sc);
      ctx.lineTo(14 * sc, -4 * sc);
      ctx.lineTo(1 * sc, -30 * sc);
      ctx.closePath();
      ctx.fill();
      ctx.restore();

      // Main sail (warm cream gouache white)
      ctx.fillStyle = "#fcf8ef";
      ctx.strokeStyle = "rgba(38, 52, 74, 0.55)";
      ctx.lineWidth = Math.max(0.7, 0.9 * sc);
      ctx.beginPath();
      ctx.moveTo(0, -5 * sc);
      ctx.quadraticCurveTo(9 * sc, -16 * sc, 0.5 * sc, -31 * sc);
      ctx.lineTo(-1 * sc, -5 * sc);
      ctx.closePath();
      ctx.fill();
      ctx.stroke();

      // Forward jib sail
      ctx.fillStyle = "#f4ede0";
      ctx.beginPath();
      ctx.moveTo(2.2 * sc, -5.5 * sc);
      ctx.lineTo(14.5 * sc, -5.2 * sc);
      ctx.quadraticCurveTo(8 * sc, -15 * sc, 2 * sc, -27 * sc);
      ctx.closePath();
      ctx.fill();
      ctx.stroke();

      // Mast & delicate pennant
      ctx.strokeStyle = "#3a352c";
      ctx.lineWidth = Math.max(0.8, 1.0 * sc);
      ctx.beginPath();
      ctx.moveTo(0.4 * sc, -3 * sc);
      ctx.lineTo(0.4 * sc, -33 * sc);
      ctx.stroke();

      // Hull
      ctx.fillStyle = "#323d52";
      ctx.beginPath();
      ctx.moveTo(-11 * sc, -3.8 * sc);
      ctx.lineTo(16 * sc, -4.4 * sc);
      ctx.lineTo(12 * sc, 0.8 * sc);
      ctx.lineTo(-9 * sc, 0.8 * sc);
      ctx.closePath();
      ctx.fill();

      // Tiny bright wake line
      ctx.strokeStyle = "rgba(255, 252, 245, 0.62)";
      ctx.lineWidth = Math.max(0.8, 1.1 * sc);
      ctx.beginPath();
      ctx.moveTo(-12 * sc, 0.8 * sc);
      ctx.lineTo(-26 * sc, 1.3 * sc);
      ctx.stroke();

      ctx.restore();
    }

    function drawFrame(t) {
      if (!ready) return;
      const W = canvas.width;
      const H = canvas.height;
      const iw = srcCanvas.width;
      const ih = srcCanvas.height;
      const xf = computeCoverTransform(W, H, iw, ih);

      ctx.clearRect(0, 0, W, H);
      // 1. Base painted landscape with smooth parallax
      ctx.drawImage(srcCanvas, xf.dx, xf.dy, xf.dw, xf.dh);

      // 2. Living ocean swell displacement across the open bay & foreground surf
      const horizonY = xf.dy + 0.715 * ih * xf.s;
      const waterStartY = Math.max(0, Math.floor(horizonY));
      const stripH = Math.max(2, Math.round(3 * xf.s));
      const leftCliffX = xf.dx + 0.14 * iw * xf.s;
      const rightCliffX = xf.dx + 0.84 * iw * xf.s;

      for (let y = waterStartY; y < H; y += stripH) {
        const depth = Math.max(0, Math.min(1, (y - horizonY) / Math.max(1, H - horizonY)));
        // Open bay widens cleanly toward the bottom surf
        const bayLeft = Math.max(0, leftCliffX * (1 - depth * 0.42));
        const bayRight = Math.min(W, rightCliffX + (W - rightCliffX) * depth * 0.35);
        const bayW = bayRight - bayLeft;
        if (bayW <= 10) continue;

        const z = 1 / (0.25 + depth);
        const waveA = Math.sin(depth * 18 - t * 1.15 + z * 0.9);
        const waveB = Math.sin(depth * 29 + t * 0.78 - z * 1.2);
        const shiftX = (0.7 + 4.4 * depth) * (waveA + 0.45 * waveB) * xf.s * 0.42;

        const srcY = Math.max(0, Math.min(ih - 2, (y - xf.dy) / xf.s));
        const srcX = Math.max(0, Math.min(iw - 2, (bayLeft - xf.dx) / xf.s));
        const srcW = Math.min(iw - srcX, bayW / xf.s);
        const srcH = Math.min(ih - srcY, stripH / xf.s);

        ctx.drawImage(
          srcCanvas,
          srcX,
          srcY,
          srcW,
          srcH,
          bayLeft + shiftX,
          y,
          bayW,
          stripH + 0.5
        );

        // Subtle luminous wave crest highlight
        const crest = Math.max(0, waveA * 0.6 + waveB * 0.4);
        if (crest > 0.62) {
          ctx.fillStyle = `rgba(255, 250, 238, ${(crest - 0.62) * (0.08 + 0.14 * depth)})`;
          ctx.fillRect(bayLeft, y, bayW, Math.max(1, stripH * 0.55));
        }
      }

      // 3. Sparkling specular sun-glints across the bay
      for (const g of glints) {
        const pulse = Math.pow(Math.max(0, Math.sin(t * g.freq + g.phase)), 14);
        if (pulse < 0.04) continue;
        const gx = xf.dx + g.nx * iw * xf.s;
        const gy = xf.dy + g.ny * ih * xf.s;
        if (gy < horizonY || gy > H) continue;
        ctx.fillStyle = `rgba(255, 246, 214, ${pulse * 0.72})`;
        ctx.beginPath();
        ctx.ellipse(gx, gy, g.size * xf.s, Math.max(0.7, g.size * 0.28 * xf.s), 0, 0, Math.PI * 2);
        ctx.fill();
      }

      // 4. Gently drifting classical sailboat
      drawSailboat(W, H, t, xf, iw, ih);

      // 5. Pulsing warm golden lighthouse lantern glow (exact sampled coordinate 0.1979, 0.5675)
      const lx = xf.dx + 0.1979 * iw * xf.s;
      const ly = xf.dy + 0.5675 * ih * xf.s;
      const glowOn = 0.72 + 0.28 * Math.sin(t * 1.1);
      const outerR = 64 * xf.s;
      const grad = ctx.createRadialGradient(lx, ly, 1, lx, ly, outerR);
      grad.addColorStop(0, `rgba(255, 238, 170, ${0.58 * glowOn})`);
      grad.addColorStop(0.28, `rgba(255, 222, 132, ${0.24 * glowOn})`);
      grad.addColorStop(1, "rgba(255, 222, 132, 0)");
      ctx.fillStyle = grad;
      ctx.beginPath();
      ctx.arc(lx, ly, outerR, 0, Math.PI * 2);
      ctx.fill();

      // 6. Subtle distant coastal birds drifting calmly above the bay
      ctx.strokeStyle = "rgba(56, 68, 86, 0.45)";
      ctx.lineWidth = Math.max(1, 1.1 * xf.s);
      for (let b = 0; b < 2; b++) {
        const bp = ((t * (0.0085 + b * 0.0022) + b * 0.37) % 1);
        const bx = xf.dx + (0.28 + bp * 0.44) * iw * xf.s;
        const by = xf.dy + (0.44 + b * 0.06 + Math.sin(t * 0.8 + b * 2) * 0.012) * ih * xf.s;
        const flap = Math.sin(t * 4.4 + b * 2.1) * 2.8 * xf.s;
        const span = (5.5 - b * 1.1) * xf.s;
        ctx.beginPath();
        ctx.moveTo(bx - span, by + flap);
        ctx.quadraticCurveTo(bx - span * 0.4, by - 2.2 * xf.s, bx, by);
        ctx.quadraticCurveTo(bx + span * 0.4, by - 2.2 * xf.s, bx + span, by + flap);
        ctx.stroke();
      }
    }

    function onLoad() {
      srcCanvas.width = img.naturalWidth || 1344;
      srcCanvas.height = img.naturalHeight || 756;
      srcCtx.drawImage(img, 0, 0);
      sizeCanvas();
      ready = true;
      canvas.setAttribute("data-live", "");
      drawFrame(0);
    }

    if (img.complete && img.naturalWidth > 0) {
      onLoad();
    } else {
      img.addEventListener("load", onLoad, { once: true });
    }

    window.addEventListener(
      "pointermove",
      (e) => {
        if (e.pointerType !== "mouse" || prefersReduced()) return;
        targetLeanX = (0.5 - e.clientX / Math.max(1, window.innerWidth)) * 22;
      },
      { passive: true }
    );

    window.addEventListener(
      "scroll",
      () => {
        if (prefersReduced()) return;
        const r = wrap.getBoundingClientRect();
        const prog = Math.max(0, Math.min(1, (window.innerHeight - r.top) / Math.max(1, r.height + window.innerHeight * 0.5)));
        targetLeanY = -(1 - prog) * 14;
      },
      { passive: true }
    );

    const ro = new ResizeObserver(() => {
      sizeCanvas();
      if (ready) drawFrame(simTime);
    });
    ro.observe(wrap);

    function loop(now) {
      if (!visible) return;
      rafId = requestAnimationFrame(loop);
      if (now - prevNow < 32) return; // Trident ~30fps power-friendly cadence
      const dt = prevNow ? Math.min(0.1, (now - prevNow) / 1000) : 0.032;
      prevNow = now;
      simTime += dt;

      const k = 1 - Math.exp(-5 * dt);
      leanX += (targetLeanX - leanX) * k;
      leanY += (targetLeanY - leanY) * k;
      drawFrame(simTime);
    }

    if (prefersReduced()) return;

    const io = new IntersectionObserver(
      (entries) => {
        visible = Boolean(entries[0]?.isIntersecting);
        if (visible && !rafId) {
          prevNow = performance.now();
          rafId = requestAnimationFrame(loop);
        } else if (!visible && rafId) {
          cancelAnimationFrame(rafId);
          rafId = null;
        }
      },
      { rootMargin: "260px" }
    );
    io.observe(wrap);
  }

  /* ---------- 5. Trust Section 5.2s Auto-Advance & Subtle 3D Tilt ---------- */
  function initTrustMotion() {
    const tablist = document.getElementById("trust-tablist");
    const stage = document.getElementById("tr-trust-stage");
    if (!tablist || !stage) return;

    const tabs = [...tablist.querySelectorAll("[role='tab']")];
    const section = tablist.closest(".tr-trust-grid");
    if (tabs.length === 0 || !section) return;

    let userInteracted = false;
    let activeIdx = 0;

    function selectIndex(idx) {
      activeIdx = idx % tabs.length;
      tabs.forEach((t, i) => {
        const isSel = i === activeIdx;
        t.setAttribute("aria-selected", isSel ? "true" : "false");
        // Restart CSS hairline fill animation cleanly
        const bar = t.querySelector(".tr-trust-hair > span");
        if (bar) {
          bar.style.animation = "none";
          void bar.offsetWidth;
          bar.style.animation = "";
        }
      });
      document.querySelectorAll(".tr-trust-card").forEach((card) => {
        card.hidden = card.id !== `trust-panel-${activeIdx}`;
      });
    }

    // Stop auto-advance once user clicks or keyboard-navigates manually
    tabs.forEach((t, i) => {
      t.addEventListener("click", () => {
        userInteracted = true;
        section.removeAttribute("data-pass");
        selectIndex(i);
      });
      t.addEventListener("keydown", (e) => {
        if (e.key === "ArrowDown" || e.key === "ArrowUp") {
          e.preventDefault();
          userInteracted = true;
          section.removeAttribute("data-pass");
          const nxt = e.key === "ArrowDown" ? (i + 1) % tabs.length : (i - 1 + tabs.length) % tabs.length;
          tabs[nxt].focus();
          selectIndex(nxt);
        }
      });
      const bar = t.querySelector(".tr-trust-hair > span");
      if (bar) {
        bar.addEventListener("animationend", () => {
          if (!userInteracted && section.hasAttribute("data-pass")) {
            selectIndex(activeIdx + 1);
          }
        });
      }
    });

    if (!prefersReduced()) {
      const io = new IntersectionObserver(
        (entries) => {
          if (entries[0]?.isIntersecting && !userInteracted) {
            section.setAttribute("data-pass", "");
          } else {
            section.removeAttribute("data-pass");
          }
        },
        { threshold: 0.35 }
      );
      io.observe(section);

      // Subtle mouse-reactive 3D card tilt on the trust stage
      stage.addEventListener("pointermove", (e) => {
        if (e.pointerType !== "mouse") return;
        const r = stage.getBoundingClientRect();
        const px = (e.clientX - r.left) / Math.max(1, r.width) - 0.5;
        const py = (e.clientY - r.top) / Math.max(1, r.height) - 0.5;
        stage.style.setProperty("--px", px.toFixed(3));
        stage.style.setProperty("--py", py.toFixed(3));
      });
      stage.addEventListener("pointerleave", () => {
        stage.style.setProperty("--px", "0");
        stage.style.setProperty("--py", "0");
      });
    }
  }

  document.addEventListener("DOMContentLoaded", () => {
    initMobileNav();
    initAnnouncementWaves();
    initScrollSpy();
    initScrambleButtons();
    initClosingCoastCanvas();
    initTrustMotion();
  });
})();
