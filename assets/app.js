/* No Harness Fits All: project page. All numbers come from the paper's result files. */
(() => {
  const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => [...r.querySelectorAll(s)];
  const NS = "http://www.w3.org/2000/svg";
  const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();

  /* ------------------------------------------------------------------ data */
  const EXP1 = {
    budgets: [0.15, 0.30, 0.50, 0.75],
    series: [
      { id: "lead-haiku",  name: "Opus lead + Haiku helpers",  color: "--haiku",   team: true,  acc: [29.2, 100, 100, 100],   all: 82.3, cps: 0.320 },
      { id: "single-sonnet", name: "Single Sonnet",            color: "--sonnet", team: false, acc: [45.8, 79.2, 100, 95.8], all: 80.2, cps: 0.265 },
      { id: "single-haiku", name: "Single Haiku",              color: "--haiku",  team: false, acc: [66.7, 75.0, 70.8, 79.2], all: 72.9, cps: 0.040 },
      { id: "single-opus", name: "Single Opus",                color: "--opus",   team: false, acc: [20.8, 54.2, 83.3, 95.8], all: 63.5, cps: 0.447 },
      { id: "lead-sonnet", name: "Opus lead + Sonnet helpers", color: "--sonnet", team: true,  acc: [4.2, 20.8, 37.5, 83.3],  all: 36.5, cps: 1.091 },
      { id: "lead-opus",   name: "Opus lead + Opus helpers",   color: "--opus",   team: true,  acc: [4.2, 25.0, 37.5, 45.8],  all: 28.1, cps: 1.575 },
    ],
  };
  // accuracy change in points vs. the model's standard harness (24 paired tasks); p from exact McNemar tests
  const EXP2 = {
    base: { Sonnet: 95.8, Haiku: 70.8 },
    rows: [
      ["One tool call per turn",   -45.8, 0.001, -62.5, 0.00006],
      ["Context clearing",         -33.3, 0.021,  -4.2, 1.0],
      ["Context clearing + notes", -16.7, 0.219,  -8.3, 0.727],
      ["Self-check prompt",         -4.2, 1.0,    -4.2, 1.0],
      ["Batch reading",              4.2, 1.0,    -8.3, 0.5],
      ["Effort: high",               4.2, 1.0,     0.0, 1.0],
      ["Effort: low",                4.2, 1.0,     4.2, 1.0],
      ["Budget hidden",              4.2, 1.0,     4.2, 1.0],
      ["No search tool",             4.2, 1.0,     4.2, 1.0],
      ["Paged reading",              4.2, 1.0,     8.3, 0.688],
    ],
  };
  const EXP3 = [
    { m: "Haiku",  color: "--haiku",  a: 64.6, b: 85.4, at: 65, bt: 85, d: "+20", p: "0.013", wl: "12 / 2", docs: "129 → 142", cpsA: 0.047, cpsB: 0.081 },
    { m: "Sonnet", color: "--sonnet", a: 89.6, b: 75.0, at: 90, bt: 75, d: "−15", p: "0.065", wl: "2 / 9",  docs: "48 → 22",  cpsA: 0.289, cpsB: null },
    { m: "Opus",   color: "--opus",   a: 75.0, b: 62.5, at: 75, bt: 62, d: "−13", p: "0.146", wl: "3 / 9",  docs: "15 → 5",   cpsA: 0.436, cpsB: 0.599 },
  ];
  const TEAM3 = 93.8;
  const EXP3B = {
    versions: [
      { id: "std", name: "Standard harness",                 color: "--muted" },
      { id: "v3",  name: "Failure-driven, with pacing",      color: "--haiku" },
      { id: "np",  name: "Failure-driven, pacing removed",   color: "--sonnet" },
    ],
    models: [
      { m: "Sonnet", docs: [44, 21, 44], acc: [89, 75, 84], used: [69, 48, 78] },
      { m: "Opus",   docs: [14, 5, 11],  acc: [77, 64, 66], used: [71, 81, 75] },
    ],
  };

  /* ------------------------------------------------------------- helpers */
  function el(tag, attrs = {}, parent) {
    const n = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
    if (parent) parent.appendChild(n);
    return n;
  }
  function svg(container, w, h) {
    const s = el("svg", { viewBox: `0 0 ${w} ${h}`, preserveAspectRatio: "xMidYMid meet" });
    container.appendChild(s);
    return s;
  }
  const fmtPct = (v) => `${Math.round(v)}%`;
  const fmtP = (p) => (p < 0.001 ? "p < 0.001" : `p = ${p.toFixed(3)}`);

  /* tooltip shared by all charts: hover, keyboard focus and tap */
  const tip = $("#tip");
  function showTip(html, x, y) {
    tip.innerHTML = html; tip.hidden = false;
    const r = tip.getBoundingClientRect();
    let left = x + 14, top = y - r.height - 12;
    if (left + r.width > innerWidth - 8) left = x - r.width - 14;
    if (top < 8) top = y + 16;
    tip.style.left = `${left}px`; tip.style.top = `${top}px`;
  }
  const hideTip = () => { tip.hidden = true; };
  function bindTip(node, html) {
    node.setAttribute("tabindex", "0");
    node.setAttribute("role", "img");
    node.setAttribute("aria-label", html.replace(/<[^>]+>/g, " ").replace(/\s+/g, " ").trim());
    node.addEventListener("pointerenter", (e) => showTip(html, e.clientX, e.clientY));
    node.addEventListener("pointermove", (e) => showTip(html, e.clientX, e.clientY));
    node.addEventListener("pointerleave", hideTip);
    node.addEventListener("focus", () => { const r = node.getBoundingClientRect(); showTip(html, r.left + r.width / 2, r.top); });
    node.addEventListener("blur", hideTip);
  }
  addEventListener("scroll", hideTip, { passive: true });

  function table(container, head, rows) {
    const t = document.createElement("table");
    t.innerHTML = `<thead><tr>${head.map((h) => `<th>${h}</th>`).join("")}</tr></thead><tbody>${rows
      .map((r) => `<tr>${r.map((c) => `<td>${c}</td>`).join("")}</tr>`).join("")}</tbody>`;
    container.appendChild(t);
  }

  /* draw-in animation for lines, run when the chart scrolls into view */
  function prepDraw(path) {
    if (reduce) return;
    const len = path.getTotalLength();
    path.style.strokeDasharray = path.dataset.dash ? path.dataset.dash : `${len}`;
    if (!path.dataset.dash) { path.style.strokeDashoffset = `${len}`; }
    else { path.style.opacity = 0; }
    path.style.transition = "stroke-dashoffset 1.4s cubic-bezier(.2,.8,.2,1), opacity .9s ease";
  }
  function runDraw(path) {
    if (reduce) return;
    if (path.dataset.dash) path.style.opacity = 1; else path.style.strokeDashoffset = "0";
  }

  /* --------------------------------------------- Experiment 1: line chart */
  function chartExp1() {
    const box = $("#chartExp1"); if (!box) return;
    const W = 760, H = 380, m = { l: 52, r: 24, t: 16, b: 46 };
    const s = svg(box, W, H);
    const lx = (b) => Math.log(b);
    const x0 = lx(0.15), x1 = lx(0.75);
    const X = (b) => m.l + ((lx(b) - x0) / (x1 - x0)) * (W - m.l - m.r);
    const Y = (v) => m.t + (1 - v / 100) * (H - m.t - m.b);
    const g = el("g", { class: "axis" }, s);
    for (let v = 0; v <= 100; v += 20) {
      el("line", { x1: m.l, x2: W - m.r, y1: Y(v), y2: Y(v), class: "gridl" }, g);
      el("text", { x: m.l - 10, y: Y(v) + 4, "text-anchor": "end" }, g).textContent = `${v}%`;
    }
    EXP1.budgets.forEach((b) => {
      el("text", { x: X(b), y: H - m.b + 22, "text-anchor": "middle" }, g).textContent = `$${b.toFixed(2)}`;
    });
    el("text", { x: (m.l + W - m.r) / 2, y: H - 6, "text-anchor": "middle", class: "lab" }, s).textContent = "Budget per task (log scale)";
    el("text", { x: 14, y: m.t + (H - m.t - m.b) / 2, transform: `rotate(-90 14 ${m.t + (H - m.t - m.b) / 2})`, "text-anchor": "middle", class: "lab" }, s).textContent = "Accuracy";

    const groups = {};
    const paths = [];
    EXP1.series.forEach((sr) => {
      const gg = el("g", { "data-id": sr.id }, s);
      groups[sr.id] = gg;
      const d = sr.acc.map((v, i) => `${i ? "L" : "M"}${X(EXP1.budgets[i])},${Y(v)}`).join(" ");
      const p = el("path", { d, class: "line", stroke: css(sr.color) }, gg);
      if (sr.team) { p.setAttribute("stroke-dasharray", "7 5"); p.dataset.dash = "7 5"; }
      paths.push(p);
      sr.acc.forEach((v, i) => {
        const c = el("circle", { cx: X(EXP1.budgets[i]), cy: Y(v), r: 5, class: "pt", fill: css(sr.color) }, gg);
        bindTip(c, `<b>${sr.name}</b><br>Budget $${EXP1.budgets[i].toFixed(2)}: ${fmtPct(v)} correct (24 tasks)`);
      });
    });
    paths.forEach(prepDraw);
    box._draw = () => paths.forEach(runDraw);

    // legend: click to highlight one setup
    const lg = $("#legendExp1");
    let active = null;
    EXP1.series.forEach((sr) => {
      const b = document.createElement("button");
      b.type = "button"; b.setAttribute("aria-pressed", "false");
      b.innerHTML = `<span class="sw${sr.team ? " dash" : ""}" style="border-color:${css(sr.color)}"></span>${sr.name}`;
      b.addEventListener("click", () => {
        active = active === sr.id ? null : sr.id;
        $$("button", lg).forEach((x) => x.setAttribute("aria-pressed", "false"));
        if (active) b.setAttribute("aria-pressed", "true");
        Object.entries(groups).forEach(([id, gg]) => gg.classList.toggle("dim", !!active && id !== active));
      });
      lg.appendChild(b);
    });
    table($("#tableExp1"), ["Setup", ...EXP1.budgets.map((b) => `$${b.toFixed(2)}`), "All 96 runs", "Cost per solved task"],
      EXP1.series.map((sr) => [sr.name, ...sr.acc.map(fmtPct), `<b>${sr.all.toFixed(1)}%</b>`, `$${sr.cps.toFixed(3)}`]));
  }

  /* ------------------------------------- Experiment 2: diverging bar chart */
  function chartExp2() {
    const box = $("#chartExp2"); if (!box) return;
    const rows = EXP2.rows;
    const W = 860, rowH = 30, m = { l: 190, r: 20, t: 40, b: 34 }, gap = 36;
    const H = m.t + rows.length * rowH + m.b;
    const pw = (W - m.l - m.r - gap) / 2;
    const s = svg(box, W, H);
    const lo = -70, hi = 15;
    const bad = css("--bad"), neutral = css("--muted");
    const bars = [];
    ["Sonnet", "Haiku"].forEach((model, k) => {
      const ox = m.l + k * (pw + gap);
      const X = (v) => ox + ((v - lo) / (hi - lo)) * pw;
      el("text", { x: ox, y: 16, class: "title" }, s).textContent = `${model}`;
      el("text", { x: ox + 58, y: 16, class: "lab" }, s).textContent = `standard harness ${EXP2.base[model].toFixed(0)}%`;
      const g = el("g", { class: "axis" }, s);
      [-60, -40, -20, 0].forEach((t) => {
        el("line", { x1: X(t), x2: X(t), y1: m.t - 8, y2: H - m.b, class: t === 0 ? "base" : "gridl" }, g);
        el("text", { x: X(t), y: H - m.b + 18, "text-anchor": "middle" }, g).textContent = t === 0 ? "0" : `${t}`;
      });
      el("text", { x: ox + pw / 2, y: H - 2, "text-anchor": "middle", class: "lab" }, s).textContent = "Change in accuracy (points)";
      rows.forEach((r, i) => {
        const v = r[1 + k * 2], p = r[2 + k * 2];
        const y = m.t + i * rowH + 6, h = rowH - 12;
        const sig = p < 0.05;
        const x = Math.min(X(0), X(v)), w = Math.max(Math.abs(X(v) - X(0)), v === 0 ? 2 : 0);
        const rect = el("rect", { x, y, width: w, height: h, rx: 3, fill: sig ? bad : neutral, class: "barr", opacity: sig ? 1 : 0.55 }, s);
        rect.dataset.grow = v < 0 ? "left" : "right";
        bars.push(rect);
        if (sig || Math.abs(v) > 10) {
          const t = el("text", { x: X(v) - 6, y: y + h / 2 + 4, "text-anchor": "end", class: "vlab" }, s);
          t.textContent = `${v > 0 ? "+" : "−"}${Math.abs(Math.round(v))}${sig ? ` · ${fmtP(p)}` : ""}`;
        }
        const hit = el("rect", { x: ox, y: m.t + i * rowH, width: pw, height: rowH, class: "hit" }, s);
        bindTip(hit, `<b>${model}: ${r[0]}</b><br>${v >= 0 ? "+" : "−"}${Math.abs(v).toFixed(1)} points vs. standard harness<br>${fmtP(p)}${sig ? " (significant)" : ""}`);
        if (k === 0) el("text", { x: m.l - 12, y: y + h / 2 + 4, "text-anchor": "end", class: "vlab" }, s).textContent = r[0];
      });
    });
    if (!reduce) bars.forEach((b) => {
      b.style.transformBox = "fill-box";
      b.style.transformOrigin = b.dataset.grow === "left" ? "100% 50%" : "0% 50%";
      b.style.transform = "scaleX(0)";
      b.style.transition = "transform 1s cubic-bezier(.2,.8,.2,1)";
    });
    box._draw = () => bars.forEach((b, i) => { b.style.transitionDelay = `${i * 30}ms`; b.style.transform = "scaleX(1)"; });
    $("#legendExp2").innerHTML =
      `<span class="item"><span class="box" style="background:${bad}"></span>Significant drop (p &lt; 0.05)</span>` +
      `<span class="item"><span class="box" style="background:${neutral};opacity:.55"></span>Not significant</span>`;
    table($("#tableExp2"), ["Setting", "Sonnet change", "Sonnet p", "Haiku change", "Haiku p"],
      rows.map((r) => [r[0], `${r[1] > 0 ? "+" : ""}${r[1].toFixed(1)}`, fmtP(r[2]), `${r[3] > 0 ? "+" : ""}${r[3].toFixed(1)}`, fmtP(r[4])]));
  }

  /* --------------------------------------------- Experiment 3: slope chart */
  function chartExp3() {
    const box = $("#chartExp3"); if (!box) return;
    const W = 560, H = 360, m = { l: 48, r: 110, t: 24, b: 40 };
    const s = svg(box, W, H);
    const xa = m.l + 70, xb = W - m.r - 40;
    const Y = (v) => m.t + (1 - (v - 55) / 45) * (H - m.t - m.b);
    const g = el("g", { class: "axis" }, s);
    for (let v = 60; v <= 100; v += 10) {
      el("line", { x1: m.l, x2: W - m.r + 60, y1: Y(v), y2: Y(v), class: "gridl" }, g);
      el("text", { x: m.l - 8, y: Y(v) + 4, "text-anchor": "end" }, g).textContent = `${v}%`;
    }
    el("text", { x: xa, y: H - 12, "text-anchor": "middle", class: "lab" }, s).textContent = "Standard harness";
    el("text", { x: xb, y: H - 12, "text-anchor": "middle", class: "lab" }, s).textContent = "Failure-driven harness";
    const team = el("line", { x1: m.l, x2: W - m.r + 60, y1: Y(TEAM3), y2: Y(TEAM3), stroke: css("--ink2"), "stroke-dasharray": "4 4", "stroke-width": 1.5 }, s);
    el("text", { x: m.l + 4, y: Y(TEAM3) - 7, class: "lab" }, s).textContent = "Best team (Opus lead + Haiku helpers): 94%";
    bindTip(team, "<b>Opus lead + Haiku helpers</b><br>94% on the same held-out tasks<br>$0.302 per solved task");
    const paths = [];
    EXP3.forEach((r) => {
      const c = css(r.color);
      const p = el("path", { d: `M${xa},${Y(r.a)} L${xb},${Y(r.b)}`, class: "line", stroke: c, "stroke-width": 3 }, s);
      paths.push(p);
      [[xa, r.a, "Standard"], [xb, r.b, "Failure-driven"]].forEach(([x, v, h], j) => {
        const pt = el("circle", { cx: x, cy: Y(v), r: 6.5, class: "pt", fill: j ? c : css("--card"), stroke: c, "stroke-width": 2.5 }, s);
        bindTip(pt, `<b>${r.m}, ${h.toLowerCase()} harness</b><br>${v.toFixed(1)}% correct (48 runs)` +
          (j ? `<br>wins / losses vs. standard: ${r.wl}<br>p = ${r.p}` : ""));
      });
      el("text", { x: xa - 12, y: Y(r.a) + 4, "text-anchor": "end", class: "vlab" }, s).textContent = `${r.at}%`;
      const t = el("text", { x: xb + 12, y: Y(r.b) + 4, class: "vlab" }, s);
      t.textContent = `${r.m} ${r.bt}% (${r.d})`;
    });
    paths.forEach(prepDraw);
    box._draw = () => paths.forEach(runDraw);
    $("#legendExp3").innerHTML = EXP3.map((r) => `<span class="item"><span class="sw" style="border-color:${css(r.color)}"></span>${r.m}</span>`).join("") +
      `<span class="item"><span class="sw dash" style="border-color:${css("--ink2")}"></span>Best team</span>`;
    table($("#tableExp3"), ["Model", "Standard", "Failure-driven", "Wins / losses", "p", "Docs opened"],
      EXP3.map((r) => [r.m, `${r.a.toFixed(1)}%`, `<b>${r.b.toFixed(1)}%</b>`, r.wl, r.p, r.docs]).concat([["Opus lead + Haiku helpers", "93.8%", "–", "–", "–", "84"]]));
  }

  /* ------------------------------------ Experiment 3b: grouped bar chart */
  function chartExp3b() {
    const box = $("#chartExp3b"); if (!box) return;
    const W = 760, H = 300, m = { l: 48, r: 16, t: 18, b: 40 };
    const s = svg(box, W, H);
    const Y = (v) => m.t + (1 - v / 50) * (H - m.t - m.b);
    const g = el("g", { class: "axis" }, s);
    for (let v = 0; v <= 50; v += 10) {
      el("line", { x1: m.l, x2: W - m.r, y1: Y(v), y2: Y(v), class: v ? "gridl" : "base" }, g);
      el("text", { x: m.l - 8, y: Y(v) + 4, "text-anchor": "end" }, g).textContent = v;
    }
    el("text", { x: 14, y: m.t + (H - m.t - m.b) / 2, transform: `rotate(-90 14 ${m.t + (H - m.t - m.b) / 2})`, "text-anchor": "middle", class: "lab" }, s).textContent = "Documents opened per task";
    const gw = (W - m.l - m.r) / EXP3B.models.length, bw = 64, gapB = 6;
    const bars = [];
    EXP3B.models.forEach((md, i) => {
      const cx = m.l + gw * i + gw / 2;
      el("text", { x: cx, y: H - 12, "text-anchor": "middle", class: "title" }, s).textContent = md.m;
      EXP3B.versions.forEach((v, j) => {
        const x = cx + (j - 1) * (bw + gapB) - bw / 2;
        const val = md.docs[j];
        const r = el("rect", { x, y: Y(val), width: bw, height: Y(0) - Y(val), rx: 4, fill: css(v.color), class: "barr" }, s);
        bars.push(r);
        el("text", { x: x + bw / 2, y: Y(val) - 7, "text-anchor": "middle", class: "vlab" }, s).textContent = val;
        bindTip(r, `<b>${md.m}: ${v.name}</b><br>${val} documents opened per task<br>${md.acc[j]}% correct<br>${md.used[j]}% of the $0.30 budget used`);
      });
    });
    if (!reduce) bars.forEach((b) => {
      b.style.transformBox = "fill-box"; b.style.transformOrigin = "50% 100%";
      b.style.transform = "scaleY(0)"; b.style.transition = "transform .9s cubic-bezier(.2,.8,.2,1)";
    });
    box._draw = () => bars.forEach((b, i) => { b.style.transitionDelay = `${i * 90}ms`; b.style.transform = "scaleY(1)"; });
    $("#legendExp3b").innerHTML = EXP3B.versions.map((v) => `<span class="item"><span class="box" style="background:${css(v.color)}"></span>${v.name}</span>`).join("");
    const rows = [];
    EXP3B.models.forEach((md) => EXP3B.versions.forEach((v, j) => rows.push([md.m, v.name, `${md.acc[j]}%`, md.docs[j], `${md.used[j]}%`])));
    table($("#tableExp3b"), ["Model", "Harness", "Accuracy", "Docs opened", "Budget used at $0.30"], rows);
  }

  /* ------------------------------------------------------- finding cards */
  function fillDocGrids(card) {
    $$(".docgrid", card).forEach((grid) => {
      const n = +grid.dataset.n;
      if (!grid.children.length) for (let i = 0; i < n; i++) grid.appendChild(document.createElement("i"));
      [...grid.children].forEach((d, i) => setTimeout(() => d.classList.add("on"), reduce ? 0 : 300 + i * 35));
    });
  }
  function countUp(node) {
    const to = parseFloat(node.dataset.to), dec = +(node.dataset.dec || 0);
    if (reduce) { node.textContent = to.toFixed(dec); return; }
    node.textContent = (0).toFixed(dec);
    const t0 = performance.now(), dur = 1300;
    const step = (t) => {
      const k = Math.min(1, (t - t0) / dur), e = 1 - Math.pow(1 - k, 3);
      node.textContent = (to * e).toFixed(dec);
      if (k < 1) requestAnimationFrame(step);
    };
    requestAnimationFrame(step);
  }

  /* -------------------------------------------------- hero animation loop */
  function hero() {
    const docs = $("#hvDocs"), money = $("#hvMoney"), meter = $("#hvMeter"), msg = $("#hvMsg");
    if (!docs) return;
    const N = 24;
    for (let i = 0; i < N; i++) docs.appendChild(document.createElement("i"));
    const cells = [...docs.children];
    const order = [0, 5, 13, 2, 9, 17, 21, 6, 11, 3, 15, 19, 8, 22, 1, 12, 7, 16, 23, 4, 10, 14, 18, 20];
    const hits = new Set([13, 17, 3, 22]);
    if (reduce) {
      order.slice(0, 14).forEach((k) => cells[k].classList.add(hits.has(k) ? "hit" : "on"));
      money.textContent = "$0.190"; meter.style.width = "63%"; msg.classList.add("show");
      return;
    }
    let step = 0;
    const total = 0.30;
    function tick() {
      if (step === 0) { cells.forEach((c) => c.className = ""); msg.classList.remove("show"); }
      if (step < 16) {
        const k = order[step];
        cells[k].classList.add(hits.has(k) ? "hit" : "on");
        const left = total - (step + 1) * 0.0069;
        money.textContent = `$${left.toFixed(3)}`;
        meter.style.width = `${(left / total) * 100}%`;
        if (step === 15) msg.classList.add("show");
      }
      step = (step + 1) % 24;
      setTimeout(tick, step === 0 ? 1200 : step > 16 ? 420 : 380);
    }
    tick();
  }

  /* ----------------------------------------------------------- task demo */
  function taskDemo() {
    const box = $("#taskbox"); if (!box) return;
    const btns = $$(".seg-ctl button", box);
    btns.forEach((b) => b.addEventListener("click", () => {
      box.dataset.mode = b.dataset.mode;
      btns.forEach((x) => x.setAttribute("aria-checked", String(x === b)));
    }));
    // arrow keys move between the two options, as in a radio group
    box.querySelector(".seg-ctl").addEventListener("keydown", (e) => {
      if (!["ArrowLeft", "ArrowRight"].includes(e.key)) return;
      const i = btns.findIndex((b) => b.getAttribute("aria-checked") === "true");
      const n = btns[(i + 1) % 2]; n.click(); n.focus();
    });
  }

  /* --------------------------------------- reveal, nav, progress, zoom, copy */
  function observe() {
    const io = new IntersectionObserver((entries) => {
      entries.forEach((en) => {
        if (!en.isIntersecting) return;
        const t = en.target;
        t.classList.add("in");
        if (t.dataset.anim === "docs") fillDocGrids(t);
        $$(".count", t).forEach(countUp);
        $$(".chart", t).forEach((c) => c._draw && setTimeout(c._draw, 150));
        io.unobserve(t);
      });
    }, { threshold: 0.18, rootMargin: "0px 0px -40px 0px" });
    $$(".reveal").forEach((n) => io.observe(n));
  }
  function nav() {
    const bar = $("#nav"), prog = $("#progress");
    const links = $$(".nav nav a");
    const secs = links.map((a) => $(a.getAttribute("href")));
    const onScroll = () => {
      const y = scrollY, h = document.documentElement.scrollHeight - innerHeight;
      bar.classList.toggle("scrolled", y > 8);
      prog.style.transform = `scaleX(${h > 0 ? y / h : 0})`;
      let cur = -1;
      secs.forEach((s, i) => { if (s && s.getBoundingClientRect().top < 120) cur = i; });
      links.forEach((a, i) => a.classList.toggle("active", i === cur));
    };
    addEventListener("scroll", onScroll, { passive: true });
    onScroll();
  }
  function zoom() {
    const z = $("#zoom"), img = $("img", z);
    $$("img[data-zoom]").forEach((i) => i.addEventListener("click", () => { img.src = i.src; img.alt = i.alt; z.hidden = false; }));
    const close = () => { z.hidden = true; };
    z.addEventListener("click", close);
    addEventListener("keydown", (e) => { if (e.key === "Escape") close(); });
  }
  function copyBib() {
    const b = $("#copyBib"); if (!b) return;
    b.addEventListener("click", async () => {
      try { await navigator.clipboard.writeText($("#bibtex").textContent); b.textContent = "Copied"; }
      catch { b.textContent = "Select and copy"; }
      setTimeout(() => (b.textContent = "Copy"), 1800);
    });
  }

  chartExp1(); chartExp2(); chartExp3(); chartExp3b();
  hero(); taskDemo(); observe(); nav(); zoom(); copyBib();
})();
