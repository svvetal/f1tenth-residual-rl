// SVG charts for the project page. All numbers come from data.js (scripts/make_site_data.py).
(() => {
  const NS = "http://www.w3.org/2000/svg", D = window.DATA;
  const C = { red: "#c41230", teal: "#0f8fa0", amber: "#c98600", gray: "#7d828a", ink: "#17191c", muted: "#555b63", grid: "#e1e3e7" };
  const RAMP = ["#f1f2f4", "#d3e7ea", "#a5cfd6", "#5fb0bc", "#0c7f8e", "#07505a"];
  const tip = document.createElement("div");
  tip.id = "tip";
  document.body.append(tip);

  const el = (parent, tag, attrs, text) => {
    const n = document.createElementNS(NS, tag);
    for (const k in attrs) n.setAttribute(k, attrs[k]);
    if (text !== undefined) n.textContent = text;
    parent.append(n);
    return n;
  };
  const show = (e, html) => {
    tip.innerHTML = html;
    tip.style.opacity = 1;
    tip.style.left = Math.max(8, Math.min(e.clientX + 14, innerWidth - tip.offsetWidth - 8)) + "px";
    tip.style.top = Math.max(8, e.clientY - tip.offsetHeight - 12) + "px";
  };
  const hide = () => (tip.style.opacity = 0);
  const hover = (node, html) => {
    node.addEventListener("pointermove", (e) => show(e, html));
    node.addEventListener("pointerleave", hide);
  };
  const line = (svg, x1, y1, x2, y2, stroke, extra = {}) => el(svg, "line", { x1, y1, x2, y2, stroke, ...extra });
  const path = (svg, pts, stroke, extra = {}) =>
    el(svg, "path", { d: "M" + pts.map((p) => p.map((v) => v.toFixed(1)).join(" ")).join("L"), fill: "none", stroke, "stroke-width": 2.5, "stroke-linejoin": "round", ...extra });
  function mark(svg, shape, x, y, r, fill, stroke) {
    const a = { fill, stroke, "stroke-width": 2 };
    if (shape === "circle") return el(svg, "circle", { cx: x, cy: y, r, ...a });
    if (shape === "square") return el(svg, "rect", { x: x - r * 0.9, y: y - r * 0.9, width: r * 1.8, height: r * 1.8, ...a });
    if (shape === "up") return el(svg, "path", { d: `M${x} ${y - r * 1.1}L${x + r * 1.1} ${y + r * 0.8}H${x - r * 1.1}Z`, ...a });
    return el(svg, "path", { d: `M${x} ${y - r * 1.25}L${x + r * 1.25} ${y}L${x} ${y + r * 1.25}L${x - r * 1.25} ${y}Z`, ...a });
  }
  const key = (shape, fill, stroke = fill, dash) => {
    const s = document.createElementNS(NS, "svg");
    s.setAttribute("viewBox", "0 0 26 14");
    if (shape === "line" || dash !== undefined) line(s, 0, 7, 26, 7, stroke, { "stroke-width": 2.5, ...(dash ? { "stroke-dasharray": dash } : {}) });
    if (shape !== "line") mark(s, shape, 13, 7, 4.5, fill, stroke);
    return s.outerHTML;
  };

  function frame(id, title, w, h, legend) {
    const root = document.getElementById(id);
    if (!root) return null;
    root.classList.add("chart");
    root.innerHTML = `<h4>${title}</h4>` +
      (legend ? `<div class="legend">${legend.map(([k, n]) => `<span>${k}${n}</span>`).join("")}</div>` : "") + `<div class="plot"></div>`;
    return { root, svg: el(root.querySelector(".plot"), "svg", { viewBox: `0 0 ${w} ${h}`, role: "img", "aria-label": title }) };
  }
  const table = (root, head, rows) => {
    const d = document.createElement("details");
    d.innerHTML = `<summary>Show the numbers</summary><div class="scroll"><table><thead><tr>${head.map((x) => `<th>${x}</th>`).join("")}</tr></thead><tbody>` +
      rows.map((r) => `<tr>${r.map((x) => `<td>${x}</td>`).join("")}</tr>`).join("") + "</tbody></table></div>";
    root.append(d);
  };

  // Lap time by track: one mark per track, a bar at the mean
  function pace() {
    const rows = D.pace.slice(1), rh = 44, X = 250, W = 880, H = rows.length * rh;
    const shapes = { aut: "circle", esp: "square", gbr: "up", mco: "diamond" };
    const f = frame("chart-pace", "Lap time relative to Pure Pursuit, by track", W, H + 50,
      [...Object.entries(shapes).map(([t, s]) => [key(s, "#fff", C.gray), t.toUpperCase()]),
        [`<i style="background:${C.red}"></i>`, "Residual RL"], [`<i style="background:${C.amber}"></i>`, "End-to-end RL"], [`<i style="background:${C.gray}"></i>`, "Classical"]]);
    if (!f) return;
    const sx = (v) => X + ((v - 0.76) / 0.26) * (W - X - 20);
    for (const v of [0.8, 0.85, 0.9, 0.95, 1.0]) {
      line(f.svg, sx(v), 0, sx(v), H, v === 1 ? C.ink : C.grid, v === 1 ? { "stroke-dasharray": "5 4" } : {});
      el(f.svg, "text", { x: sx(v), y: H + 20, "text-anchor": "middle" }, v.toFixed(2));
    }
    el(f.svg, "text", { x: sx(0.88), y: H + 43, "text-anchor": "middle" }, "lap time / Pure Pursuit lap time (lower is faster)");
    rows.forEach((r, i) => {
      const y = i * rh + rh / 2, c = /^Residual/.test(r.name) ? C.red : /PPO/.test(r.name) ? C.amber : C.gray;
      const rel = Object.keys(shapes).map((t) => [t, r.tracks[t] / D.pace[0].tracks[t]]), vs = rel.map((x) => x[1]);
      el(f.svg, "text", { x: X - 78, y: y + 5, "text-anchor": "end", class: "name" }, r.name.replace(", tuned base + filter", " + filter*"));
      el(f.svg, "text", { x: X - 16, y: y + 5, "text-anchor": "end", class: "val" }, r.rel.toFixed(3));
      line(f.svg, sx(Math.min(...vs)), y, sx(Math.max(...vs)), y, c, { "stroke-width": 2, opacity: 0.4 });
      rel.forEach(([t, v]) => mark(f.svg, shapes[t], sx(v), y, 6, "#fff", c));
      line(f.svg, sx(r.rel), y - 14, sx(r.rel), y + 14, c, { "stroke-width": 4 });
      hover(el(f.svg, "rect", { x: 0, y: i * rh, width: W, height: rh, fill: "transparent" }),
        `<b>${r.name}</b><br>${rel.map(([t]) => `${t.toUpperCase()} ${r.tracks[t].toFixed(2)} s`).join(" · ")}<br>${r.crashes} crashes in ${r.laps} laps`);
    });
    table(f.root, ["Controller", ...Object.keys(shapes).map((x) => x.toUpperCase() + " (s)"), "Mean ratio", "Crashes"],
      D.pace.map((r) => [r.name, ...Object.keys(shapes).map((x) => r.tracks[x].toFixed(2)), r.rel.toFixed(3), `${r.crashes}/${r.laps}`]));
  }

  function curves() {
    const S = [["Residual SAC", C.red, ""], ["Residual PPO", C.teal, "9 5"], ["End-to-end PPO", C.amber, "3 4"]];
    const W = 880, H = 340, L = 52, Rt = 20, B = 58, tuned = D.pace[3].rel;
    const f = frame("chart-curves", "Score during training", W, H, S.map(([n, c, d]) => [key("line", c, c, d), n]));
    if (!f) return;
    const lx = (s) => L + ((Math.log10(s) - Math.log10(25000)) / (Math.log10(5e6) - Math.log10(25000))) * (W - L - Rt);
    const sy = (v) => 8 + ((2.05 - v) / 1.3) * (H - B - 8);
    for (const v of [0.8, 1.2, 1.6, 2.0]) {
      line(f.svg, L, sy(v), W - Rt, sy(v), C.grid);
      el(f.svg, "text", { x: L - 10, y: sy(v) + 5, "text-anchor": "end" }, v.toFixed(1));
    }
    for (const [s, n] of [[25000, "25k"], [1e5, "100k"], [5e5, "500k"], [2e6, "2M"], [5e6, "5M"]])
      el(f.svg, "text", { x: lx(s), y: H - 32, "text-anchor": "middle" }, n);
    el(f.svg, "text", { x: (L + W - Rt) / 2, y: H - 8, "text-anchor": "middle" }, "driving steps");
    line(f.svg, L, sy(tuned), W - Rt, sy(tuned), C.ink, { "stroke-width": 1.5, "stroke-dasharray": "6 4" });
    el(f.svg, "text", { x: W - Rt, y: sy(tuned) + 19, "text-anchor": "end", class: "name" }, "tuned Pure Pursuit, 0.87");
    S.forEach(([n, c, d]) => path(f.svg, D.curves[n].map(([s, v]) => [lx(s), sy(v)]), c, d ? { "stroke-dasharray": d } : {}));
    const cur = line(f.svg, 0, 0, 0, H - B, C.muted, { opacity: 0 });
    const hit = el(f.svg, "rect", { x: L, y: 0, width: W - L - Rt, height: H - B, fill: "transparent" });
    hit.addEventListener("pointermove", (e) => {
      const b = f.svg.getBoundingClientRect(), x = ((e.clientX - b.left) / b.width) * W;
      cur.setAttribute("x1", x); cur.setAttribute("x2", x); cur.setAttribute("opacity", 0.5);
      const near = S.map(([n]) => [n, D.curves[n].reduce((a, p) => (Math.abs(lx(p[0]) - x) < Math.abs(lx(a[0]) - x) ? p : a))]);
      show(e, near.filter(([, p]) => Math.abs(lx(p[0]) - x) < 25).map(([n, p]) => `${n}: ${p[1].toFixed(2)} at ${Math.round(p[0] / 1000)}k`).join("<br>") || "no score here");
    });
    hit.addEventListener("pointerleave", () => { hide(); cur.setAttribute("opacity", 0); });
    table(f.root, ["Method", "Steps", "Final score"], S.map(([n]) => [n, D.curves[n].at(-1)[0].toLocaleString("en"), D.curves[n].at(-1)[1].toFixed(3)]));
  }

  // Two states of the same controller joined by a line: far left is good
  function filter() {
    const rows = D.filter, rh = 42, X = 230, W = 880, H = rows.length * rh;
    const f = frame("chart-filter", "Laps that end in a crash", W, H + 50, [[key("circle", C.amber), "without the filter"], [key("square", C.teal), "with the filter"]]);
    if (!f) return;
    const sx = (v) => X + 10 + (v / 100) * (W - X - 80);
    for (const t of [0, 25, 50, 75, 100]) {
      line(f.svg, sx(t), 0, sx(t), H, C.grid);
      el(f.svg, "text", { x: sx(t), y: H + 20, "text-anchor": "middle" }, t + "%");
    }
    el(f.svg, "text", { x: sx(50), y: H + 43, "text-anchor": "middle" }, "share of laps");
    rows.forEach((r, i) => {
      const y = i * rh + rh / 2;
      el(f.svg, "text", { x: X - 14, y: y + 5, "text-anchor": "end", class: "name" }, r.name);
      line(f.svg, sx(r.on), y, sx(r.off), y, C.gray, { "stroke-width": 2, opacity: 0.45 });
      mark(f.svg, "circle", sx(r.off), y, 6.5, C.amber, C.amber);
      mark(f.svg, "square", sx(r.on), y, 6.5, C.teal, C.teal);
      el(f.svg, "text", { x: sx(r.off) + 15, y: y + 5, class: "val" }, r.off_n);
      hover(el(f.svg, "rect", { x: 0, y: i * rh, width: W, height: rh, fill: "transparent" }), `<b>${r.name}</b><br>${r.off_n} laps crashed without the filter, ${r.on_n} with it`);
    });
    table(f.root, ["Controller", "Crashed without", "Crashed with"], rows.map((r) => [r.name, r.off_n, r.on_n]));
  }

  const shade = (v) => (v === 0 ? 0 : Math.min(5, 1 + Math.floor(v / 20.01)));
  function cell(svg, x, y, w, h, v, html) {
    const k = shade(v);
    const c = el(svg, "rect", { x: x + 1, y: y + 1, width: w - 2, height: h - 2, fill: RAMP[k] });
    el(svg, "text", { x: x + w / 2, y: y + h / 2 + 5, "text-anchor": "middle", class: "val", style: `pointer-events:none;fill:${k >= 4 ? "#fff" : C.ink}` }, Math.round(v));
    hover(c, html);
  }
  function robust() {
    const d = D.robust, X = 230, W = 880, rh = 38, top = 30, cw = (W - X) / d.columns.length;
    const f = frame("chart-robust", "Laps finished when the car changes [%]", W, top + d.rows.length * rh);
    if (!f) return;
    d.columns.forEach((c, j) => el(f.svg, "text", { x: X + cw * (j + 0.5), y: 17, "text-anchor": "middle" }, c.replace("Low grip, delay, noise", "All three")));
    d.rows.forEach((r, i) => {
      el(f.svg, "text", { x: X - 14, y: top + i * rh + 24, "text-anchor": "end", class: "name" }, r.name);
      r.cells.forEach((v, j) => cell(f.svg, X + j * cw, top + i * rh, cw, rh, v, `<b>${r.name}</b><br>${d.columns[j]}: ${v}% of laps${r.seeds > 1 ? `, ${r.seeds} training seeds` : ""}`));
    });
  }
  function faults() {
    const d = D.faults, X = 230, W = 880, rh = 38, top = 54, gw = (W - X) / 3, cw = (gw - 12) / 2;
    const f = frame("chart-faults", "Laps finished with a fault that training never saw [%]", W, top + d.rows.length * rh);
    if (!f) return;
    d.columns.forEach((c, j) => {
      const x = X + j * gw;
      el(f.svg, "text", { x: x + cw, y: 16, "text-anchor": "middle", class: "name" }, c);
      ["alone", "with filter"].forEach((t, k) => el(f.svg, "text", { x: x + cw * (k + 0.5), y: 42, "text-anchor": "middle" }, t));
    });
    d.rows.forEach((r, i) => {
      el(f.svg, "text", { x: X - 14, y: top + i * rh + 24, "text-anchor": "end", class: "name" }, r.name);
      r.cells.forEach((p, j) => p.forEach((v, k) => cell(f.svg, X + j * gw + k * cw, top + i * rh, cw, rh, v, `<b>${r.name}</b><br>${d.columns[j]}, ${k ? "with" : "without"} the filter: ${v}% of laps`)));
    });
  }

  function unseen() {
    const rows = D.unseen, rh = 46, X = 230, W = 880, H = rows.length * rh;
    const f = frame("chart-unseen", "Four tracks never used in training: lap time and laps finished", W, H + 50, [[key("circle", "#fff", C.ink), "without the filter"], [key("square", C.ink), "with the filter"]]);
    if (!f) return;
    const sx = (v) => X + ((v - 0.88) / 0.15) * (W - X - 30);
    for (const v of [0.9, 0.95, 1.0]) {
      line(f.svg, sx(v), 0, sx(v), H, C.grid);
      el(f.svg, "text", { x: sx(v), y: H + 20, "text-anchor": "middle" }, v.toFixed(2));
    }
    el(f.svg, "text", { x: sx(0.95), y: H + 43, "text-anchor": "middle" }, "lap time / Pure Pursuit lap time (lower is faster)");
    rows.forEach((r, i) => {
      const y = i * rh + rh / 2, c = /^(Residual|\+|GRU)/.test(r.name) ? C.red : /PPO/.test(r.name) ? C.amber : C.gray;
      el(f.svg, "text", { x: X - 14, y: y + 5, "text-anchor": "end", class: "name" }, r.name);
      line(f.svg, sx(r.off.rel), y - 9, sx(r.on.rel), y + 9, c, { "stroke-width": 2, opacity: 0.4 });
      mark(f.svg, "circle", sx(r.off.rel), y - 9, 6, "#fff", c);
      mark(f.svg, "square", sx(r.on.rel), y + 9, 6, c, c);
      el(f.svg, "text", { x: sx(r.off.rel) - 13, y: y - 4, "text-anchor": "end" }, `${r.off.done}/${r.off.laps}`);
      el(f.svg, "text", { x: sx(r.on.rel) + 13, y: y + 14 }, `${r.on.done}/${r.on.laps}`);
      hover(el(f.svg, "rect", { x: 0, y: i * rh, width: W, height: rh, fill: "transparent" }),
        `<b>${r.name}</b><br>alone: ${r.off.rel.toFixed(3)}, ${r.off.done} of ${r.off.laps} finished<br>with filter: ${r.on.rel.toFixed(3)}, ${r.on.done} of ${r.on.laps}`);
    });
  }

  function cornering() {
    const S = [["Pure Pursuit", C.gray, ""], ["Tuned Pure Pursuit", C.gray, "8 5"], ["Residual SAC", C.amber, ""], ["SAC, grip-limited", C.red, ""]];
    const W = 880, H = 340, L = 56, B = 58;
    const f = frame("chart-cornering", "How hard each controller corners on the original tyres", W, H, S.map(([n, c, d]) => [key("line", c, c, d), n]));
    if (!f) return;
    const sx = (g) => L + (g / 3) * (W - L - 20), sy = (v) => 8 + (1 - v / 100) * (H - B - 8);
    el(f.svg, "rect", { x: sx(1.05), y: 8, width: W - 20 - sx(1.05), height: H - B - 8, fill: "#f4f5f6" });
    for (const v of [0, 25, 50, 75, 100]) {
      line(f.svg, L, sy(v), W - 20, sy(v), C.grid);
      el(f.svg, "text", { x: L - 10, y: sy(v) + 5, "text-anchor": "end" }, v + "%");
    }
    for (const g of [0, 0.5, 1, 1.5, 2, 2.5, 3]) el(f.svg, "text", { x: sx(g), y: H - 32, "text-anchor": "middle" }, g + " g");
    el(f.svg, "text", { x: (L + W) / 2, y: H - 8, "text-anchor": "middle" }, "lateral acceleration; height = share of the lap spent above it");
    line(f.svg, sx(1.05), 8, sx(1.05), H - B, C.ink, { "stroke-dasharray": "5 4" });
    el(f.svg, "text", { x: sx(1.05) + 10, y: 28, class: "name" }, "beyond the car's nominal friction (1.05 g)");
    S.forEach(([n, c, d]) => path(f.svg, D.cornering[n].slice(0, 31).map((v, i) => [sx(i / 10), sy(v)]), c, d ? { "stroke-dasharray": d } : {}));
    const hit = el(f.svg, "rect", { x: L, y: 0, width: W - L - 20, height: H - B, fill: "transparent" });
    hit.addEventListener("pointermove", (e) => {
      const b = f.svg.getBoundingClientRect(), g = Math.max(0, Math.min(30, Math.round(((((e.clientX - b.left) / b.width) * W - L) / (W - L - 20)) * 30)));
      show(e, `<b>Above ${(g / 10).toFixed(1)} g</b><br>` + S.map(([n]) => `${n}: ${D.cornering[n][g]}% of the lap`).join("<br>"));
    });
    hit.addEventListener("pointerleave", hide);
  }

  function grip() {
    const d = D.grip, st = [[C.gray, "circle", ""], [C.gray, "diamond", "8 5"], [C.ink, "square", ""], [C.amber, "up", ""], [C.red, "circle", ""]];
    const W = 880, H = 370, L = 56, B = 58;
    const f = frame("chart-grip", "Laps finished as tyre grip becomes realistic", W, H, d.rows.map((r, i) => [key(st[i][1], st[i][0], st[i][0], st[i][2]), r.name]));
    if (!f) return;
    const gx = (W - L - 20) / d.columns.length, sx = (j, i) => L + gx * (j + 0.5) + (i - 2) * 11, sy = (v) => 14 + (1 - v / 100) * (H - B - 26);
    for (const v of [0, 25, 50, 75, 100]) {
      line(f.svg, L, sy(v), W - 20, sy(v), C.grid);
      el(f.svg, "text", { x: L - 10, y: sy(v) + 5, "text-anchor": "end" }, v + "%");
    }
    d.columns.forEach((c, j) => el(f.svg, "text", { x: L + gx * (j + 0.5), y: H - 28, "text-anchor": "middle" }, c));
    el(f.svg, "text", { x: (L + W) / 2, y: H - 5, "text-anchor": "middle" }, "tyre model used in the test");
    d.rows.forEach((r, i) => {
      const [c, s, dash] = st[i];
      path(f.svg, r.cells.map((v, j) => [sx(j, i), sy(v)]), c, { "stroke-width": 2, ...(dash ? { "stroke-dasharray": dash } : {}) });
      r.cells.forEach((v, j) => {
        const [lo, hi] = D.gripCI[i][j];
        line(f.svg, sx(j, i), sy(lo), sx(j, i), sy(hi), c, { "stroke-width": 1.5 });
        mark(f.svg, s, sx(j, i), sy(v), 5.5, c, c);
        hover(el(f.svg, "circle", { cx: sx(j, i), cy: sy(v), r: 11, fill: "transparent" }), `<b>${r.name}</b><br>${d.columns[j]}: ${v}% of laps<br>95% interval ${lo} to ${hi}%`);
      });
    });
    table(f.root, ["Controller", ...d.columns], d.rows.map((r) => [r.name, ...r.cells.map((v) => v + "%")]));
  }

  function reward() {
    const S = [["Pure Pursuit", C.gray], ["Residual SAC", C.red]], W = 880, H = 350, L = 52, B = 58;
    const f = frame("chart-reward", "Reward per step along one lap", W, H, [[key("line", C.gray), "Pure Pursuit, progress"], [key("line", C.red), "Residual SAC, progress"], [`<i style="background:${C.amber}"></i>`, "Residual SAC, cost of corrections"]]);
    if (!f) return;
    const sx = (d) => L + (d / 180) * (W - L - 20), sy = (v) => 8 + ((1.75 - v) / 1.95) * (H - B - 8);
    for (const v of [0, 0.5, 1, 1.5]) {
      line(f.svg, L, sy(v), W - 20, sy(v), v ? C.grid : C.ink);
      el(f.svg, "text", { x: L - 10, y: sy(v) + 5, "text-anchor": "end" }, v.toFixed(1));
    }
    for (const d of [0, 30, 60, 90, 120, 150, 180]) el(f.svg, "text", { x: sx(d), y: H - 32, "text-anchor": "middle" }, d + " m");
    el(f.svg, "text", { x: (L + W) / 2, y: H - 8, "text-anchor": "middle" }, "distance along the lap");
    const sac = D.reward["Residual SAC"], pts = sac.map(([d, , c]) => `${sx(d).toFixed(1)} ${sy(c).toFixed(1)}`);
    el(f.svg, "path", { d: `M${sx(sac[0][0])} ${sy(0)}L${pts.join("L")}L${sx(sac.at(-1)[0])} ${sy(0)}Z`, fill: C.amber });
    S.forEach(([n, c]) => path(f.svg, D.reward[n].map(([d, p]) => [sx(d), sy(p)]), c, { "stroke-width": 2.2 }));
    const cur = line(f.svg, 0, 0, 0, H - B, C.muted, { opacity: 0 });
    const hit = el(f.svg, "rect", { x: L, y: 0, width: W - L - 20, height: H - B, fill: "transparent" });
    hit.addEventListener("pointermove", (e) => {
      const b = f.svg.getBoundingClientRect(), x = ((e.clientX - b.left) / b.width) * W;
      const near = (n) => D.reward[n].reduce((a, p) => (Math.abs(sx(p[0]) - x) < Math.abs(sx(a[0]) - x) ? p : a));
      const p = near("Pure Pursuit"), q = near("Residual SAC");
      cur.setAttribute("x1", x); cur.setAttribute("x2", x); cur.setAttribute("opacity", 0.5);
      show(e, `<b>${q[0].toFixed(0)} m</b><br>Pure Pursuit earns ${p[1].toFixed(2)}<br>Residual SAC earns ${q[1].toFixed(2)} and pays ${(-q[2]).toFixed(2)}`);
    });
    hit.addEventListener("pointerleave", () => { hide(); cur.setAttribute("opacity", 0); });
  }

  [reward, pace, curves, filter, robust, faults, unseen, cornering, grip].forEach((f) => f());
})();
