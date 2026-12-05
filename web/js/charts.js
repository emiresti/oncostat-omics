/**
 * OncoStat-Omics — Publication-Grade Interactive SVG Chart Library.
 * Pure SVG with crisp tabular axis typography, Okabe-Ito colorblind-safe palettes,
 * hover tooltips, and click callbacks for gene & pathway drill-downs.
 */

const NS = 'http://www.w3.org/2000/svg';
const tooltipEl = () => document.getElementById('sci-tooltip');

export function showTooltip(evt, html) {
  const el = tooltipEl();
  if (!el) return;
  el.innerHTML = html;
  el.classList.remove('hidden');
  const pad = 14;
  const x = Math.min(window.innerWidth - 270, evt.clientX + pad);
  const y = Math.min(window.innerHeight - 120, evt.clientY + pad);
  el.style.left = `${x}px`;
  el.style.top = `${y}px`;
}

export function hideTooltip() {
  tooltipEl()?.classList.add('hidden');
}

function el(tag, attrs = {}, text = null) {
  const node = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, String(v));
  if (text !== null) node.textContent = String(text);
  return node;
}

function createSVG(container, w = 640, h = 320) {
  container.innerHTML = '';
  const svg = el('svg', { viewBox: `0 0 ${w} ${h}`, preserveAspectRatio: 'xMidYMid meet' });
  container.appendChild(svg);
  return svg;
}

function niceTicks(min, max, count = 5) {
  if (max <= min) return [min, min + 1];
  const stepRaw = (max - min) / Math.max(count - 1, 1);
  const mag = Math.pow(10, Math.floor(Math.log10(stepRaw)));
  const norm = stepRaw / mag;
  const niceStep = (norm <= 1.5 ? 1 : norm <= 3 ? 2 : norm <= 7 ? 5 : 10) * mag;
  const start = Math.ceil(min / niceStep) * niceStep;
  const ticks = [];
  for (let v = start; v <= max + 1e-9; v += niceStep) {
    ticks.push(Number(v.toFixed(6)));
  }
  return ticks.length ? ticks : [min, max];
}

function drawAxes(svg, { m, w, h, xMin, xMax, yMin, yMax, xLabel, yLabel, xFmt, yFmt }) {
  const pw = w - m.l - m.r;
  const ph = h - m.t - m.b;
  const sx = (v) => m.l + ((v - xMin) / Math.max(xMax - xMin, 1e-9)) * pw;
  const sy = (v) => m.t + ph - ((v - yMin) / Math.max(yMax - yMin, 1e-9)) * ph;

  // Grid & ticks
  const yTicks = niceTicks(yMin, yMax, 5);
  for (const yt of yTicks) {
    const py = sy(yt);
    svg.appendChild(el('line', { x1: m.l, x2: w - m.r, y1: py, y2: py, stroke: '#e2e8f0', 'stroke-width': 1 }));
    svg.appendChild(el('text', {
      x: m.l - 8, y: py + 4, 'text-anchor': 'end', fill: '#64748b',
      'font-size': 10.5, 'font-family': 'JetBrains Mono, monospace',
    }, yFmt ? yFmt(yt) : yt));
  }
  const xTicks = niceTicks(xMin, xMax, 6);
  for (const xt of xTicks) {
    const px = sx(xt);
    svg.appendChild(el('line', { x1: px, x2: px, y1: m.t, y2: h - m.b, stroke: '#f1f5f9', 'stroke-width': 1 }));
    svg.appendChild(el('text', {
      x: px, y: h - m.b + 16, 'text-anchor': 'middle', fill: '#64748b',
      'font-size': 10.5, 'font-family': 'JetBrains Mono, monospace',
    }, xFmt ? xFmt(xt) : xt));
  }

  // Axis frame
  svg.appendChild(el('line', { x1: m.l, x2: w - m.r, y1: h - m.b, y2: h - m.b, stroke: '#94a3b8', 'stroke-width': 1.2 }));
  svg.appendChild(el('line', { x1: m.l, x2: m.l, y1: m.t, y2: h - m.b, stroke: '#94a3b8', 'stroke-width': 1.2 }));

  if (xLabel) {
    svg.appendChild(el('text', {
      x: m.l + pw / 2, y: h - 6, 'text-anchor': 'middle', fill: '#334155',
      'font-size': 11.5, 'font-weight': 600,
    }, xLabel));
  }
  if (yLabel) {
    svg.appendChild(el('text', {
      x: 15, y: m.t + ph / 2, 'text-anchor': 'middle', fill: '#334155',
      'font-size': 11.5, 'font-weight': 600,
      transform: `rotate(-90 15 ${m.t + ph / 2})`,
    }, yLabel));
  }
  return { sx, sy, pw, ph };
}

export function renderPCAPlot(container, pcaData, colorMode = 'batch') {
  const w = 620, h = 300;
  const m = { t: 18, r: 22, b: 42, l: 56 };
  const svg = createSVG(container, w, h);
  const pts = pcaData.points || [];
  if (!pts.length) return;

  const xs = pts.map((p) => p.pc1);
  const ys = pts.map((p) => p.pc2);
  const padX = (Math.max(...xs) - Math.min(...xs)) * 0.1 || 1;
  const padY = (Math.max(...ys) - Math.min(...ys)) * 0.1 || 1;

  const { sx, sy } = drawAxes(svg, {
    m, w, h,
    xMin: Math.min(...xs) - padX, xMax: Math.max(...xs) + padX,
    yMin: Math.min(...ys) - padY, yMax: Math.max(...ys) + padY,
    xLabel: `PC1 (${pcaData.pc1_var_pct}% variance)`,
    yLabel: `PC2 (${pcaData.pc2_var_pct}% variance)`,
    xFmt: (v) => v.toFixed(0),
    yFmt: (v) => v.toFixed(0),
  });

  const colors = colorMode === 'batch'
    ? { Center_A: '#0d9488', Center_B: '#d97706' }
    : { Tumor: '#dc2626', Normal: '#2563eb' };

  for (const p of pts) {
    const key = colorMode === 'batch' ? p.batch : p.condition;
    const col = colors[key] || '#64748b';
    const c = el('circle', {
      cx: sx(p.pc1), cy: sy(p.pc2), r: 3.8,
      fill: col, 'fill-opacity': 0.72, stroke: '#fff', 'stroke-width': 0.6,
      style: 'cursor:pointer;',
    });
    c.addEventListener('mousemove', (e) => showTooltip(
      e,
      `<b>${p.sample_id}</b> (${p.cohort})<br/>Condition: ${p.condition} • Batch: ${p.batch}<br/>PC1: ${p.pc1} | PC2: ${p.pc2}`
    ));
    c.addEventListener('mouseleave', hideTooltip);
    svg.appendChild(c);
  }

  // Compact Legend
  const entries = Object.entries(colors);
  entries.forEach(([lbl, col], i) => {
    const lx = w - m.r - 175 + i * 88;
    svg.appendChild(el('circle', { cx: lx, cy: 12, r: 4, fill: col }));
    svg.appendChild(el('text', { x: lx + 8, y: 16, fill: '#334155', 'font-size': 11, 'font-weight': 600 }, lbl));
  });
}

export function renderSizeFactorPlot(container, samples) {
  const w = 520, h = 285;
  const m = { t: 16, r: 18, b: 42, l: 54 };
  const svg = createSVG(container, w, h);
  if (!samples || !samples.length) return;

  const xs = samples.map((s) => s.library_size / 1000);
  const ys = samples.map((s) => s.size_factor);
  const { sx, sy } = drawAxes(svg, {
    m, w, h,
    xMin: Math.min(...xs) * 0.9, xMax: Math.max(...xs) * 1.06,
    yMin: Math.min(...ys) * 0.88, yMax: Math.max(...ys) * 1.08,
    xLabel: 'Raw Library Depth (×1,000 counts)',
    yLabel: 'DESeq2 Size Factor',
    xFmt: (v) => v.toFixed(0),
    yFmt: (v) => v.toFixed(2),
  });

  // Reference y=1.0
  svg.appendChild(el('line', { x1: m.l, x2: w - m.r, y1: sy(1.0), y2: sy(1.0), stroke: '#94a3b8', 'stroke-dasharray': '4 3' }));

  for (const s of samples) {
    const col = s.batch === 'Center_A' ? '#0d9488' : '#d97706';
    const c = el('circle', {
      cx: sx(s.library_size / 1000), cy: sy(s.size_factor), r: 4,
      fill: col, 'fill-opacity': 0.78, stroke: '#fff', 'stroke-width': 0.7,
    });
    c.addEventListener('mousemove', (e) => showTooltip(
      e,
      `<b>${s.sample_id}</b> (${s.batch})<br/>Raw Counts: ${s.library_size.toLocaleString()}<br/>Size Factor: ${s.size_factor}`
    ));
    c.addEventListener('mouseleave', hideTooltip);
    svg.appendChild(c);
  }
}

export function renderVolcanoPlot(container, genes, { fdrThreshold, lfcThreshold }, onSelectGene) {
  const w = 740, h = 420;
  const m = { t: 20, r: 24, b: 46, l: 58 };
  const svg = createSVG(container, w, h);
  if (!genes.length) return;

  const cappedY = (g) => Math.min(g.neg_log10_fdr, 45);
  const xs = genes.map((g) => g.log2_fc);
  const ys = genes.map(cappedY);
  const maxAbsX = Math.max(Math.abs(Math.min(...xs)), Math.abs(Math.max(...xs)), lfcThreshold + 0.8);
  const maxY = Math.max(...ys, 4) * 1.08;

  const { sx, sy } = drawAxes(svg, {
    m, w, h,
    xMin: -maxAbsX * 1.06, xMax: maxAbsX * 1.06,
    yMin: 0, yMax: maxY,
    xLabel: 'log₂ Fold Change (Tumor vs. Adjacent Normal)',
    yLabel: '-log₁₀ (BH-FDR q-value)',
    xFmt: (v) => v.toFixed(1),
    yFmt: (v) => v.toFixed(0),
  });

  // Significance threshold lines
  const fdrLineY = sy(-Math.log10(fdrThreshold));
  svg.appendChild(el('line', { x1: m.l, x2: w - m.r, y1: fdrLineY, y2: fdrLineY, stroke: '#64748b', 'stroke-dasharray': '5 4', 'stroke-width': 1.1 }));
  svg.appendChild(el('line', { x1: sx(lfcThreshold), x2: sx(lfcThreshold), y1: m.t, y2: h - m.b, stroke: '#64748b', 'stroke-dasharray': '5 4', 'stroke-width': 1.1 }));
  svg.appendChild(el('line', { x1: sx(-lfcThreshold), x2: sx(-lfcThreshold), y1: m.t, y2: h - m.b, stroke: '#64748b', 'stroke-dasharray': '5 4', 'stroke-width': 1.1 }));

  // Draw NS first, then significant genes on top
  const sorted = [...genes].sort((a, b) => (a.status === 'NS' ? -1 : 1));
  for (const g of sorted) {
    const col = g.status === 'Up' ? '#dc2626' : g.status === 'Down' ? '#2563eb' : '#cbd5e1';
    const r = g.status === 'NS' ? 2.8 : 4.1;
    const c = el('circle', {
      cx: sx(g.log2_fc), cy: sy(cappedY(g)), r,
      fill: col, 'fill-opacity': g.status === 'NS' ? 0.55 : 0.82,
      stroke: g.status === 'NS' ? 'none' : '#fff', 'stroke-width': 0.6,
      style: 'cursor:pointer;',
    });
    c.addEventListener('mousemove', (e) => showTooltip(
      e,
      `<b>${g.gene}</b> (${g.status})<br/>${g.pathway}<br/>log₂FC: <b>${g.log2_fc > 0 ? '+' : ''}${g.log2_fc.toFixed(2)}</b> • Mod. t: ${g.t_moderated.toFixed(2)}<br/>BH-FDR: ${g.fdr_bh.toExponential(2)}<br/><i>Click to inspect survival</i>`
    ));
    c.addEventListener('mouseleave', hideTooltip);
    c.addEventListener('click', () => { hideTooltip(); onSelectGene(g.gene); });
    svg.appendChild(c);
  }

  // Clean non-overlapping top gene callout labels (top 6 Up + top 4 Down)
  const topUp = genes.filter((g) => g.status === 'Up').slice(0, 6);
  const topDown = genes.filter((g) => g.status === 'Down').slice(0, 4);
  const placed = [];
  for (const g of [...topUp, ...topDown]) {
    const px = sx(g.log2_fc);
    const py = sy(cappedY(g)) - 7;
    if (placed.some((p) => Math.abs(p.x - px) < 48 && Math.abs(p.y - py) < 17)) continue;
    placed.push({ x: px, y: py });
    svg.appendChild(el('text', {
      x: px, y: py, 'text-anchor': 'middle', fill: '#0f172a',
      'font-size': 10, 'font-weight': 700, 'font-family': 'JetBrains Mono, monospace',
      'pointer-events': 'none',
    }, g.gene));
  }
}

export function renderEBShrinkagePlot(container, genes, priorVar) {
  const w = 500, h = 240;
  const m = { t: 16, r: 18, b: 40, l: 54 };
  const svg = createSVG(container, w, h);

  const pts = genes.slice(0, 260).map((g) => ({
    gene: g.gene,
    x: Math.log10(Math.max(g.s2_ordinary, 1e-4)),
    y: Math.log10(Math.max(g.s2_moderated, 1e-4)),
  }));
  const allV = pts.flatMap((p) => [p.x, p.y]);
  const lo = Math.min(...allV) - 0.1;
  const hi = Math.max(...allV) + 0.1;

  const { sx, sy } = drawAxes(svg, {
    m, w, h, xMin: lo, xMax: hi, yMin: lo, yMax: hi,
    xLabel: 'log₁₀ Ordinary Variance (s²_g)',
    yLabel: 'log₁₀ Moderated (s̃²_g)',
    xFmt: (v) => v.toFixed(1),
    yFmt: (v) => v.toFixed(1),
  });

  // Identity diagonal y = x
  svg.appendChild(el('line', { x1: sx(lo), y1: sy(lo), x2: sx(hi), y2: sy(hi), stroke: '#94a3b8', 'stroke-dasharray': '4 3', 'stroke-width': 1.2 }));
  // Horizontal empirical prior s0^2
  const logPrior = Math.log10(Math.max(priorVar, 1e-4));
  if (logPrior >= lo && logPrior <= hi) {
    svg.appendChild(el('line', { x1: m.l, x2: w - m.r, y1: sy(logPrior), y2: sy(logPrior), stroke: '#0d9488', 'stroke-width': 1.5 }));
    svg.appendChild(el('text', { x: w - m.r - 4, y: sy(logPrior) - 5, 'text-anchor': 'end', fill: '#0d9488', 'font-size': 10, 'font-weight': 700, 'font-family': 'JetBrains Mono, monospace' }, `Prior s₀² = ${priorVar.toFixed(3)}`));
  }

  for (const p of pts) {
    svg.appendChild(el('circle', { cx: sx(p.x), cy: sy(p.y), r: 2.5, fill: '#4f46e5', 'fill-opacity': 0.55 }));
  }
}

export function renderPvalHistogram(container, hist) {
  const w = 500, h = 240;
  const m = { t: 16, r: 18, b: 40, l: 50 };
  const svg = createSVG(container, w, h);
  const counts = hist.counts || [];
  const maxC = Math.max(...counts, hist.expected_null_level * 1.4, 10) * 1.08;

  const { sx, sy } = drawAxes(svg, {
    m, w, h, xMin: 0, xMax: 1, yMin: 0, yMax: maxC,
    xLabel: 'Moderated p-value (20 bins)',
    yLabel: 'Gene Count',
    xFmt: (v) => v.toFixed(1),
    yFmt: (v) => v.toFixed(0),
  });

  const barW = (w - m.l - m.r) / counts.length;
  counts.forEach((c, i) => {
    const x = m.l + i * barW + 1;
    const y = sy(c);
    svg.appendChild(el('rect', {
      x, y, width: Math.max(barW - 2, 2), height: Math.max(sy(0) - y, 0),
      fill: i === 0 ? '#dc2626' : '#0d9488', 'fill-opacity': i === 0 ? 0.85 : 0.68, rx: 2,
    }));
  });

  const nullY = sy(hist.expected_null_level);
  svg.appendChild(el('line', { x1: m.l, x2: w - m.r, y1: nullY, y2: nullY, stroke: '#0f172a', 'stroke-dasharray': '5 4', 'stroke-width': 1.4 }));
  svg.appendChild(el('text', { x: w - m.r - 4, y: nullY - 5, 'text-anchor': 'end', fill: '#0f172a', 'font-size': 10, 'font-weight': 700 }, 'Expected Null (Storey π₀)'));
}

export function renderGSEABarPlot(container, rows, selectedId, onSelectPathway) {
  const w = 660, h = 410;
  const m = { t: 18, r: 52, b: 42, l: 210 };
  const svg = createSVG(container, w, h);
  if (!rows.length) return;

  const maxAbs = Math.max(...rows.map((r) => Math.abs(r.nes)), 2.2) * 1.42;
  const { sx } = drawAxes(svg, {
    m, w, h, xMin: -maxAbs, xMax: maxAbs, yMin: 0, yMax: rows.length,
    xLabel: 'Normalized Enrichment Score (NES)',
    yLabel: '',
    xFmt: (v) => v.toFixed(1),
    yFmt: () => '',
  });

  const ph = h - m.t - m.b;
  const rowH = ph / rows.length;
  const xZero = sx(0);
  svg.appendChild(el('line', { x1: xZero, x2: xZero, y1: m.t, y2: h - m.b, stroke: '#334155', 'stroke-width': 1.3 }));

  rows.forEach((r, i) => {
    const cy = m.t + i * rowH + rowH * 0.5;
    const bh = Math.min(26, rowH * 0.62);
    const x1 = Math.min(xZero, sx(r.nes));
    const bw = Math.abs(sx(r.nes) - xZero);
    const isSel = r.pathway_id === selectedId;
    const fill = r.nes >= 0 ? '#dc2626' : '#2563eb';

    const g = el('g', { style: 'cursor:pointer;' });
    if (isSel) {
      g.appendChild(el('rect', { x: 4, y: cy - rowH * 0.45, width: w - 8, height: rowH * 0.9, fill: '#f0fdfa', stroke: '#0d9488', rx: 6 }));
    }
    g.appendChild(el('text', {
      x: m.l - 10, y: cy + 4, 'text-anchor': 'end', fill: isSel ? '#0f766e' : '#1e293b',
      'font-size': 11.5, 'font-weight': isSel ? 700 : 600,
    }, r.pathway_name.slice(0, 26)));

    g.appendChild(el('rect', { x: x1, y: cy - bh / 2, width: Math.max(bw, 2), height: bh, fill, 'fill-opacity': isSel ? 0.95 : 0.78, rx: 4 }));
    const star = r.gsea_fdr < 0.01 ? '**' : r.gsea_fdr < 0.05 ? '*' : '';
    g.appendChild(el('text', {
      x: r.nes >= 0 ? x1 + bw + 5 : x1 - 5, y: cy + 4,
      'text-anchor': r.nes >= 0 ? 'start' : 'end',
      fill: '#0f172a', 'font-size': 10.5, 'font-family': 'JetBrains Mono, monospace', 'font-weight': 700,
    }, `${r.nes > 0 ? '+' : ''}${r.nes.toFixed(2)}${star}`));

    g.addEventListener('click', () => onSelectPathway(r.pathway_id));
    g.addEventListener('mousemove', (e) => showTooltip(
      e,
      `<b>${r.pathway_name}</b><br/>NES: <b>${r.nes.toFixed(2)}</b> • GSEA FDR: ${r.gsea_fdr.toFixed(4)}<br/>ORA Odds Ratio: ${r.ora_odds_ratio}× (${r.ora_overlap}/${r.size} DE)<br/><i>Click to view Mountain Plot</i>`
    ));
    g.addEventListener('mouseleave', hideTooltip);
    svg.appendChild(g);
  });
}

export function renderGSEAMountainPlot(container, curve) {
  const w = 640, h = 295;
  const m = { t: 18, r: 22, b: 56, l: 58 };
  const svg = createSVG(container, w, h);
  if (!curve) return;

  const yMin = Math.min(...curve.running_es, -0.15) * 1.12;
  const yMax = Math.max(...curve.running_es, 0.15) * 1.12;
  const N = curve.n_total_genes;

  const { sx, sy } = drawAxes(svg, {
    m, w, h, xMin: 0, xMax: N, yMin, yMax,
    xLabel: 'Gene Rank in Ordered Dataset (High Tumor t → Low Tumor t)',
    yLabel: 'Running Enrichment Score',
    xFmt: (v) => v.toFixed(0),
    yFmt: (v) => v.toFixed(2),
  });

  // Zero line
  svg.appendChild(el('line', { x1: m.l, x2: w - m.r, y1: sy(0), y2: sy(0), stroke: '#94a3b8', 'stroke-width': 1 }));

  // Running ES curve + shaded area
  const col = curve.es >= 0 ? '#dc2626' : '#2563eb';
  const ptsStr = curve.ranks.map((r, i) => `${sx(r).toFixed(1)},${sy(curve.running_es[i]).toFixed(1)}`).join(' ');
  const areaStr = `${sx(0)},${sy(0)} ${ptsStr} ${sx(N)},${sy(0)}`;
  svg.appendChild(el('polygon', { points: areaStr, fill: col, 'fill-opacity': 0.12 }));
  svg.appendChild(el('polyline', { points: ptsStr, fill: 'none', stroke: col, 'stroke-width': 2.5 }));

  // Peak vertical indicator
  const pxPeak = sx(curve.peak_rank);
  const pyPeak = sy(curve.es);
  svg.appendChild(el('line', { x1: pxPeak, x2: pxPeak, y1: sy(0), y2: pyPeak, stroke: col, 'stroke-dasharray': '4 3', 'stroke-width': 1.2 }));
  svg.appendChild(el('circle', { cx: pxPeak, cy: pyPeak, r: 4.5, fill: col, stroke: '#fff', 'stroke-width': 1.5 }));
  svg.appendChild(el('text', {
    x: pxPeak + (curve.peak_rank > N * 0.65 ? -8 : 8),
    y: pyPeak + (curve.es >= 0 ? -6 : 14),
    'text-anchor': curve.peak_rank > N * 0.65 ? 'end' : 'start',
    fill: col, 'font-size': 11, 'font-weight': 700, 'font-family': 'JetBrains Mono, monospace',
  }, `ES = ${curve.es > 0 ? '+' : ''}${curve.es.toFixed(3)} (NES ${curve.nes.toFixed(2)})`));

  // Barcode hit strip underneath x-axis
  const barY = h - m.b + 20;
  svg.appendChild(el('rect', { x: m.l, y: barY, width: w - m.l - m.r, height: 12, fill: '#f1f5f9', stroke: '#cbd5e1', 'stroke-width': 0.8 }));
  for (const hr of curve.hit_ranks) {
    const hx = sx(hr);
    svg.appendChild(el('line', { x1: hx, x2: hx, y1: barY + 1, y2: barY + 11, stroke: '#0f172a', 'stroke-width': 1.3 }));
  }
}

export function renderKaplanMeierPlot(container, kmHigh, kmLow, { highLabel = 'High-Risk', lowLabel = 'Low-Risk', compact = false } = {}) {
  const w = 620, h = compact ? 245 : 300;
  const m = { t: 18, r: 22, b: 42, l: 54 };
  const svg = createSVG(container, w, h);

  const maxT = Math.max(60, ...(kmHigh.times || [60]), ...(kmLow.times || [60]));
  const { sx, sy } = drawAxes(svg, {
    m, w, h, xMin: 0, xMax: maxT, yMin: 0, yMax: 1.0,
    xLabel: 'Overall Survival Time (Months)',
    yLabel: 'Survival Probability S(t)',
    xFmt: (v) => v.toFixed(0),
    yFmt: (v) => `${Math.round(v * 100)}%`,
  });

  // Median 50% reference line
  svg.appendChild(el('line', { x1: m.l, x2: w - m.r, y1: sy(0.5), y2: sy(0.5), stroke: '#94a3b8', 'stroke-dasharray': '4 4', 'stroke-width': 1 }));

  const drawStepCurve = (km, color) => {
    const t = km.times;
    const s = km.surv;
    const lo = km.ci_low;
    const hi = km.ci_high;
    if (!t || !t.length) return;

    // Step polygon for 95% CI band
    const upperPts = [];
    const lowerPts = [];
    const linePts = [];
    for (let i = 0; i < t.length; i++) {
      if (i > 0) {
        linePts.push(`${sx(t[i]).toFixed(1)},${sy(s[i - 1]).toFixed(1)}`);
        upperPts.push(`${sx(t[i]).toFixed(1)},${sy(hi[i - 1]).toFixed(1)}`);
        lowerPts.push(`${sx(t[i]).toFixed(1)},${sy(lo[i - 1]).toFixed(1)}`);
      }
      linePts.push(`${sx(t[i]).toFixed(1)},${sy(s[i]).toFixed(1)}`);
      upperPts.push(`${sx(t[i]).toFixed(1)},${sy(hi[i]).toFixed(1)}`);
      lowerPts.push(`${sx(t[i]).toFixed(1)},${sy(lo[i]).toFixed(1)}`);
    }
    const band = [...upperPts, ...lowerPts.reverse()].join(' ');
    svg.appendChild(el('polygon', { points: band, fill: color, 'fill-opacity': 0.14 }));
    svg.appendChild(el('polyline', { points: linePts.join(' '), fill: 'none', stroke: color, 'stroke-width': 2.5 }));
  };

  drawStepCurve(kmLow, '#0d9488');
  drawStepCurve(kmHigh, '#dc2626');

  // Legend top-right
  const leg = [
    { col: '#0d9488', txt: `${lowLabel} (n=${kmLow.n}, med=${kmLow.median ? kmLow.median + 'm' : 'NR'})` },
    { col: '#dc2626', txt: `${highLabel} (n=${kmHigh.n}, med=${kmHigh.median ? kmHigh.median + 'm' : 'NR'})` },
  ];
  leg.forEach((item, i) => {
    const y = m.t + 12 + i * 18;
    svg.appendChild(el('line', { x1: w - m.r - 220, x2: w - m.r - 202, y1: y - 4, y2: y - 4, stroke: item.col, 'stroke-width': 3 }));
    svg.appendChild(el('text', { x: w - m.r - 196, y, fill: '#1e293b', 'font-size': 11, 'font-family': 'JetBrains Mono, monospace', 'font-weight': 600 }, item.txt));
  });
}

export function renderForestPlot(container, coxRows) {
  const w = 640, h = 250;
  const m = { t: 24, r: 175, b: 38, l: 195 };
  const svg = createSVG(container, w, h);
  if (!coxRows.length) return;

  const minLog = Math.min(-0.9, ...coxRows.map((r) => Math.log(Math.max(r.hr_ci_low, 0.15))));
  const maxLog = Math.max(1.4, ...coxRows.map((r) => Math.log(Math.min(r.hr_ci_high, 12))));
  const pw = w - m.l - m.r;
  const sx = (hr) => m.l + ((Math.log(Math.max(hr, 0.1)) - minLog) / Math.max(maxLog - minLog, 1e-6)) * pw;

  // Null HR = 1.0 line
  const x1 = sx(1.0);
  svg.appendChild(el('line', { x1, x2: x1, y1: m.t, y2: h - m.b, stroke: '#475569', 'stroke-dasharray': '4 3', 'stroke-width': 1.3 }));

  // Log-scale axis ticks
  [0.5, 1.0, 2.0, 4.0].forEach((tk) => {
    const px = sx(tk);
    if (px >= m.l - 5 && px <= w - m.r + 5) {
      svg.appendChild(el('line', { x1: px, x2: px, y1: h - m.b, y2: h - m.b + 5, stroke: '#64748b' }));
      svg.appendChild(el('text', { x: px, y: h - m.b + 17, 'text-anchor': 'middle', fill: '#64748b', 'font-size': 10.5, 'font-family': 'JetBrains Mono, monospace' }, tk.toFixed(1)));
    }
  });
  svg.appendChild(el('line', { x1: m.l, x2: w - m.r, y1: h - m.b, y2: h - m.b, stroke: '#94a3b8' }));
  svg.appendChild(el('text', { x: m.l + pw / 2, y: h - 5, 'text-anchor': 'middle', fill: '#334155', 'font-size': 11, 'font-weight': 600 }, 'Adjusted Hazard Ratio (95% CI, log scale)'));

  // Column header on right
  svg.appendChild(el('text', { x: w - m.r + 10, y: 14, fill: '#64748b', 'font-size': 10, 'font-weight': 700, 'font-family': 'JetBrains Mono, monospace' }, 'HR [95% CI]        p-val'));

  const ph = h - m.t - m.b;
  const rowH = ph / coxRows.length;
  coxRows.forEach((r, i) => {
    const cy = m.t + (i + 0.5) * rowH;
    const isSig = r.p_value < 0.05;
    const col = i === 0 ? '#0d9488' : isSig ? '#dc2626' : '#64748b';

    svg.appendChild(el('text', {
      x: m.l - 10, y: cy + 4, 'text-anchor': 'end',
      fill: i === 0 ? '#0f766e' : '#1e293b', 'font-size': 11.5, 'font-weight': i === 0 ? 700 : 500,
    }, r.feature));

    // CI whisker
    const xLo = sx(Math.max(r.hr_ci_low, 0.12));
    const xHi = sx(Math.min(r.hr_ci_high, 11.5));
    const xPt = sx(r.hr);
    svg.appendChild(el('line', { x1: xLo, x2: xHi, y1: cy, y2: cy, stroke: col, 'stroke-width': 2.2 }));
    svg.appendChild(el('line', { x1: xLo, x2: xLo, y1: cy - 4, y2: cy + 4, stroke: col, 'stroke-width': 1.8 }));
    svg.appendChild(el('line', { x1: xHi, x2: xHi, y1: cy - 4, y2: cy + 4, stroke: col, 'stroke-width': 1.8 }));
    svg.appendChild(el('rect', { x: xPt - 4.5, y: cy - 4.5, width: 9, height: 9, fill: col, rx: 1.5 }));

    const pTxt = r.p_value < 0.001 ? r.p_value.toExponential(1) : r.p_value.toFixed(3);
    svg.appendChild(el('text', {
      x: w - m.r + 10, y: cy + 4, fill: isSig ? '#0f172a' : '#64748b',
      'font-size': 10.5, 'font-family': 'JetBrains Mono, monospace', 'font-weight': isSig ? 700 : 400,
    }, `${r.hr.toFixed(2)} [${r.hr_ci_low.toFixed(2)}-${r.hr_ci_high.toFixed(2)}]  ${pTxt}`));
  });
}

export function renderTimeROCPlot(container, rocs) {
  const w = 420, h = 245;
  const m = { t: 16, r: 18, b: 40, l: 48 };
  const svg = createSVG(container, w, h);
  const { sx, sy } = drawAxes(svg, {
    m, w, h, xMin: 0, xMax: 1, yMin: 0, yMax: 1,
    xLabel: '1 − Specificity (FPR)', yLabel: 'Sensitivity (TPR)',
    xFmt: (v) => v.toFixed(1), yFmt: (v) => v.toFixed(1),
  });

  svg.appendChild(el('line', { x1: sx(0), y1: sy(0), x2: sx(1), y2: sy(1), stroke: '#94a3b8', 'stroke-dasharray': '4 3' }));

  const palette = ['#0d9488', '#2563eb', '#dc2626'];
  rocs.forEach((roc, i) => {
    const col = palette[i % palette.length];
    const pts = roc.fpr.map((f, idx) => `${sx(f).toFixed(1)},${sy(roc.tpr[idx]).toFixed(1)}`).join(' ');
    svg.appendChild(el('polyline', { points: pts, fill: 'none', stroke: col, 'stroke-width': 2.3 }));
    const ly = h - m.b - 48 + i * 16;
    svg.appendChild(el('line', { x1: w - m.r - 135, x2: w - m.r - 120, y1: ly - 4, y2: ly - 4, stroke: col, 'stroke-width': 2.5 }));
    svg.appendChild(el('text', { x: w - m.r - 114, y: ly, fill: '#1e293b', 'font-size': 10.5, 'font-family': 'JetBrains Mono, monospace', 'font-weight': 600 }, `${roc.horizon}m AUC = ${roc.auc.toFixed(3)}`));
  });
}

export function renderDecisionCurvePlot(container, dca) {
  const w = 420, h = 245;
  const m = { t: 16, r: 18, b: 40, l: 50 };
  const svg = createSVG(container, w, h);
  if (!dca || !dca.thresholds || !dca.thresholds.length) return;

  const maxY = Math.max(0.35, ...dca.nb_combined, ...dca.nb_clinical, ...dca.nb_all) * 1.12;
  const minY = -0.06;
  const { sx, sy } = drawAxes(svg, {
    m, w, h, xMin: 0.05, xMax: 0.75, yMin: minY, yMax: maxY,
    xLabel: 'Threshold Probability (36-Mo Risk)', yLabel: 'Net Clinical Benefit',
    xFmt: (v) => `${Math.round(v * 100)}%`, yFmt: (v) => v.toFixed(2),
  });

  // Treat None (Net Benefit = 0)
  svg.appendChild(el('line', { x1: m.l, x2: w - m.r, y1: sy(0), y2: sy(0), stroke: '#64748b', 'stroke-width': 1.2 }));

  const plotLine = (arr, color, dash = '') => {
    const pts = dca.thresholds
      .map((t, i) => `${sx(t).toFixed(1)},${sy(Math.max(arr[i], minY)).toFixed(1)}`)
      .join(' ');
    const attrs = { points: pts, fill: 'none', stroke: color, 'stroke-width': 2.2 };
    if (dash) attrs['stroke-dasharray'] = dash;
    svg.appendChild(el('polyline', attrs));
  };
  plotLine(dca.nb_all, '#94a3b8', '4 3');
  plotLine(dca.nb_clinical, '#2563eb');
  plotLine(dca.nb_combined, '#0d9488');

  [
    { col: '#0d9488', txt: 'Omics + Clinical' },
    { col: '#2563eb', txt: 'Clinical Only' },
    { col: '#94a3b8', txt: 'Treat All' },
  ].forEach((item, i) => {
    const ly = m.t + 12 + i * 15;
    svg.appendChild(el('line', { x1: w - m.r - 122, x2: w - m.r - 108, y1: ly - 4, y2: ly - 4, stroke: item.col, 'stroke-width': 2.5 }));
    svg.appendChild(el('text', { x: w - m.r - 103, y: ly, fill: '#1e293b', 'font-size': 10.5, 'font-weight': 600 }, item.txt));
  });
}

export function renderSignatureWeightsPlot(container, sigGenes, onSelectGene) {
  const w = 420, h = 245;
  const m = { t: 10, r: 34, b: 34, l: 74 };
  const svg = createSVG(container, w, h);
  if (!sigGenes.length) return;

  const top = sigGenes.slice(0, 12);
  const maxAbs = Math.max(...top.map((g) => Math.abs(g.weight)), 0.15) * 1.18;
  const { sx } = drawAxes(svg, {
    m, w, h, xMin: -maxAbs, xMax: maxAbs, yMin: 0, yMax: top.length,
    xLabel: 'Penalized Cox Weight (β)', yLabel: '',
    xFmt: (v) => v.toFixed(2), yFmt: () => '',
  });

  const x0 = sx(0);
  svg.appendChild(el('line', { x1: x0, x2: x0, y1: m.t, y2: h - m.b, stroke: '#334155', 'stroke-width': 1.2 }));
  const rowH = (h - m.t - m.b) / top.length;

  top.forEach((g, i) => {
    const cy = m.t + (i + 0.5) * rowH;
    const bh = Math.max(7, rowH * 0.62);
    const col = g.weight >= 0 ? '#dc2626' : '#0d9488';
    const xL = Math.min(x0, sx(g.weight));
    const bw = Math.abs(sx(g.weight) - x0);

    const grp = el('g', { style: 'cursor:pointer;' });
    grp.appendChild(el('text', { x: m.l - 7, y: cy + 3.5, 'text-anchor': 'end', fill: '#0f172a', 'font-size': 10, 'font-family': 'JetBrains Mono, monospace', 'font-weight': 700 }, g.gene));
    grp.appendChild(el('rect', { x: xL, y: cy - bh / 2, width: Math.max(bw, 2), height: bh, fill: col, 'fill-opacity': 0.85, rx: 3 }));
    grp.addEventListener('click', () => onSelectGene(g.gene));
    grp.addEventListener('mousemove', (e) => showTooltip(
      e,
      `<b>${g.gene}</b> (${g.pathway})<br/>Cox β: <b>${g.weight > 0 ? '+' : ''}${g.weight.toFixed(4)}</b> • HR/SD: ${g.hr_per_sd}<br/><i>Click to view single-gene KM</i>`
    ));
    grp.addEventListener('mouseleave', hideTooltip);
    svg.appendChild(grp);
  });
}

export function renderGeneBoxplot(container, exprInfo) {
  const w = 360, h = 240;
  const m = { t: 18, r: 18, b: 36, l: 48 };
  const svg = createSVG(container, w, h);

  const groups = [
    { name: `Normal (n=${exprInfo.normal.n})`, data: exprInfo.normal, col: '#2563eb', x: 1 },
    { name: `Tumor (n=${exprInfo.tumor.n})`, data: exprInfo.tumor, col: '#dc2626', x: 2 },
  ];
  const allVals = [...exprInfo.normal.samples, ...exprInfo.tumor.samples];
  const yMin = Math.min(...allVals, 4) - 0.6;
  const yMax = Math.max(...allVals, 10) + 0.6;

  const { sx, sy } = drawAxes(svg, {
    m, w, h, xMin: 0.3, xMax: 2.7, yMin, yMax,
    xLabel: '', yLabel: 'Normalized log₂ Expression',
    xFmt: () => '', yFmt: (v) => v.toFixed(1),
  });

  for (const g of groups) {
    const cx = sx(g.x);
    const d = g.data;
    // Jitter points
    d.samples.forEach((v, idx) => {
      const jit = ((idx * 37) % 21 - 10) * 1.9;
      svg.appendChild(el('circle', { cx: cx + jit, cy: sy(v), r: 2.4, fill: g.col, 'fill-opacity': 0.32 }));
    });
    // Whisker + Box + Median
    svg.appendChild(el('line', { x1: cx, x2: cx, y1: sy(d.min), y2: sy(d.max), stroke: g.col, 'stroke-width': 1.6 }));
    svg.appendChild(el('rect', {
      x: cx - 26, y: sy(d.q3), width: 52, height: Math.max(sy(d.q1) - sy(d.q3), 2),
      fill: g.col, 'fill-opacity': 0.22, stroke: g.col, 'stroke-width': 2, rx: 3,
    }));
    svg.appendChild(el('line', { x1: cx - 26, x2: cx + 26, y1: sy(d.median), y2: sy(d.median), stroke: '#0f172a', 'stroke-width': 2.5 }));
    svg.appendChild(el('text', { x: cx, y: h - 12, 'text-anchor': 'middle', fill: '#1e293b', 'font-size': 11, 'font-weight': 700 }, g.name));
  }
}
