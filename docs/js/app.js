import {
  renderPCAPlot,
  renderSizeFactorPlot,
  renderVolcanoPlot,
  renderEBShrinkagePlot,
  renderPvalHistogram,
  renderGSEABarPlot,
  renderGSEAMountainPlot,
  renderKaplanMeierPlot,
  renderForestPlot,
  renderTimeROCPlot,
  renderDecisionCurvePlot,
  renderSignatureWeightsPlot,
  renderGeneBoxplot,
} from './charts.js';

/**
 * OncoStat-Omics Static GitHub Pages Studio Controller.
 * Loads precomputed exact Python statistical bundles instantaneously (<150ms),
 * performs live client-side FDR & |log2FC| re-classification, single-gene deep-dives,
 * and CSV/PDF export with zero server installation required.
 */
const state = {
  cohort: 'nsclc_io',
  fdr: 0.05,
  lfc: 1.0,
  combat: true,
  pcaColorMode: 'batch',
  selectedPathway: null,
  rawPayload: null,
  geneProfiles: {},
  cache: {},
};

function fmtP(p) {
  if (p === null || p === undefined) return '—';
  if (p < 0.0001) return p.toExponential(2);
  return p.toFixed(4);
}

async function loadCohortBundle() {
  const badge = document.getElementById('run-badge');
  const tag = state.combat ? 'on' : 'off';
  const key = `${state.cohort}_combat_${tag}`;
  badge.textContent = 'Loading bundle...';
  try {
    if (!state.cache[key]) {
      const r = await fetch(`./data/${key}.json`);
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      state.cache[key] = await r.json();
    }
    if (!state.cache[`${state.cohort}_genes`]) {
      const rg = await fetch(`./data/${state.cohort}_genes.json`);
      if (rg.ok) state.cache[`${state.cohort}_genes`] = await rg.json();
    }
    state.rawPayload = state.cache[key];
    state.geneProfiles = state.cache[`${state.cohort}_genes`] || {};
    badge.textContent = `Live Static Engine (${state.rawPayload.qc.n_genes} genes × ${state.rawPayload.qc.n_samples} samples)`;
    reclassifyAndRender();
  } catch (err) {
    badge.textContent = `Error: ${err.message}`;
  }
}

function reclassifyAndRender() {
  const d = state.rawPayload;
  if (!d) return;

  // Live client-side re-classification by FDR & |log2FC| cutoffs!
  let nUp = 0, nDown = 0;
  const genes = d.de.genes.map((g) => {
    let status = 'NS';
    if (g.fdr_bh <= state.fdr && g.log2_fc >= state.lfc) { status = 'Up'; nUp++; }
    else if (g.fdr_bh <= state.fdr && g.log2_fc <= -state.lfc) { status = 'Down'; nDown++; }
    return { ...g, status };
  });

  const view = {
    ...d,
    de: {
      ...d.de,
      genes,
      summary: {
        ...d.de.summary,
        fdr_threshold: state.fdr,
        lfc_threshold: state.lfc,
        n_up: nUp,
        n_down: nDown,
        n_significant_moderated: nUp + nDown,
      },
    },
  };
  state.currentView = view;

  renderKPIs(view);
  renderOverviewTab(view);
  renderDETab(view);
  renderGSEATab(view);
  renderSurvivalTab(view);
}

function renderKPIs(d) {
  const qc = d.qc;
  const de = d.de.summary;
  const val = d.survival.validation;

  document.getElementById('kpi-batch').textContent = `${qc.batch_r2_before_pct}% → ${qc.batch_r2_after_pct}%`;
  document.getElementById('kpi-batch-sub').textContent = qc.combat_applied
    ? `−${qc.batch_r2_reduction_pct}% batch variance • Bio R² = ${qc.condition_r2_after_pct}%`
    : 'ComBat currently OFF (toggle ON to harmonize)';

  document.getElementById('kpi-de').textContent = `${de.n_significant_moderated} (${de.n_up}↑ / ${de.n_down}↓)`;
  document.getElementById('kpi-de-sub').textContent = `eBayes d₀=${de.eb_prior_df_d0}, s₀²=${de.eb_prior_var_s0_sq} • Storey π₀=${de.storey_pi0}`;

  const ci = val.c_index;
  const delta = d.survival.incremental_value.delta_c_index;
  document.getElementById('kpi-cindex').textContent = `${ci.c_index.toFixed(3)} [${ci.ci_low.toFixed(2)}–${ci.ci_high.toFixed(2)}]`;
  document.getElementById('kpi-cindex-sub').textContent = `Combined +Clinical C = ${d.survival.incremental_value.combined_c_index.c_index.toFixed(3)} (${delta >= 0 ? '+' : ''}${delta.toFixed(3)})`;

  document.getElementById('kpi-surv').textContent = `p = ${fmtP(val.log_rank.p_value)}`;
  document.getElementById('kpi-surv-sub').textContent = `60m RMST Gain: +${val.rmst_60m.diff_months} mo (HR = ${val.high_vs_low_hr.hr})`;
}

function renderOverviewTab(d) {
  document.getElementById('pca-before-meta').innerHTML =
    `<span>Batch R²: <b>${d.pca_before.batch_r2_pct}%</b></span><span>Condition R²: <b>${d.pca_before.condition_r2_pct}%</b></span>`;
  document.getElementById('pca-after-meta').innerHTML =
    `<span>Batch R²: <b>${d.pca_after.batch_r2_pct}%</b></span><span>Condition R²: <b>${d.pca_after.condition_r2_pct}%</b></span>`;
  document.getElementById('badge-batch-drop').textContent = `Batch R² −${d.qc.batch_r2_reduction_pct}%`;

  renderPCAPlot(document.getElementById('chart-pca-before'), d.pca_before, state.pcaColorMode);
  renderPCAPlot(document.getElementById('chart-pca-after'), d.pca_after, state.pcaColorMode);
  renderSizeFactorPlot(document.getElementById('chart-size-factors'), d.qc.size_factor_samples);

  document.getElementById('qc-summary-foot').textContent =
    `Median depth: ${d.qc.median_library_size.toLocaleString()} counts | Size factors: ${d.qc.size_factor_range[0]}× – ${d.qc.size_factor_range[1]}× | Genes: ${d.qc.n_genes} | Samples: ${d.qc.n_samples}`;

  document.querySelector('#table-baseline tbody').innerHTML = d.table1.map((r) => `
    <tr>
      <td><strong>${r.characteristic}</strong></td>
      <td class="num">${r.overall}</td>
      <td class="num">${r.discovery}</td>
      <td class="num">${r.validation}</td>
    </tr>
  `).join('');
}

function renderDETab(d) {
  const s = d.de.summary;
  document.getElementById('eb-hyper-sub').textContent =
    `Smyth (2004): prior df d₀ = ${s.eb_prior_df_d0}, prior s₀² = ${s.eb_prior_var_s0_sq}, effective df = ${s.eb_total_df}`;
  document.getElementById('pval-pi0-sub').textContent =
    `Storey estimated null proportion π₀ = ${s.storey_pi0} • ${s.n_significant_moderated} significant at q≤${state.fdr}, |log₂FC|≥${state.lfc}`;

  renderVolcanoPlot(
    document.getElementById('chart-volcano'),
    d.de.genes,
    { fdrThreshold: s.fdr_threshold, lfcThreshold: s.lfc_threshold },
    openGeneInspector
  );
  renderEBShrinkagePlot(document.getElementById('chart-eb-shrink'), d.de.genes, s.eb_prior_var_s0_sq);
  renderPvalHistogram(document.getElementById('chart-pval-hist'), d.de.pvalue_histogram);
  renderDETable();
}

function renderDETable() {
  const d = state.currentView;
  if (!d) return;
  const search = document.getElementById('de-search').value.trim().toLowerCase();
  const statusF = document.getElementById('de-status-filter').value;
  let rows = d.de.genes;

  if (statusF === 'SIG') rows = rows.filter((g) => g.status !== 'NS');
  else if (statusF !== 'ALL') rows = rows.filter((g) => g.status === statusF);
  if (search) rows = rows.filter((g) => g.gene.toLowerCase().includes(search) || g.pathway.toLowerCase().includes(search));

  const tbody = document.querySelector('#table-de tbody');
  tbody.innerHTML = rows.slice(0, 140).map((g) => `
    <tr data-gene="${g.gene}">
      <td><strong>${g.gene}</strong></td>
      <td>${g.pathway}</td>
      <td class="num">${g.avg_expr.toFixed(2)}</td>
      <td class="num" style="color:${g.log2_fc >= 0 ? '#b91c1c' : '#1d4ed8'};font-weight:700;">${g.log2_fc > 0 ? '+' : ''}${g.log2_fc.toFixed(2)}</td>
      <td class="num">${g.t_ordinary.toFixed(2)}</td>
      <td class="num"><strong>${g.t_moderated.toFixed(2)}</strong></td>
      <td class="num">${fmtP(g.p_value)}</td>
      <td class="num">${fmtP(g.fdr_bh)}</td>
      <td class="num">${fmtP(g.q_storey)}</td>
      <td><span class="call-pill ${g.status.toLowerCase()}">${g.status}</span></td>
    </tr>
  `).join('');

  tbody.querySelectorAll('tr[data-gene]').forEach((tr) => {
    tr.onclick = () => openGeneInspector(tr.dataset.gene);
  });
}

function renderGSEATab(d) {
  const rows = d.enrichment.table || [];
  if (!rows.length) return;
  if (!state.selectedPathway || !d.enrichment.curves[state.selectedPathway]) {
    state.selectedPathway = rows[0].pathway_id;
  }

  const selectPathway = (pwId) => {
    state.selectedPathway = pwId;
    renderGSEABarPlot(document.getElementById('chart-gsea-nes'), rows, state.selectedPathway, selectPathway);
    const curve = d.enrichment.curves[pwId];
    document.getElementById('mountain-title').textContent = `GSEA Mountain Plot — ${curve.pathway_name}`;
    document.getElementById('mountain-sub').textContent =
      `Peak ES = ${curve.es > 0 ? '+' : ''}${curve.es} • NES = ${curve.nes > 0 ? '+' : ''}${curve.nes} • Leading-edge subset (${curve.leading_edge_genes.length} core genes)`;
    renderGSEAMountainPlot(document.getElementById('chart-gsea-mountain'), curve);

    const chips = document.getElementById('leading-edge-chips');
    chips.innerHTML = curve.leading_edge_genes
      .map((g) => `<button class="gene-chip" data-le-gene="${g}" type="button">${g}</button>`)
      .join('');
    chips.querySelectorAll('[data-le-gene]').forEach((b) => {
      b.onclick = () => openGeneInspector(b.dataset.leGene);
    });
  };
  selectPathway(state.selectedPathway);

  const tbody = document.querySelector('#table-gsea tbody');
  tbody.innerHTML = rows.map((r) => `
    <tr data-pw="${r.pathway_id}">
      <td><strong>${r.pathway_name}</strong></td>
      <td class="num">${r.size}</td>
      <td class="num">${r.es > 0 ? '+' : ''}${r.es.toFixed(3)}</td>
      <td class="num" style="font-weight:700;color:${r.nes >= 0 ? '#b91c1c' : '#1d4ed8'}">${r.nes > 0 ? '+' : ''}${r.nes.toFixed(2)}</td>
      <td class="num">${fmtP(r.gsea_p)}</td>
      <td class="num"><strong>${fmtP(r.gsea_fdr)}</strong></td>
      <td class="num">${r.ora_overlap}/${r.size}</td>
      <td class="num">${r.ora_odds_ratio.toFixed(1)}×</td>
      <td class="num">${fmtP(r.ora_fdr)}</td>
      <td>${r.direction}</td>
    </tr>
  `).join('');

  tbody.querySelectorAll('tr[data-pw]').forEach((tr) => {
    tr.onclick = () => selectPathway(tr.dataset.pw);
  });
}

function renderAtRisk(el, kmLow, kmHigh) {
  const months = kmLow.at_risk.map((a) => a.month);
  el.innerHTML = `
    <div class="at-risk-grid head"><div class="at-risk-lbl">No. at Risk</div>${months.map((m) => `<div>${m}m</div>`).join('')}</div>
    <div class="at-risk-grid" style="color:#0f766e;"><div class="at-risk-lbl">Low-Risk</div>${kmLow.at_risk.map((a) => `<div>${a.n_risk}</div>`).join('')}</div>
    <div class="at-risk-grid" style="color:#b91c1c;"><div class="at-risk-lbl">High-Risk</div>${kmHigh.at_risk.map((a) => `<div>${a.n_risk}</div>`).join('')}</div>
  `;
}

function renderSurvivalTab(d) {
  const s = d.survival;
  const val = s.validation;
  const disc = s.discovery;
  const inc = s.incremental_value;

  document.getElementById('badge-val-lr').textContent = `Log-Rank p = ${fmtP(val.log_rank.p_value)}`;
  document.getElementById('km-val-sub').textContent =
    `N=${val.n} external tumors (${val.events} events) • 60-Mo RMST Gain: +${val.rmst_60m.diff_months} mo [${val.rmst_60m.ci_low}–${val.rmst_60m.ci_high}]`;

  renderKaplanMeierPlot(document.getElementById('chart-km-val'), val.km_high, val.km_low);
  renderAtRisk(document.getElementById('at-risk-val'), val.km_low, val.km_high);

  renderForestPlot(document.getElementById('chart-forest'), s.multivariable_cox);
  document.getElementById('incremental-metrics').innerHTML = `
    <div class="inc-cell"><span>Clinical-Only C-Index</span><strong>${inc.clinical_only_c_index.c_index.toFixed(3)}</strong></div>
    <div class="inc-cell"><span>Omics Signature Only</span><strong>${inc.biomarker_only_c_index.c_index.toFixed(3)}</strong></div>
    <div class="inc-cell"><span>Combined (+ΔC)</span><strong style="color:#0d9488;">${inc.combined_c_index.c_index.toFixed(3)} (${inc.delta_c_index >= 0 ? '+' : ''}${inc.delta_c_index.toFixed(3)})</strong></div>
  `;

  renderTimeROCPlot(document.getElementById('chart-roc'), val.time_roc);
  renderDecisionCurvePlot(document.getElementById('chart-dca'), s.decision_curve);
  renderSignatureWeightsPlot(document.getElementById('chart-sig-weights'), s.signature_genes, openGeneInspector);

  document.getElementById('cv-tuning-sub').textContent =
    `Discovery N=${disc.n} tumors • Selected Elastic-Net λ₂=${s.cv_tuning.best_l2}, λ₁=${s.cv_tuning.best_l1} (5-Fold CV C-index = ${s.cv_tuning.best_cv_c_index})`;
  renderKaplanMeierPlot(document.getElementById('chart-km-disc'), disc.km_high, disc.km_low, { compact: true });
  renderAtRisk(document.getElementById('at-risk-disc'), disc.km_low, disc.km_high);

  document.querySelector('#table-cv tbody').innerHTML = s.cv_tuning.grid.map((g) => {
    const isBest = g.l2 === s.cv_tuning.best_l2 && g.l1 === s.cv_tuning.best_l1;
    return `
      <tr style="${isBest ? 'background:#f0fdfa;font-weight:700;' : ''}">
        <td class="num">${g.l2.toFixed(1)}</td>
        <td class="num">${g.l1.toFixed(1)}</td>
        <td class="num">${g.cv_c_index.toFixed(4)}</td>
        <td>${isBest ? '<span class="call-pill up" style="background:#ccfbf1;color:#0f766e;">Selected ★</span>' : 'Candidate'}</td>
      </tr>
    `;
  }).join('');
}

function openGeneInspector(symbol) {
  const modal = document.getElementById('gene-modal');
  const info = state.geneProfiles[symbol];
  modal.classList.remove('hidden');
  document.getElementById('gd-symbol').textContent = symbol;

  if (!info) {
    const row = state.currentView?.de.genes.find((g) => g.gene === symbol);
    document.getElementById('gd-pathway').textContent = row ? `${row.pathway} • Run locally (python server.py) for full 520-gene drill-down` : 'Gene profile available in local server mode';
    document.getElementById('gd-metrics').innerHTML = row ? `
      <div class="gd-m"><span>Tumor vs Normal log₂FC</span><strong>${row.log2_fc > 0 ? '+' : ''}${row.log2_fc.toFixed(2)}</strong></div>
      <div class="gd-m"><span>Moderated t-stat</span><strong>${row.t_moderated.toFixed(2)}</strong></div>
      <div class="gd-m"><span>BH-FDR q-value</span><strong>${fmtP(row.fdr_bh)}</strong></div>
      <div class="gd-m"><span>Storey q-value</span><strong>${fmtP(row.q_storey)}</strong></div>
      <div class="gd-m"><span>Call</span><strong>${row.status}</strong></div>
    ` : '';
    document.getElementById('chart-gene-box').innerHTML = '';
    document.getElementById('chart-gene-km').innerHTML = '';
    return;
  }

  document.getElementById('gd-pathway').textContent = info.de.pathway;
  document.getElementById('gd-metrics').innerHTML = `
    <div class="gd-m"><span>Tumor vs Normal log₂FC</span><strong>${info.de.log2_fc > 0 ? '+' : ''}${info.de.log2_fc.toFixed(2)}</strong></div>
    <div class="gd-m"><span>Moderated t-stat</span><strong>${info.de.t_moderated.toFixed(2)}</strong></div>
    <div class="gd-m"><span>BH-FDR q-value</span><strong>${fmtP(info.de.fdr_bh)}</strong></div>
    <div class="gd-m"><span>Univariable Cox HR/SD</span><strong>${info.survival.univariable_cox.hr.toFixed(2)}</strong></div>
    <div class="gd-m"><span>KM Log-Rank p</span><strong>${fmtP(info.survival.log_rank.p_value)}</strong></div>
  `;
  document.getElementById('gd-km-title').textContent =
    `Tumor Survival Split at Median log₂ Expr = ${info.survival.cutoff_expr} (Log-Rank p = ${fmtP(info.survival.log_rank.p_value)})`;

  renderGeneBoxplot(document.getElementById('chart-gene-box'), info.expression);
  renderKaplanMeierPlot(
    document.getElementById('chart-gene-km'),
    info.survival.km_high,
    info.survival.km_low,
    { highLabel: 'High Expr', lowLabel: 'Low Expr', compact: true }
  );
}

function downloadCSV(rows, filename) {
  if (!rows || !rows.length) return;
  const cols = Object.keys(rows[0]);
  const lines = [cols.join(','), ...rows.map((r) => cols.map((c) => JSON.stringify(r[c] ?? '')).join(','))];
  const blob = new Blob([lines.join('\n')], { type: 'text/csv;charset=utf-8;' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = filename;
  a.click();
}

// Event wiring
document.querySelectorAll('.tab-btn').forEach((btn) => {
  btn.onclick = () => {
    document.querySelectorAll('.tab-btn').forEach((b) => b.classList.remove('active'));
    document.querySelectorAll('.tab-panel').forEach((p) => p.classList.remove('active'));
    btn.classList.add('active');
    document.getElementById(`panel-${btn.dataset.tab}`).classList.add('active');
  };
});

document.getElementById('sel-cohort').onchange = (e) => { state.cohort = e.target.value; state.selectedPathway = null; loadCohortBundle(); };
document.getElementById('sel-fdr').onchange = (e) => { state.fdr = Number(e.target.value); reclassifyAndRender(); };
document.getElementById('sel-lfc').onchange = (e) => { state.lfc = Number(e.target.value); reclassifyAndRender(); };

const combatBtn = document.getElementById('btn-combat-toggle');
combatBtn.onclick = () => {
  state.combat = !state.combat;
  combatBtn.classList.toggle('active', state.combat);
  combatBtn.setAttribute('aria-pressed', String(state.combat));
  document.getElementById('combat-toggle-label').textContent = state.combat ? 'Empirical Bayes ON' : 'Batch Uncorrected OFF';
  loadCohortBundle();
};

document.querySelectorAll('[data-pca-color]').forEach((b) => {
  b.onclick = () => {
    document.querySelectorAll('[data-pca-color]').forEach((x) => x.classList.remove('active'));
    b.classList.add('active');
    state.pcaColorMode = b.dataset.pcaColor;
    if (state.currentView) renderOverviewTab(state.currentView);
  };
});

document.getElementById('de-search').oninput = () => renderDETable();
document.getElementById('de-status-filter').onchange = () => renderDETable();

document.getElementById('btn-export-de').onclick = () => downloadCSV(state.currentView?.de.genes, `OncoStat_DE_${state.cohort}.csv`);
document.getElementById('btn-export-val').onclick = () => downloadCSV(state.rawPayload?.validation_rows, `OncoStat_ValidationScores_${state.cohort}.csv`);
document.getElementById('btn-export-pdf').onclick = () => window.print();

document.getElementById('gd-close').onclick = () => document.getElementById('gene-modal').classList.add('hidden');
document.getElementById('gene-modal').onclick = (e) => { if (e.target.id === 'gene-modal') document.getElementById('gene-modal').classList.add('hidden'); };
window.addEventListener('keydown', (e) => { if (e.key === 'Escape') document.getElementById('gene-modal').classList.add('hidden'); });

loadCohortBundle();
