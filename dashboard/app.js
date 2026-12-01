/* agentfail dashboard: drawings. Every number comes from a dataset row; nothing is computed here
   except layout. Text that does not depend on data lives in index.html. */
(function () {
  'use strict';
  const INK = 'var(--color-fg)';
  const MUTED = 'var(--cds-chart-muted)';
  const SCOPE = {
    'all': 'All labeled corpora', 'dataset=nebius_sweagent': 'nebius SWE-agent',
    'dataset=swerebench_openhands': 'SWE-rebench (OpenHands)', 'dataset=swesmith': 'SWE-smith (SWE-agent)',
    'framework=swe-agent': 'SWE-agent runs', 'framework=openhands': 'OpenHands runs'
  };
  const FW = { 'swe-agent': 'SWE-agent', 'openhands': 'OpenHands', 'mini-swe-agent': 'mini-swe-agent' };
  const OUTCOME = { labeled: 'resolved / failed', success_only: 'successes only', unlabeled: 'none' };
  const GROUPS = ['explore', 'edit', 'test', 'run', 'think', 'submit', 'other'];
  const GROUP_NAME = { explore: 'Explore (view, search)', edit: 'Edit / create', test: 'Run tests', run: 'Run code',
    think: 'Think / plan', submit: 'Submit', other: 'Other (git, install, cleanup, …)' };
  // ASCII minus sign (d3's default is U+2212), so printed figures read back as numbers.
  const L = d3.formatLocale({ decimal: '.', thousands: ',', grouping: [3], currency: ['', ''], minus: '-' });
  const f3 = L.format('.3f'), fInt = L.format(','), f1 = L.format('.1f'), f0 = L.format(',.0f');
  const up = (v, step) => Math.ceil(v / step) * step;
  const pct = (v) => (v == null ? '—' : f1(100 * v) + '%');
  const color = (i) => dash.colors[i % dash.colors.length];

  // ---------- helpers ----------
  function ready(el, ids) {
    const ss = ids.map((id) => dash.data(id).status);
    if (ss.every((s) => s === 'ok')) { el.classList.remove('dash-skeleton'); return true; }
    if (ss.some((s) => s === 'loading')) { el.classList.add('dash-skeleton'); el.replaceChildren(); return false; }
    el.classList.remove('dash-skeleton');
    const p = document.createElement('p');
    p.className = 'af-empty';
    p.textContent = ss.includes('missing') ? 'Not computed yet: this fills in once the stage has run.'
      : ss.includes('error') ? 'This part failed to load.' : 'Waiting for access to the data.';
    el.replaceChildren(p);
    return false;
  }

  function tableReady(tbody, id, cols) {
    const st = dash.data(id).status;
    if (st === 'ok') return true;
    const tr = document.createElement('tr');
    const td = document.createElement('td');
    td.colSpan = cols;
    td.className = 'af-left';
    td.textContent = st === 'loading' ? '—' : st === 'missing' ? 'Not computed yet.' : 'This table failed to load.';
    tr.append(td);
    tbody.replaceChildren(tr);
    return false;
  }

  function fillTable(tbody, rows, cols, key) {
    tbody.replaceChildren(...rows.map((r) => {
      const tr = document.createElement('tr');
      if (key) tr.dataset.key = key(r);
      for (const c of cols) {
        const td = document.createElement('td');
        const v = c(r);
        if (v instanceof Node) td.append(v); else td.textContent = v == null ? '—' : String(v);
        tr.append(td);
      }
      return tr;
    }));
  }

  const enc = (...vals) => vals.map((v) => encodeURIComponent(String(v))).join(',');

  function tooltip(el) {
    const tip = document.createElement('div');
    tip.className = 'af-tip';
    tip.style.opacity = '0';
    el.append(tip);
    return {
      show(head, lines, px, py) {
        const h = document.createElement('div');
        h.className = 'af-tip-h';
        h.textContent = head;
        const rows = lines.map(([c, label, value]) => {
          const d = document.createElement('div');
          if (c) { const i = document.createElement('i'); i.style.background = c; d.append(i); }
          d.append(`${label}: ${value}`);
          return d;
        });
        tip.replaceChildren(h, ...rows);
        tip.style.opacity = '1';
        const W = el.clientWidth, tw = tip.offsetWidth, th = tip.offsetHeight;
        tip.style.left = `${Math.max(0, Math.min(W - tw, px + 14))}px`;
        tip.style.top = `${Math.max(0, py - th - 10)}px`;
      },
      hide() { tip.style.opacity = '0'; }
    };
  }

  function legend(el, items) {
    const lg = document.createElement('div');
    lg.className = 'af-legend';
    for (const [c, label, dashed] of items) {
      const s = document.createElement('span');
      const i = document.createElement('i');
      i.style.background = c;
      if (dashed) { i.style.height = '2px'; i.style.verticalAlign = '3px'; }
      s.append(i, label);
      lg.append(s);
    }
    el.append(lg);
  }

  function textWidth(svg, text) {
    const t = svg.append('text').attr('class', 'af-bar-label').text(text);
    const w = t.node().getComputedTextLength();
    t.remove();
    return w;
  }

  // Line chart: o = {series:[{label,color,dashed,points:[{x,y,lo,hi}]}], xDomain, xTicks, xFormat, xLabel,
  //                  yDomain, yFormat, yLabel, yTip, ref:{y,label}, mark:{x,y0,y1,label}, aria, height}
  function lineChart(el, o) {
    el.replaceChildren();
    const W = Math.max(300, el.clientWidth || 600), H = o.height || 270;
    const m = { t: 14, r: 20, b: 42, l: 52 };
    const svg = d3.select(el).append('svg').attr('class', 'af-svg').attr('viewBox', `0 0 ${W} ${H}`)
      .attr('role', 'img').attr('aria-label', o.aria);
    const x = d3.scaleLinear().domain(o.xDomain).range([m.l, W - m.r]);
    const y = d3.scaleLinear().domain(o.yDomain).nice().range([H - m.b, m.t]);
    svg.append('g').selectAll('line').data(y.ticks(5)).join('line').attr('class', 'af-gridline')
      .attr('x1', m.l).attr('x2', W - m.r).attr('y1', (d) => y(d)).attr('y2', (d) => y(d));
    if (o.ref) {
      svg.append('line').attr('x1', m.l).attr('x2', W - m.r).attr('y1', y(o.ref.y)).attr('y2', y(o.ref.y))
        .style('stroke', 'var(--cds-chart-reference)').style('stroke-dasharray', '4 3');
      svg.append('text').attr('class', 'af-ref-label').attr('x', W - m.r).attr('y', y(o.ref.y) - 5)
        .attr('text-anchor', 'end').text(o.ref.label);
    }
    if (o.mark) {
      const mk = o.mark;
      svg.append('line').attr('x1', x(mk.x)).attr('x2', x(mk.x)).attr('y1', y(mk.y0)).attr('y2', y(mk.y1))
        .style('stroke', 'var(--cds-chart-reference)').style('stroke-width', 6).style('stroke-linecap', 'round')
        .style('opacity', 0.55);
      svg.append('text').attr('class', 'af-ref-label').attr('x', x(mk.x) + 8).attr('y', y(mk.y1) + 4).text(mk.label);
    }
    svg.append('g').attr('transform', `translate(0,${H - m.b})`)
      .call(d3.axisBottom(x).tickValues(o.xTicks).tickFormat(o.xFormat).tickSizeOuter(0));
    svg.append('g').attr('transform', `translate(${m.l},0)`)
      .call(d3.axisLeft(y).ticks(5).tickFormat(o.yFormat).tickSizeOuter(0));
    svg.append('text').attr('class', 'af-axis-label').attr('x', (m.l + W - m.r) / 2).attr('y', H - 6)
      .attr('text-anchor', 'middle').text(o.xLabel);
    svg.append('text').attr('class', 'af-axis-label').attr('transform', `translate(13,${(m.t + H - m.b) / 2}) rotate(-90)`)
      .attr('text-anchor', 'middle').text(o.yLabel);
    const line = d3.line().x((p) => x(p.x)).y((p) => y(p.y));
    const area = d3.area().x((p) => x(p.x)).y0((p) => y(p.lo)).y1((p) => y(p.hi));
    for (const s of o.series) {
      const pts = s.points.filter((p) => p.y != null).sort((a, b) => a.x - b.x);
      if (!pts.length) continue;
      const band = pts.filter((p) => p.lo != null && p.hi != null);
      if (band.length > 1) svg.append('path').attr('d', area(band)).style('fill', s.color).style('opacity', 0.12);
      svg.append('path').attr('d', line(pts)).style('fill', 'none').style('stroke', s.color).style('stroke-width', 2)
        .style('stroke-dasharray', s.dashed ? '5 4' : null).style('stroke-linejoin', 'round');
      svg.append('g').selectAll('circle').data(pts).join('circle').attr('cx', (p) => x(p.x)).attr('cy', (p) => y(p.y))
        .attr('r', 4).style('fill', s.color).style('stroke', 'var(--color-panel)').style('stroke-width', 2);
    }
    legend(el, o.series.filter((s) => s.points.some((p) => p.y != null)).map((s) => [s.color, s.label, s.dashed]));
    const tip = tooltip(el);
    const xs = Array.from(new Set(o.series.flatMap((s) => s.points.filter((p) => p.y != null).map((p) => p.x))))
      .sort((a, b) => a - b);
    const guide = svg.append('line').attr('y1', m.t).attr('y2', H - m.b).style('stroke', 'var(--cds-chart-axis)')
      .style('opacity', 0);
    svg.append('rect').attr('x', m.l).attr('y', m.t).attr('width', W - m.l - m.r).attr('height', H - m.t - m.b)
      .style('fill', 'transparent')
      .on('pointermove', (ev) => {
        if (!xs.length) return;
        const [px, py] = d3.pointer(ev, el);
        const xv = x.invert(d3.pointer(ev)[0]);
        const near = xs.reduce((a, b) => (Math.abs(b - xv) < Math.abs(a - xv) ? b : a));
        guide.attr('x1', x(near)).attr('x2', x(near)).style('opacity', 1);
        const lines = o.series.map((s) => {
          const p = s.points.find((q) => q.x === near && q.y != null);
          return p ? [s.color, s.label, o.yTip(p)] : null;
        }).filter(Boolean);
        tip.show(o.xTip ? o.xTip(near) : o.xFormat(near), lines, px, py);
      })
      .on('pointerleave', () => { guide.style('opacity', 0); tip.hide(); });
  }

  // ---------- numbers in text ----------
  dash.draw('kpi', (el) => {
    const d = dash.data('kpis');
    const row = d.status === 'ok' ? d.data.find((r) => r.kpi === el.dataset.kpi) : null;
    if (!row || row.value == null) { el.textContent = '—'; return; }
    const v = Number(row.value);
    el.textContent = row.format === 'int' ? fInt(v) : row.format === 'auc' || row.format === 'dec3' ? f3(v)
      : row.format === 'pct' ? `${f1(v)}%` : row.format === 'times' ? `${f1(v)}×`
      : row.format === 'seconds' ? `${f0(v)} s` : String(v);
  });

  // ---------- pipeline ----------
  dash.draw('stages-body', (tbody) => {
    if (!tableReady(tbody, 'stages', 4)) return;
    const when = d3.timeFormat('%b %d, %H:%M');
    fillTable(tbody, dash.data('stages').data, [
      (r) => r.stage,
      (r) => { const s = document.createElement('span'); const i = document.createElement('span');
        i.className = `af-dot af-dot-${r.status}`; s.append(i, r.status); return s; },
      (r) => r.detail,
      (r) => (r.finished_at ? when(new Date(r.finished_at)) : '—'),
    ], (r) => enc(r.stage));
  });

  dash.draw('ingest-chart', (el) => {
    if (!ready(el, ['corpora'])) return;
    const rows = dash.data('corpora').data.filter((r) => r.shards_total);
    el.replaceChildren();
    const W = Math.max(300, el.clientWidth || 500), rowH = 30, H = rows.length * rowH + 8;
    const svg = d3.select(el).append('svg').attr('class', 'af-svg').attr('viewBox', `0 0 ${W} ${H}`)
      .attr('role', 'img').attr('aria-label', 'Shards ingested per corpus');
    const labelW = d3.max(rows, (r) => textWidth(svg, r.name)) + 10;
    const valueW = d3.max(rows, (r) => textWidth(svg, `${r.shards_done}/${r.shards_total} · ${fInt(r.runs_ingested)} runs`)) + 8;
    const x = d3.scaleLinear().domain([0, 1]).range([labelW, Math.max(labelW + 40, W - valueW)]);
    const g = svg.selectAll('g.row').data(rows).join('g').attr('transform', (r, i) => `translate(0,${i * rowH + 4})`);
    g.append('text').attr('class', 'af-bar-label').attr('x', 0).attr('y', 15).text((r) => r.name);
    g.append('rect').attr('x', x(0)).attr('y', 5).attr('height', 14).attr('width', x(1) - x(0)).attr('rx', 4)
      .style('fill', 'var(--cds-chart-grid)');
    g.append('rect').attr('x', x(0)).attr('y', 5).attr('height', 14).attr('rx', 4)
      .attr('width', (r) => Math.max(2, x(r.shards_done / r.shards_total) - x(0))).style('fill', color(0));
    g.append('text').attr('class', 'af-bar-label').attr('x', x(1) + 8).attr('y', 15)
      .text((r) => `${r.shards_done}/${r.shards_total} · ${fInt(r.runs_ingested)} runs`);
  });

  // ---------- data ----------
  dash.draw('corpora-body', (tbody) => {
    if (!tableReady(tbody, 'corpora', 10)) return;
    const mb = (v) => (v == null ? '—' : v >= 1000 ? `${f1(v / 1000)} GB` : `${f0(v)} MB`);
    fillTable(tbody, dash.data('corpora').data, [
      (r) => r.name, (r) => FW[r.framework] || r.framework, (r) => OUTCOME[r.label] || r.label,
      (r) => fInt(r.runs_ingested), (r) => (r.steps == null ? '—' : fInt(r.steps)), (r) => pct(r.resolve_rate),
      (r) => (r.steps_p50 == null ? '—' : fInt(r.steps_p50)), (r) => (r.steps_p90 == null ? '—' : fInt(r.steps_p90)),
      (r) => pct(r.error_rate), (r) => mb(r.compact_mb),
    ], (r) => enc(r.dataset));
  });

  dash.draw('mix-chart', (el) => {
    if (!ready(el, ['action_mix'])) return;
    const rows = dash.data('action_mix').data;
    const corpora = Array.from(new Set(rows.map((r) => r.name)));
    el.replaceChildren();
    const W = Math.max(300, el.clientWidth || 500), rowH = 34, H = corpora.length * rowH + 10;
    const svg = d3.select(el).append('svg').attr('class', 'af-svg').attr('viewBox', `0 0 ${W} ${H}`)
      .attr('role', 'img').attr('aria-label', 'Share of steps by action type for each corpus');
    const labelW = d3.max(corpora, (n) => textWidth(svg, n)) + 10;
    const x = d3.scaleLinear().domain([0, 1]).range([labelW, W - 4]);
    const tip = tooltip(el);
    corpora.forEach((name, i) => {
      const y0 = i * rowH + 6;
      svg.append('text').attr('class', 'af-bar-label').attr('x', 0).attr('y', y0 + 15).text(name);
      let acc = 0;
      for (const g of GROUPS) {
        const r = rows.find((q) => q.name === name && q.group === g);
        if (!r) continue;
        const x0 = x(acc), w = Math.max(0, x(acc + r.share) - x(acc) - 2);
        acc += r.share;
        svg.append('rect').attr('x', x0).attr('y', y0 + 3).attr('width', w).attr('height', 18).attr('rx', 3)
          .style('fill', color(GROUPS.indexOf(g)))
          .on('pointermove', (ev) => { const [px, py] = d3.pointer(ev, el);
            tip.show(name, [[color(GROUPS.indexOf(g)), GROUP_NAME[g], `${pct(r.share)} (${fInt(r.steps)} steps)`]], px, py); })
          .on('pointerleave', () => tip.hide());
        if (w > 34) svg.append('text').attr('class', 'af-bar-label').attr('x', x0 + w / 2).attr('y', y0 + 16)
          .attr('text-anchor', 'middle').style('fill', 'var(--color-bg)').style('pointer-events', 'none').text(f0(100 * r.share));
      }
    });
    legend(el, GROUPS.map((g, i) => [color(i), GROUP_NAME[g]]));
  });

  dash.draw('length-chart', (el) => {
    if (!ready(el, ['corpora'])) return;
    const rows = dash.data('corpora').data.filter((r) => r.label === 'labeled' && r.mean_steps_resolved != null);
    el.replaceChildren();
    const W = Math.max(300, el.clientWidth || 500), rowH = 46, H = rows.length * rowH + 28;
    const svg = d3.select(el).append('svg').attr('class', 'af-svg').attr('viewBox', `0 0 ${W} ${H}`)
      .attr('role', 'img').attr('aria-label', 'Mean steps of resolved and failed runs per labeled corpus');
    const labelW = d3.max(rows, (r) => textWidth(svg, r.name)) + 10;
    const max = d3.max(rows, (r) => Math.max(r.mean_steps_resolved, r.mean_steps_unresolved));
    const x = d3.scaleLinear().domain([0, max]).nice().range([labelW, W - 44]);
    const series = [['mean_steps_resolved', 'Resolved', color(2)], ['mean_steps_unresolved', 'Failed', color(1)]];
    rows.forEach((r, i) => {
      const y0 = i * rowH + 4;
      svg.append('text').attr('class', 'af-bar-label').attr('x', 0).attr('y', y0 + 20).text(r.name);
      series.forEach(([k, , c], j) => {
        const yy = y0 + 4 + j * 17;
        svg.append('rect').attr('x', x(0)).attr('y', yy).attr('height', 14).attr('rx', 4)
          .attr('width', Math.max(2, x(r[k]) - x(0))).style('fill', c);
        svg.append('text').attr('class', 'af-bar-label').attr('x', x(r[k]) + 6).attr('y', yy + 11).text(f1(r[k]));
      });
    });
    svg.append('g').attr('transform', `translate(0,${H - 22})`).call(d3.axisBottom(x).ticks(5).tickSizeOuter(0));
    legend(el, series.map(([, label, c]) => [c, `${label} runs`]));
  });

  // ---------- predictability ----------
  const MODELS = [
    ['behavior_rates|gbt', 'Behavior rates, boosted trees', 0], ['behavior_rates|lr', 'Behavior rates, logistic', 1],
    ['behavior|gbt', 'Behavior + counts, boosted trees', 2], ['behavior|lr', 'Behavior + counts, logistic', 3],
  ];
  function curveSeries(rows, cutType, scope, scale) {
    const part = rows.filter((r) => r.cut_type === cutType && r.scope === scope);
    const pts = (key) => part.filter((r) => `${r.feature_set}|${r.algo}` === key).map((r) => ({
      x: r.cut_value * scale, y: r.auc, lo: r.auc_sd == null ? null : r.auc - r.auc_sd,
      hi: r.auc_sd == null ? null : r.auc + r.auc_sd }));
    const out = MODELS.map(([key, label, ci]) => ({ label, color: color(ci), points: pts(key) }));
    out.push({ label: 'Step-count baseline', color: MUTED, dashed: true, points: pts('steps|lr') });
    return out.filter((s) => s.points.length);
  }
  const scopeNow = (name) => dash.params()[name] || 'all';

  function aucDomain(series) {
    const ys = series.flatMap((s) => s.points.flatMap((p) => [p.y, p.hi, p.lo])).filter((v) => v != null);
    if (!ys.length) return [0.45, 0.9];
    return [Math.min(0.45, d3.min(ys) - 0.02), Math.max(0.85, d3.max(ys) + 0.02)];
  }

  dash.draw('k-chart', (el) => {
    if (!ready(el, ['curves'])) return;
    const scope = scopeNow('scope');
    const series = curveSeries(dash.data('curves').data, 'k', scope, 1);
    lineChart(el, {
      series, xDomain: [0, 102],
      xTicks: [5, 10, 20, 30, 40, 50, 60, 80, 100], xFormat: L.format('d'), xTip: (v) => `after ${v} steps`,
      xLabel: 'Steps observed (k)', yDomain: aucDomain(series), yFormat: L.format('.2f'), yLabel: 'AUC',
      yTip: (p) => f3(p.y), ref: { y: 0.5, label: 'chance' },
      aria: `AUC of failure prediction after k steps, ${SCOPE[scope]}`,
    });
  });

  dash.draw('frac-chart', (el) => {
    if (!ready(el, ['curves'])) return;
    const scope = scopeNow('scope');
    const series = curveSeries(dash.data('curves').data, 'frac', scope, 100);
    lineChart(el, {
      series, xDomain: [5, 102],
      xTicks: [10, 20, 30, 40, 50, 60, 70, 80, 90, 100], xFormat: (v) => `${v}%`, xTip: (v) => `first ${v}% of the run`,
      xLabel: 'Share of the run observed', yDomain: aucDomain(series), yFormat: L.format('.2f'), yLabel: 'AUC',
      yTip: (p) => f3(p.y), ref: { y: 0.5, label: 'chance' },
      aria: `AUC of failure prediction after a share of the run, ${SCOPE[scope]}`,
    });
  });

  // ---------- monitor ----------
  const SCOPES4 = [['all', INK], ['dataset=nebius_sweagent', 0], ['dataset=swerebench_openhands', 1], ['dataset=swesmith', 2]];
  dash.draw('savings-chart', (el) => {
    if (!ready(el, ['monitor'])) return;
    const rows = dash.data('monitor').data;
    lineChart(el, {
      series: SCOPES4.map(([s, c]) => ({ label: SCOPE[s], color: typeof c === 'number' ? color(c) : c,
        points: rows.filter((r) => r.scope === s).map((r) => ({ x: 100 * r.target_fpr, y: 100 * r.token_savings, fpr: r.fpr, tpr: r.tpr })) })),
      xDomain: [0, 21], xTicks: [1, 2, 5, 10, 20], xFormat: (v) => `${v}%`, xTip: (v) => `target FPR ${v}%`,
      xLabel: 'Target false-positive rate', yDomain: [0, Math.max(25, up(100 * d3.max(rows, (r) => r.token_savings), 10))],
      yFormat: (v) => `${v}%`, yLabel: 'Token savings',
      yTip: (p) => `${f1(p.y)}% saved (FPR ${pct(p.fpr)}, failures stopped ${pct(p.tpr)})`,
      mark: { x: 5, y0: 14.6, y1: 20.4, label: 'trained 0.6B LLM monitor' },
      aria: 'Token savings by target false-positive rate, per corpus',
    });
  });

  dash.draw('monitor-body', (tbody) => {
    if (!tableReady(tbody, 'monitor', 5)) return;
    const rows = dash.data('monitor').data.filter((r) => Math.abs(r.target_fpr - 0.05) < 1e-9 && !r.scope.startsWith('framework='));
    fillTable(tbody, rows, [
      (r) => SCOPE[r.scope] || r.scope, (r) => pct(r.fpr), (r) => pct(r.tpr), (r) => pct(r.token_savings),
      (r) => (r.median_stop_k == null ? '—' : f0(r.median_stop_k)),
    ], (r) => enc(r.target_fpr, r.scope));
  });

  // ---------- restarts ----------
  const POLICIES = [['none', 'Run every attempt to the end', INK], ['monitor', 'Monitor at 5% FPR', 0],
    ['cap_75', 'Cap at 75 steps', 1], ['cap_50', 'Cap at 50 steps', 2], ['cap_30', 'Cap at 30 steps', 3],
    ['cap_20', 'Cap at 20 steps', 4]];
  dash.draw('restart-chart', (el) => {
    if (!ready(el, ['restart'])) return;
    const scope = scopeNow('rscope');
    const rows = dash.data('restart').data.filter((r) => r.scope === scope);
    lineChart(el, {
      series: POLICIES.map(([p, label, c]) => ({ label, color: typeof c === 'number' ? color(c) : c,
        points: rows.filter((r) => r.policy === p).map((r) => ({ x: r.budget_x, y: 100 * r.resolve_rate,
          lo: ['none', 'monitor'].includes(p) ? 100 * r.ci_low : null, hi: ['none', 'monitor'].includes(p) ? 100 * r.ci_high : null })) })),
      xDomain: [0.8, 6.2], xTicks: [1, 1.5, 2, 3, 4, 6], xFormat: (v) => `${v}×`, xTip: (v) => `budget ${v}× median run cost`,
      xLabel: 'Token budget per issue (× median run cost)',
      yDomain: [0, Math.max(10, up(100 * (d3.max(rows, (r) => Math.max(r.resolve_rate, r.ci_high || 0)) || 0), 10))],
      yFormat: (v) => `${v}%`,
      yLabel: 'Issues resolved', yTip: (p) => `${f1(p.y)}%`,
      aria: `Share of issues resolved within the budget by restart policy, ${SCOPE[scope]}`,
    });
  });

  // ---------- transfer ----------
  dash.draw('transfer-body', (tbody) => {
    if (!tableReady(tbody, 'transfer', 5)) return;
    const rows = dash.data('transfer').data.slice()
      .sort((a, b) => (a.cut_type === b.cut_type ? a.cut_value - b.cut_value : a.cut_type === 'k' ? -1 : 1));
    fillTable(tbody, rows, [
      (r) => (r.cut_type === 'k' ? `after ${r.cut_value} steps` : `first ${f0(100 * r.cut_value)}%`),
      (r) => FW[r.train] || r.train, (r) => FW[r.test] || r.test, (r) => (r.auc == null ? '—' : f3(r.auc)),
      (r) => (r.in_domain_auc == null ? '—' : f3(r.in_domain_auc)),
    ], (r) => enc(r.cut_type, r.cut_value, r.train));
  });

  // ---------- MAST ----------
  const SIGNALS = [
    ['log_chars', 'Length', 'Log length (characters)'], ['dup_line_ratio', 'Dup. lines', 'Share of duplicate lines'],
    ['near_dup_chunk_ratio', 'Near-dup', 'Near-duplicate 400-character chunks (MinHash)'],
    ['error_per_10k', 'Errors', 'Error lines per 10k characters'], ['test_per_10k', 'Tests', 'Test mentions per 10k characters'],
    ['verify_per_10k', 'Verify', 'Verification mentions per 10k characters'],
    ['has_termination', 'End mark', 'Explicit termination marker'],
  ];
  // Diverging fill around AUC 0.5: one hue where the signal is higher in traces with the failure, another where lower.
  const mastFill = (auc) => {
    const d = auc - 0.5, t = Math.min(1, Math.abs(d) / 0.4);
    return `color-mix(in oklab, ${d >= 0 ? color(1) : color(0)} ${Math.round(100 * t)}%, var(--color-panel))`;
  };
  dash.draw('mast-chart', (el) => {
    if (!ready(el, ['mast'])) return;
    const rows = dash.data('mast').data;
    const modes = Array.from(new Map(rows.map((r) => [String(r.code), r])).values())
      .sort((a, b) => String(a.code).localeCompare(String(b.code), undefined, { numeric: true }));
    const sigs = SIGNALS.filter(([s]) => rows.some((r) => r.signal === s));
    const cell = (m, s) => rows.find((r) => String(r.code) === String(m.code) && r.signal === s);
    const strongest = (m) => sigs.map(([s, short]) => ({ short, r: cell(m, s) })).filter((c) => c.r && c.r.auc != null)
      .reduce((a, b) => (!a || Math.abs(b.r.auc - 0.5) > Math.abs(a.r.auc - 0.5) ? b : a), null);
    el.replaceChildren();
    const W = Math.max(300, el.clientWidth || 700), rowH = 24;
    const svg = d3.select(el).append('svg').attr('class', 'af-svg').attr('role', 'img')
      .attr('aria-label', 'AUC of each text signal for each MAST failure mode, from 0 to 1 around 0.5');
    const best = (m) => { const b = strongest(m); return b ? `${b.short} ${f3(b.r.auc)}` : ''; };
    let label = (m) => `${m.code} ${m.failure_mode}`;
    let labelW = d3.max(modes, (m) => textWidth(svg, label(m))) + 10;
    let bestW = d3.max(modes, (m) => textWidth(svg, best(m))) + 14;
    const minCol = 30;
    if (W - labelW - bestW < sigs.length * minCol) bestW = 0;                  // narrow: drop the right column
    if (W - labelW - bestW < sigs.length * minCol) {                           // narrower: codes only
      label = (m) => String(m.code);
      labelW = d3.max(modes, (m) => textWidth(svg, label(m))) + 10;
    }
    const colW = (W - labelW - bestW) / sigs.length;
    const headW = d3.max(sigs, ([, short]) => textWidth(svg, short));
    const rotate = headW > colW - 6;
    const top = rotate ? Math.ceil(headW * Math.sin(Math.PI / 4)) + 14 : 22;
    const H = top + modes.length * rowH + 4;
    svg.attr('viewBox', `0 0 ${W} ${H}`);
    const tip = tooltip(el);
    sigs.forEach(([, short], j) => {
      const cx = labelW + j * colW + colW / 2;
      const t = svg.append('text').attr('class', 'af-axis-label').text(short);
      if (rotate) t.attr('transform', `translate(${cx + 4},${top - 6}) rotate(-45)`).attr('text-anchor', 'end');
      else t.attr('x', cx).attr('y', top - 8).attr('text-anchor', 'middle');
    });
    if (bestW) svg.append('text').attr('class', 'af-axis-label').attr('x', W - bestW + 10).attr('y', top - 8)
      .text('Strongest');
    modes.forEach((m, i) => {
      const y0 = top + i * rowH;
      svg.append('text').attr('class', 'af-bar-label').attr('x', 0).attr('y', y0 + 16).text(label(m));
      sigs.forEach(([s, , long], j) => {
        const r = cell(m, s);
        if (!r || r.auc == null) return;
        svg.append('rect').attr('x', labelW + j * colW + 1).attr('y', y0 + 1).attr('width', Math.max(1, colW - 2))
          .attr('height', rowH - 2).attr('rx', 3).style('fill', mastFill(r.auc))
          .on('pointermove', (ev) => { const [px, py] = d3.pointer(ev, el);
            tip.show(`${m.code} ${m.failure_mode}`, [[null, long, `AUC ${f3(r.auc)}`],
              [null, 'Traces with this failure', `${pct(r.prevalence)} of ${fInt(r.n)}`]], px, py); })
          .on('pointerleave', () => tip.hide());
      });
      if (bestW) svg.append('text').attr('class', 'af-bar-label').attr('x', W - bestW + 10).attr('y', y0 + 16).text(best(m));
    });
    legend(el, [[mastFill(0.15), 'Lower in traces with the failure (AUC < 0.5)'], [mastFill(0.5), 'No signal (0.5)'],
      [mastFill(0.85), 'Higher in traces with the failure (AUC > 0.5)']]);
  });

  // ---------- performance ----------
  dash.draw('perf-chart', (el) => {
    if (!ready(el, ['perf_strong'])) return;
    const rows = dash.data('perf_strong').data;
    const maxc = d3.max(rows, (r) => r.cores);
    const series = [{ label: 'Measured speedup', color: color(0),
      points: rows.map((r) => ({ x: r.cores, y: r.speedup, s: r.median_s, smin: r.min_s, smax: r.max_s })) }];
    if (rows.some((r) => r.amdahl_speedup != null)) {
      series.push({ label: 'Amdahl fit', color: color(1), dashed: true,
        points: rows.map((r) => ({ x: r.cores, y: r.amdahl_speedup })) });
    }
    series.push({ label: 'Ideal (linear)', color: MUTED, dashed: true, points: rows.map((r) => ({ x: r.cores, y: r.cores })) });
    lineChart(el, {
      series, xDomain: [0, maxc + 1], xTicks: rows.map((r) => r.cores), xFormat: L.format('d'), xTip: (v) => `local[${v}]`,
      xLabel: 'Cores (Spark local[n])', yDomain: [0, maxc], yFormat: L.format('d'), yLabel: 'Speedup',
      yTip: (p) => (p.s == null ? `${f1(p.y)}×` : p.smin == null ? `${f1(p.y)}× (${f1(p.s)} s)`
        : `${f1(p.y)}× (median ${f1(p.s)} s, runs ${f1(p.smin)}–${f1(p.smax)} s)`),
      aria: 'Strong-scaling speedup by number of cores, with the Amdahl fit and the ideal line',
    });
  });

  dash.draw('weak-chart', (el) => {
    if (!ready(el, ['perf_weak'])) return;
    const rows = dash.data('perf_weak').data;
    const maxc = d3.max(rows, (r) => r.cores);
    lineChart(el, {
      series: [{ label: 'Weak-scaling efficiency', color: color(0),
        points: rows.map((r) => ({ x: r.cores, y: 100 * r.weak_efficiency, s: r.median_s, frac: r.fraction,
          smin: r.min_s, smax: r.max_s })) }],
      xDomain: [0, maxc + 1], xTicks: rows.map((r) => r.cores), xFormat: L.format('d'), xTip: (v) => `local[${v}]`,
      xLabel: 'Cores, with data growing in step', yDomain: [0, Math.max(110, up(d3.max(rows, (r) => 100 * r.weak_efficiency), 10))],
      yFormat: (v) => `${v}%`, yLabel: 'Efficiency', ref: { y: 100, label: 'ideal' },
      yTip: (p) => `${f0(p.y)}% (median ${f1(p.s)} s on ${pct(p.frac)} of the runs`
        + (p.smin == null ? ')' : `, runs ${f1(p.smin)}–${f1(p.smax)} s)`),
      aria: 'Weak-scaling efficiency by number of cores', height: 240,
    });
  });

  dash.draw('partitions-chart', (el) => {
    if (!ready(el, ['perf_partitions'])) return;
    const rows = dash.data('perf_partitions').data;
    const xs = rows.map((r) => Math.log2(r.shuffle_partitions));
    lineChart(el, {
      series: [{ label: 'Median of the repeats (band: fastest to slowest)', color: color(0),
        points: rows.map((r) => ({ x: Math.log2(r.shuffle_partitions), y: r.median_s, lo: r.min_s, hi: r.max_s })) }],
      xDomain: [d3.min(xs) - 0.4, d3.max(xs) + 0.4], xTicks: xs, xFormat: (v) => fInt(Math.round(2 ** v)),
      xTip: (v) => `${fInt(Math.round(2 ** v))} shuffle partitions`, xLabel: 'spark.sql.shuffle.partitions (adaptive execution off)',
      yDomain: [0, up(d3.max(rows, (r) => r.max_s), 10)], yFormat: (v) => `${v} s`, yLabel: 'Run time',
      yTip: (p) => `${f1(p.y)} s (${f1(p.lo)}–${f1(p.hi)} s)`, aria: 'Run time by number of shuffle partitions', height: 240,
    });
  });

  const FORMAT = { json: 'JSON lines', json_gz: 'JSON lines + gzip', parquet_snappy: 'Parquet + snappy',
    parquet_zstd: 'Parquet + zstd' };
  const QUERY = { full_scan_groupby: 'Group by corpus and action (every row)', two_column_filter: 'Filter on one column, average another' };
  dash.draw('formats-body', (tbody) => {
    if (!tableReady(tbody, 'perf_formats', 4)) return;
    const order = Object.keys(FORMAT);
    const rows = dash.data('perf_formats').data.slice()
      .sort((a, b) => (a.query === b.query ? order.indexOf(a.format) - order.indexOf(b.format) : a.query < b.query ? -1 : 1));
    const size = (b) => (b >= 1e9 ? `${f1(b / 1e9)} GB` : `${f0(b / 1e6)} MB`);
    fillTable(tbody, rows, [
      (r) => FORMAT[r.format] || r.format, (r) => QUERY[r.query] || r.query, (r) => size(r.bytes), (r) => `${f1(r.median_s)} s`,
    ], (r) => enc(r.format, r.query));
  });

  // ---------- controls (listen and set values only) ----------
  for (const [id, name] of [['scope-select', 'scope'], ['rscope-select', 'rscope']]) {
    document.querySelectorAll(`#${id}`).forEach((sel) => {
      sel.value = dash.params()[name] || 'all';
      sel.addEventListener('change', () => dash.setParams({ [name]: sel.value }));
    });
  }
})();
