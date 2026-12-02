// Interactive leaderboard: sort by any column, filter by model group. Data: data/leaderboard.json.
(function () {
  const COLS = [
    { key: 'emotion', label: 'Emotion', sub: 'UAR', better: 'high' },
    { key: 'eye', label: 'Eye state', sub: 'BA', better: 'high' },
    { key: 'gaze', label: 'Gaze', sub: 'recall', better: 'high' },
    { key: 'hr', label: 'Heart rate', sub: 'MAE (r)', better: 'low', rate: true },
    { key: 'rr', label: 'Respiration', sub: 'MAE (r)', better: 'low', rate: true },
    { key: 'spo2', label: 'SpO₂', sub: 'MAE (r)', better: 'low', rate: true },
    { key: 'attention', label: 'Attention', sub: 'BA', better: 'high' },
    { key: 'drowsiness', label: 'Drowsiness', sub: 'BA', better: 'high' },
    { key: 'exercise', label: 'Recent exercise', sub: 'BA', better: 'high' },
  ];
  let data = null, sortKey = 'emotion', sortDir = -1, filter = 'all';

  const value = (row, col) => {
    const v = row[col.key];
    if (v === null || v === undefined) return null;
    return col.rate ? v.mae : v;
  };

  function cell(row, col, best) {
    const v = row[col.key];
    if (v === null || v === undefined) return '<td>–</td>';
    const cls = best && row.group !== 'reference' && value(row, col) === best[col.key] ? ' class="best"' : '';
    if (col.rate) {
      const r = v.r === null ? '<span class="r">(c)</span>' : `<span class="r">(${v.r >= 0 ? '+' : ''}${v.r.toFixed(2)})</span>`;
      return `<td${cls}>${v.mae.toFixed(2)}${row.group === 'reference' ? '' : r}</td>`;
    }
    return `<td${cls}>${v.toFixed(3)}</td>`;
  }

  function render() {
    const rows = data.rows.filter(r => filter === 'all' || r.group === filter ||
      (filter === 'thinking' && r.thinking));
    const vlms = data.rows.filter(r => r.group !== 'ours');
    const best = {};
    COLS.forEach(c => {
      const vals = vlms.map(r => value(r, c)).filter(v => v !== null);
      best[c.key] = c.better === 'high' ? Math.max(...vals) : Math.min(...vals);
    });
    const col = COLS.find(c => c.key === sortKey);
    rows.sort((a, b) => {
      if (sortKey === 'model') return sortDir * a.model.localeCompare(b.model);
      const va = value(a, col), vb = value(b, col);
      if (va === null) return 1;
      if (vb === null) return -1;
      return sortDir * (va - vb);
    });
    const head = '<tr><th data-k="model">Model</th>' + COLS.map(c =>
      `<th data-k="${c.key}">${c.label}<br><small>${c.sub} ${c.better === 'high' ? '↑' : '↓'}</small>` +
      `${sortKey === c.key ? `<span class="arrow">${sortDir > 0 ? '▲' : '▼'}</span>` : ''}</th>`).join('') + '</tr>';
    const name = r => r.model + (r.group === 'proprietary' ? '<span class="badge-api">API</span>' : '') +
      (r.thinking ? '<span class="badge-think">thinking</span>' : '');
    const body = rows.map(r => `<tr class="${r.group}"><td>${name(r)}</td>${COLS.map(c => cell(r, c, best)).join('')}</tr>`).join('');
    const ref = data.reference;
    const refRow = `<tr class="reference"><td>${ref.model}</td>${COLS.map(c => cell(ref, c, null)).join('')}</tr>`;
    document.getElementById('board').innerHTML = `<thead>${head}</thead><tbody>${refRow}${body}</tbody>`;
    document.querySelectorAll('#board th').forEach(th => th.addEventListener('click', () => {
      const k = th.dataset.k;
      if (k === sortKey) sortDir = -sortDir;
      else {
        sortKey = k;
        const c = COLS.find(x => x.key === k);
        sortDir = k === 'model' ? 1 : (c.better === 'high' ? -1 : 1);
      }
      render();
    }));
  }

  document.querySelectorAll('.chip').forEach(ch => ch.addEventListener('click', () => {
    document.querySelectorAll('.chip').forEach(x => x.classList.remove('on'));
    ch.classList.add('on');
    filter = ch.dataset.f;
    render();
  }));

  fetch('data/leaderboard.json').then(r => r.json()).then(d => { data = d; render(); });

  document.querySelectorAll('.copy').forEach(b => b.addEventListener('click', () => {
    const text = b.parentElement.querySelector('code').innerText;
    navigator.clipboard.writeText(text).then(() => { b.textContent = 'Copied'; setTimeout(() => (b.textContent = 'Copy'), 1500); });
  }));
})();
