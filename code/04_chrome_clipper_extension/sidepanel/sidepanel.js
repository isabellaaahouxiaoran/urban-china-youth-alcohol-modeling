// Corpus Clipper Side Panel Controller — 2-Member Team Mode (BASIS Shenzhen)
// Pure Vanilla ES2022 + Chrome MV3 Storage/Downloads APIs, zero external dependencies.

const MEMBER_PROFILES = {
  ZH: {
    label: '队员 1 (中文组)',
    prefix: 'ZH_1_',
    lang: 'zh',
    defaultPlatform: 'Zhihu',
    filename: 'member_1_zh.csv',
    // Balanced 250 target across Q1-Q7 (~35-36 per cluster; minimum 200 = ~29/cluster)
    quotas: { Q1: 36, Q2: 36, Q3: 36, Q4: 36, Q5: 36, Q6: 35, Q7: 35 },
    searchPlatforms: [
      { name: '知乎 ↗', base: 'https://www.zhihu.com/search?type=content&q=' },
      { name: '小红书 ↗', base: 'https://www.xiaohongshu.com/search_result?keyword=' },
      { name: '微博 ↗', base: 'https://s.weibo.com/weibo?q=' },
      { name: 'B站 ↗', base: 'https://search.bilibili.com/all?keyword=' },
      { name: '豆瓣 ↗', base: 'https://www.douban.com/search?q=' }
    ]
  },
  EN: {
    label: '队员 2 (英文组)',
    prefix: 'EN_2_',
    lang: 'en',
    defaultPlatform: 'Reddit (r/teenagers)',
    filename: 'member_2_en.csv',
    // Symmetric 250 target across Q1-Q7 (~35-36 per cluster; minimum 200 = ~29/cluster)
    quotas: { Q1: 36, Q2: 36, Q3: 36, Q4: 36, Q5: 36, Q6: 35, Q7: 35 },
    searchPlatforms: [
      { name: 'r/teenagers ↗', base: 'https://www.reddit.com/r/teenagers/search/?restrict_sr=1&q=' },
      { name: 'r/AskReddit ↗', base: 'https://www.reddit.com/r/AskReddit/search/?restrict_sr=1&q=' },
      { name: 'r/Parenting ↗', base: 'https://www.reddit.com/r/Parenting/search/?restrict_sr=1&q=' },
      { name: 'r/stopdrinking ↗', base: 'https://www.reddit.com/r/stopdrinking/search/?restrict_sr=1&q=' },
      { name: 'Quora ↗', base: 'https://www.quora.com/search?q=' }
    ]
  }
};

const QUERY_SUGGESTIONS = {
  zh: {
    Q1: ['高中生 喝酒 原因', '第一次喝酒 经历 高中', '未成年人 喝酒 怎么看'],
    Q2: ['过年 长辈 劝酒 高中生', '家庭聚会 孩子 喝酒', '年夜饭 父母 喝酒'],
    Q3: ['酒桌文化 年轻人 面子', '毕业聚餐 谢师宴 喝酒', '成年 喝酒 成熟'],
    Q4: ['高中生 聚会 KTV 喝酒', '同学 约酒 同伴压力', '朋友聚会 不喝 不给面子'],
    Q5: ['果酒 微醺 大学生 高中生', '便利店 调酒 低度酒', '中学生 叛逆 好奇 喝酒'],
    Q6: ['学业压力 高考 喝酒 解压', '焦虑 借酒消愁 高中生', '早C晚A 情绪 微醺'],
    Q7: ['未成年人 喝酒 危害 大脑', '高中生 醉酒 酒精中毒', '未成年人保护法 买酒 身份证']
  },
  en: {
    Q1: ['why do teenagers start drinking high school', 'first time drinking alcohol high school story'],
    Q2: ['parents letting teenagers drink at home family dinner', 'holiday wine teenager parents supervision'],
    Q3: ['workplace young adults drinking networking pressure', 'graduation college drinking social status'],
    Q4: ['high school party drinking peer pressure fit in', 'refusing alcohol high school party friends'],
    Q5: ['underage drinking rebellion forbidden fruit sneaking', 'flavored alcohol hard seltzer alcopops teens'],
    Q6: ['high school college drinking stress anxiety coping', 'drinking to cope academic pressure mental health'],
    Q7: ['underage drinking brain development long term risk', 'teen binge drinking alcohol poisoning fake id']
  }
};

const CSV_HEADERS = [
  'doc_id', 'language', 'platform', 'source_url',
  'title_or_context', 'text_excerpt', 'query_cluster', 'post_year'
];

const els = {
  memberSelect: document.getElementById('memberSelect'),
  targetGoalLabel: document.getElementById('targetGoalLabel'),
  totalCountPill: document.getElementById('totalCountPill'),
  quotaGrid: document.getElementById('quotaGrid'),
  queryHint: document.getElementById('queryHint'),
  searchButtons: document.getElementById('searchButtons'),
  grabBtn: document.getElementById('grabBtn'),
  batchGrabBtn: document.getElementById('batchGrabBtn'),
  batchSection: document.getElementById('batchSection'),
  batchSummaryTitle: document.getElementById('batchSummaryTitle'),
  batchList: document.getElementById('batchList'),
  closeBatchBtn: document.getElementById('closeBatchBtn'),
  saveBatchBtn: document.getElementById('saveBatchBtn'),
  toggleAllBatchBtn: document.getElementById('toggleAllBatchBtn'),
  statusBanner: document.getElementById('statusBanner'),
  clipForm: document.getElementById('clipForm'),
  docIdInput: document.getElementById('docIdInput'),
  langSelect: document.getElementById('langSelect'),
  yearInput: document.getElementById('yearInput'),
  platformInput: document.getElementById('platformInput'),
  clusterSelect: document.getElementById('clusterSelect'),
  urlInput: document.getElementById('urlInput'),
  titleInput: document.getElementById('titleInput'),
  textInput: document.getElementById('textInput'),
  dupBadge: document.getElementById('dupBadge'),
  lengthBadge: document.getElementById('lengthBadge'),
  piiInfo: document.getElementById('piiInfo'),
  cleanPiiBtn: document.getElementById('cleanPiiBtn'),
  saveBtn: document.getElementById('saveBtn'),
  resetFormBtn: document.getElementById('resetFormBtn'),
  savedCountInline: document.getElementById('savedCountInline'),
  importCsvBtn: document.getElementById('importCsvBtn'),
  importFileInput: document.getElementById('importFileInput'),
  exportCsvBtn: document.getElementById('exportCsvBtn'),
  recordsList: document.getElementById('recordsList'),
  clearAllBtn: document.getElementById('clearAllBtn'),
  confirmClearDialog: document.getElementById('confirmClearDialog'),
  cancelClearBtn: document.getElementById('cancelClearBtn'),
  confirmClearBtn: document.getElementById('confirmClearBtn')
};

let state = {
  member: 'ZH',
  activeCluster: 'Q1',
  queryCycleIdx: 0,
  records: [],
  editingIndex: -1,
  batchCandidates: []
};

// ---------------- Text Cleaning, PII Redaction & Platform Detection ----------------

function cleanSingleLine(str) {
  return String(str || '').replace(/[\r\n]+/g, ' ').replace(/\s{2,}/g, ' ').trim();
}

function redactPII(text) {
  let out = cleanSingleLine(text);
  let scrubbed = 0;

  const rules = [
    [/(?<!\w)@[\w\u4e00-\u9fff.-]{2,24}/g, '[USER]'],
    [/(?<!\d)1[3-9]\d{9}(?!\d)/g, '[PHONE]'],
    [/(?:微信号|vx|wx|wechat)\s*[:：]?\s*[A-Za-z0-9_-]{5,}/gi, '[WECHAT]'],
    [/(?:贝赛思|深圳中学|深圳实验|深圳外国语|深圳高级中学|深中|深外|深高|人大附中?|衡水中学|BASIS\s+(?:International\s+School\s+)?Shenzhen)/gi, '[SCHOOL]']
  ];

  for (const [regex, replacement] of rules) {
    out = out.replace(regex, () => {
      scrubbed += 1;
      return replacement;
    });
  }
  return { text: out, scrubbed };
}

function cleanCanonicalUrl(rawUrl) {
  try {
    const u = new URL(rawUrl);
    const dropParams = [
      'utm_source', 'utm_medium', 'utm_campaign', 'utm_content', 'utm_term',
      'xsec_token', 'xsec_source', 'share_source', 'share_medium', 'vd_source',
      'spm_id_from', 'from_spmid', 'share_plat', 'share_session_id', 'appuid',
      'apptime', 'xhsshare', 'rdt', 'context'
    ];
    for (const k of dropParams) u.searchParams.delete(k);
    u.hash = '';
    return u.toString().replace(/\/$/, '');
  } catch (_) {
    return String(rawUrl || '').trim();
  }
}

function detectPlatform(rawUrl, fallback) {
  try {
    const u = new URL(rawUrl);
    const h = u.hostname.toLowerCase();
    const p = u.pathname;
    if (h.includes('zhihu.com')) return 'Zhihu';
    if (h.includes('xiaohongshu.com') || h.includes('xhslink.com')) return 'Xiaohongshu';
    if (h.includes('weibo.com') || h.includes('weibo.cn')) return 'Weibo';
    if (h.includes('douban.com')) return 'Douban';
    if (h.includes('bilibili.com') || h.includes('b23.tv')) return 'Bilibili';
    if (h.includes('reddit.com')) {
      const m = p.match(/\/r\/([A-Za-z0-9_]+)/i);
      return m ? `Reddit (r/${m[1]})` : 'Reddit';
    }
    if (h.includes('quora.com')) return 'Quora';
    return h.replace(/^www\./, '');
  } catch (_) {
    return fallback || 'Web';
  }
}

function cleanTitle(rawTitle) {
  return cleanSingleLine(rawTitle)
    .replace(/\s*[-–—|]\s*(知乎|小红书|微博|豆瓣|哔哩哔哩.*|Bilibili|Quora|Reddit.*)$/i, '')
    .replace(/\s*:\s*r\/[A-Za-z0-9_]+$/i, '')
    .trim();
}

function countHanChars(text) {
  return (String(text || '').match(/[\u4e00-\u9fff]/g) || []).length;
}

function countEnWords(text) {
  return (String(text || '').match(/[A-Za-z0-9']+/g) || []).length;
}

function detectLanguage(text, fallbackLang) {
  const han = countHanChars(text);
  const words = countEnWords(text);
  if (han >= 15) return 'zh';
  if (words >= 12 && han < 8) return 'en';
  return fallbackLang || 'zh';
}

function nextDocId() {
  const prof = MEMBER_PROFILES[state.member];
  let maxNum = 0;
  for (const r of state.records) {
    if (r.doc_id && r.doc_id.startsWith(prof.prefix)) {
      const n = parseInt(r.doc_id.slice(prof.prefix.length), 10);
      if (!Number.isNaN(n) && n > maxNum) maxNum = n;
    }
  }
  return `${prof.prefix}${String(maxNum + 1).padStart(3, '0')}`;
}

function normalizeUrlKey(url) {
  return cleanCanonicalUrl(url).toLowerCase();
}

// ---------------- Storage Persistence ----------------

function storageKey(member) {
  return `records_2p_${member}`;
}

async function loadMemberState(member) {
  state.member = member;
  state.editingIndex = -1;
  const key = storageKey(member);
  const data = await chrome.storage.local.get([key, 'activeCluster']);
  state.records = Array.isArray(data[key]) ? data[key] : [];
  if (data.activeCluster) state.activeCluster = data.activeCluster;
  await chrome.storage.local.set({ selectedMember2P: member });
  syncBadge();
  renderAll();
  resetFormDefaults();
}

async function saveRecords() {
  await chrome.storage.local.set({ [storageKey(state.member)]: state.records });
  syncBadge();
}

function syncBadge() {
  chrome.runtime.sendMessage({ type: 'UPDATE_BADGE', count: state.records.length }).catch(() => {});
}

// ---------------- UI Rendering ----------------

function setStatus(msg, level = 'normal') {
  els.statusBanner.textContent = msg;
  els.statusBanner.className = 'status-banner' + (level === 'warn' ? ' warn' : level === 'err' ? ' err' : '');
}

function renderQuotas() {
  const prof = MEMBER_PROFILES[state.member];
  const counts = { Q1: 0, Q2: 0, Q3: 0, Q4: 0, Q5: 0, Q6: 0, Q7: 0 };
  for (const r of state.records) {
    if (counts[r.query_cluster] !== undefined) counts[r.query_cluster] += 1;
  }
  const totalTarget = Object.values(prof.quotas).reduce((a, b) => a + b, 0);
  els.targetGoalLabel.textContent = `已完成 ${state.records.length} / ${totalTarget} 条`;
  els.totalCountPill.textContent = `${state.records.length} 条`;
  els.savedCountInline.textContent = String(state.records.length);

  els.quotaGrid.innerHTML = '';
  for (const q of ['Q1', 'Q2', 'Q3', 'Q4', 'Q5', 'Q6', 'Q7']) {
    const btn = document.createElement('button');
    btn.type = 'button';
    const done = counts[q] >= prof.quotas[q];
    btn.className = `quota-pill${state.activeCluster === q ? ' active' : ''}${done ? ' done' : ''}`;
    btn.innerHTML = `<span class="q-code">${q}</span><span class="q-num">${counts[q]}/${prof.quotas[q]}</span>`;
    btn.addEventListener('click', async () => {
      state.activeCluster = q;
      state.queryCycleIdx = 0;
      els.clusterSelect.value = q;
      await chrome.storage.local.set({ activeCluster: q });
      renderQuotas();
    });
    els.quotaGrid.appendChild(btn);
  }

  const queries = QUERY_SUGGESTIONS[prof.lang][state.activeCluster] || [];
  els.queryHint.textContent = `${state.activeCluster} 建议检索词：${queries.join('  |  ')}`;

  // Multi-platform 1-click search buttons (cycles through the Q's keywords on repeated clicks)
  els.searchButtons.innerHTML = '';
  for (const sp of prof.searchPlatforms) {
    const chip = document.createElement('button');
    chip.type = 'button';
    chip.className = 'search-chip';
    chip.textContent = sp.name;
    chip.addEventListener('click', async () => {
      const qStr = queries[state.queryCycleIdx % queries.length] || '';
      state.queryCycleIdx += 1;
      await chrome.tabs.create({ url: sp.base + encodeURIComponent(qStr) });
    });
    els.searchButtons.appendChild(chip);
  }
}

function updateLiveValidation() {
  const lang = els.langSelect.value;
  const txt = els.textInput.value;
  if (lang === 'zh') {
    const n = countHanChars(txt);
    els.lengthBadge.textContent = `${n} 汉字 (≥30)`;
    els.lengthBadge.className = n >= 30 ? 'badge ok' : 'badge warn';
  } else {
    const n = countEnWords(txt);
    els.lengthBadge.textContent = `${n} words (≥25)`;
    els.lengthBadge.className = n >= 25 ? 'badge ok' : 'badge warn';
  }

  const urlKey = normalizeUrlKey(els.urlInput.value);
  const isDup = Boolean(urlKey) && state.records.some((r, idx) =>
    idx !== state.editingIndex && normalizeUrlKey(r.source_url) === urlKey
  );
  els.dupBadge.className = isDup ? 'badge err' : 'badge hidden';
}

function renderRecords() {
  els.recordsList.innerHTML = '';
  if (state.records.length === 0) {
    els.recordsList.innerHTML = '<div class="empty-state">尚未保存条目。点上方平台快捷按钮开搜，划选正文按 Alt+Shift+C 即可秒录。</div>';
    return;
  }

  const reversed = state.records.map((r, idx) => ({ r, idx })).reverse();
  for (const { r, idx } of reversed.slice(0, 40)) {
    const item = document.createElement('div');
    item.className = 'record-item';

    const head = document.createElement('div');
    head.className = 'record-head';
    const meta = document.createElement('span');
    meta.textContent = `${r.doc_id} · ${r.query_cluster} · ${r.platform} (${r.post_year || '—'})`;

    const acts = document.createElement('div');
    acts.className = 'record-actions';

    const editBtn = document.createElement('button');
    editBtn.type = 'button';
    editBtn.className = 'btn-link';
    editBtn.textContent = '编辑';
    editBtn.addEventListener('click', () => loadRecordIntoForm(idx));

    const delBtn = document.createElement('button');
    delBtn.type = 'button';
    delBtn.className = 'btn-danger-link';
    delBtn.textContent = '删除';
    delBtn.addEventListener('click', async () => {
      state.records.splice(idx, 1);
      if (state.editingIndex === idx) resetFormDefaults();
      await saveRecords();
      renderAll();
      setStatus(`已删除 ${r.doc_id}。`);
    });

    acts.append(editBtn, delBtn);
    head.append(meta, acts);

    const preview = document.createElement('div');
    preview.className = 'record-text';
    preview.textContent = r.text_excerpt;

    item.append(head, preview);
    els.recordsList.appendChild(item);
  }
}

function renderAll() {
  renderQuotas();
  renderRecords();
  updateLiveValidation();
}

function resetFormDefaults() {
  const prof = MEMBER_PROFILES[state.member];
  state.editingIndex = -1;
  els.docIdInput.value = nextDocId();
  els.langSelect.value = prof.lang;
  els.platformInput.value = prof.defaultPlatform;
  els.clusterSelect.value = state.activeCluster;
  els.yearInput.value = String(new Date().getFullYear());
  els.urlInput.value = '';
  els.titleInput.value = '';
  els.textInput.value = '';
  els.piiInfo.textContent = '自动脱敏就绪';
  els.saveBtn.textContent = '保存条目 (Ctrl/⌘+Enter)';
  updateLiveValidation();
}

function loadRecordIntoForm(idx) {
  const r = state.records[idx];
  if (!r) return;
  state.editingIndex = idx;
  els.docIdInput.value = r.doc_id;
  els.langSelect.value = r.language;
  els.platformInput.value = r.platform;
  els.clusterSelect.value = r.query_cluster || state.activeCluster;
  els.yearInput.value = r.post_year || '';
  els.urlInput.value = r.source_url;
  els.titleInput.value = r.title_or_context;
  els.textInput.value = r.text_excerpt;
  els.saveBtn.textContent = `更新 ${r.doc_id}`;
  updateLiveValidation();
  setStatus(`正在编辑 ${r.doc_id}，修改后点更新即可。`);
}

function hydrateFromClip(clip) {
  if (!clip) return;
  const prof = MEMBER_PROFILES[state.member];
  state.editingIndex = -1;
  els.docIdInput.value = nextDocId();
  els.urlInput.value = cleanCanonicalUrl(clip.url || '');
  els.platformInput.value = detectPlatform(clip.url || '', prof.defaultPlatform);
  els.clusterSelect.value = state.activeCluster;

  const titleRes = redactPII(cleanTitle(clip.title || ''));
  const textRes = redactPII(clip.text || '');
  els.titleInput.value = titleRes.text;
  els.textInput.value = textRes.text;
  els.langSelect.value = detectLanguage(textRes.text || titleRes.text, prof.lang);
  els.yearInput.value = clip.year || String(new Date().getFullYear());
  els.saveBtn.textContent = '保存条目 (Ctrl/⌘+Enter)';

  const totalScrubbed = titleRes.scrubbed + textRes.scrubbed;
  els.piiInfo.textContent = totalScrubbed > 0
    ? `已自动脱敏 ${totalScrubbed} 处敏感信息`
    : '已自动单行化（未检测到 @ID/校名泄露）';

  updateLiveValidation();

  if (!textRes.text) {
    setStatus('未自动抓到正文，请在网页上用鼠标选中要采集的文字后再点抓取。', 'warn');
  } else if (els.dupBadge.classList.contains('err')) {
    setStatus('警告：这条链接你已经采集过了！请换一条新帖。', 'err');
  } else {
    setStatus(clip.usedSelection
      ? '已抓入选中段落！确认年份与 Q 组无误后按 ⌘/Ctrl+Enter 秒存。'
      : '已抓入主帖正文！如需截取单条回答，请先用鼠标选中该回答再抓取。');
  }
}

// ---------------- CSV Export & Import (RFC 4180 + UTF-8 BOM) ----------------

function csvEscape(val) {
  const s = cleanSingleLine(val);
  if (/[",\r\n]/.test(s)) {
    return '"' + s.replace(/"/g, '""') + '"';
  }
  return s;
}

function buildCsvString(records) {
  const lines = [CSV_HEADERS.join(',')];
  for (const r of records) {
    lines.push(CSV_HEADERS.map((h) => csvEscape(r[h] || '')).join(','));
  }
  return '\uFEFF' + lines.join('\r\n') + '\r\n';
}

function parseCsvText(rawText) {
  const text = rawText.replace(/^\uFEFF/, '');
  const rows = [];
  let row = [];
  let field = '';
  let inQuotes = false;

  for (let i = 0; i < text.length; i += 1) {
    const ch = text[i];
    if (inQuotes) {
      if (ch === '"' && text[i + 1] === '"') {
        field += '"';
        i += 1;
      } else if (ch === '"') {
        inQuotes = false;
      } else {
        field += ch;
      }
    } else if (ch === '"') {
      inQuotes = true;
    } else if (ch === ',') {
      row.push(field);
      field = '';
    } else if (ch === '\r' || ch === '\n') {
      if (ch === '\r' && text[i + 1] === '\n') i += 1;
      row.push(field);
      if (row.some((cell) => cell.trim() !== '')) rows.push(row);
      row = [];
      field = '';
    } else {
      field += ch;
    }
  }
  row.push(field);
  if (row.some((cell) => cell.trim() !== '')) rows.push(row);

  if (rows.length < 2) return [];
  const header = rows[0].map((h) => h.trim());
  const out = [];
  for (let r = 1; r < rows.length; r += 1) {
    const obj = {};
    for (let c = 0; c < header.length; c += 1) {
      obj[header[c]] = (rows[r][c] || '').trim();
    }
    if (!obj.text_excerpt || obj.text_excerpt.startsWith('【模板示例') || obj.text_excerpt.startsWith('[TEMPLATE')) {
      continue;
    }
    out.push({
      doc_id: obj.doc_id || '',
      language: obj.language || MEMBER_PROFILES[state.member].lang,
      platform: obj.platform || MEMBER_PROFILES[state.member].defaultPlatform,
      source_url: obj.source_url || '',
      title_or_context: obj.title_or_context || '',
      text_excerpt: cleanSingleLine(obj.text_excerpt || ''),
      query_cluster: (obj.query_cluster || 'Q1').toUpperCase(),
      post_year: obj.post_year || ''
    });
  }
  return out;
}

// ---------------- Event Wiring ----------------

els.memberSelect.addEventListener('change', async () => {
  await loadMemberState(els.memberSelect.value);
  setStatus(`已切换为 ${MEMBER_PROFILES[state.member].label}（自动前缀 ${MEMBER_PROFILES[state.member].prefix}）。`);
});

els.grabBtn.addEventListener('click', async () => {
  setStatus('正在抓取当前网页...');
  const res = await chrome.runtime.sendMessage({ type: 'CAPTURE_ACTIVE_TAB' });
  if (!res?.ok) {
    setStatus(res?.error || '抓取失败，请刷新网页后重试。', 'err');
    return;
  }
  hydrateFromClip(res.clip);
  await chrome.storage.local.remove('pendingClip');
});

function updateBatchSaveButton() {
  const nChecked = state.batchCandidates.filter((c) => c.checked).length;
  els.saveBatchBtn.textContent = `一键保存已勾选 (${nChecked} 条)`;
}

function renderBatchCandidates() {
  els.batchList.innerHTML = '';
  if (state.batchCandidates.length === 0) {
    els.batchSection.classList.add('hidden');
    return;
  }
  els.batchSection.classList.remove('hidden');
  state.batchCandidates.forEach((cand, idx) => {
    const label = document.createElement('label');
    label.className = 'batch-item';

    const cb = document.createElement('input');
    cb.type = 'checkbox';
    cb.checked = cand.checked;
    cb.addEventListener('change', () => {
      cand.checked = cb.checked;
      updateBatchSaveButton();
    });

    const body = document.createElement('div');
    body.className = 'batch-body';
    const meta = document.createElement('div');
    meta.className = 'batch-meta';
    const lenTxt = cand.language === 'zh' ? `${cand.lenCount} 汉字` : `${cand.lenCount} words`;
    meta.textContent = `#${idx + 1} · ${cand.platform} · ${cand.post_year || '年份待确认'} · ${lenTxt}${cand.scrubbed > 0 ? ` · 已脱敏${cand.scrubbed}处` : ''}`;

    const snippet = document.createElement('div');
    snippet.className = 'batch-snippet';
    snippet.textContent = cand.text_excerpt;

    body.append(meta, snippet);
    label.append(cb, body);
    els.batchList.appendChild(label);
  });
  updateBatchSaveButton();
}

els.batchGrabBtn.addEventListener('click', async () => {
  setStatus('正在扫描本页所有回答/评论...');
  const res = await chrome.runtime.sendMessage({ type: 'BATCH_EXTRACT_ACTIVE_TAB' });
  if (!res?.ok) {
    setStatus(res?.error || '本页批量提取失败。', 'err');
    return;
  }
  const prof = MEMBER_PROFILES[state.member];
  const existingUrls = new Set(state.records.map((r) => normalizeUrlKey(r.source_url)));
  const rawItems = res.batch.items || [];
  let skippedShort = 0;
  let skippedDup = 0;
  const valid = [];

  for (const item of rawItems) {
    const cleanUrl = cleanCanonicalUrl(item.url || res.batch.pageUrl);
    const urlKey = normalizeUrlKey(cleanUrl);
    if (existingUrls.has(urlKey)) {
      skippedDup += 1;
      continue;
    }
    const titleClean = redactPII(cleanTitle(item.title || '')).text;
    const textRes = redactPII(item.text || '');
    const lang = detectLanguage(textRes.text, prof.lang);
    const lenCount = lang === 'zh' ? countHanChars(textRes.text) : countEnWords(textRes.text);
    const minReq = lang === 'zh' ? 30 : 25;
    if (lenCount < minReq) {
      skippedShort += 1;
      continue;
    }
    valid.push({
      checked: valid.length < 5, // Anti-thread-domination default: pre-select first 5 valid answers
      language: lang,
      platform: detectPlatform(cleanUrl, prof.defaultPlatform),
      source_url: cleanUrl,
      title_or_context: titleClean,
      text_excerpt: textRes.text,
      query_cluster: state.activeCluster,
      post_year: item.year || String(new Date().getFullYear()),
      lenCount,
      scrubbed: textRes.scrubbed
    });
  }

  state.batchCandidates = valid;
  els.batchSummaryTitle.textContent = `扫描 ${rawItems.length} 条 → 合格 ${valid.length} 条（过滤短评 ${skippedShort} / 重复 ${skippedDup}）`;
  renderBatchCandidates();

  if (valid.length === 0) {
    setStatus(`扫描了 ${rawItems.length} 条，但全部因字数不足（${skippedShort} 条）或已存在（${skippedDup} 条）被过滤。`, 'warn');
  } else {
    setStatus(`已提取 ${valid.length} 条合格回答并默认勾选前 ${Math.min(5, valid.length)} 条（归入 ${state.activeCluster}），确认后点一键保存！`);
  }
});

els.closeBatchBtn.addEventListener('click', () => {
  state.batchCandidates = [];
  els.batchSection.classList.add('hidden');
});

els.toggleAllBatchBtn.addEventListener('click', () => {
  const allChecked = state.batchCandidates.every((c) => c.checked);
  state.batchCandidates.forEach((c) => { c.checked = !allChecked; });
  renderBatchCandidates();
});

els.saveBatchBtn.addEventListener('click', async () => {
  const picked = state.batchCandidates.filter((c) => c.checked);
  if (picked.length === 0) {
    setStatus('请至少勾选 1 条回答再保存。', 'warn');
    return;
  }
  const existingUrls = new Set(state.records.map((r) => normalizeUrlKey(r.source_url)));
  let added = 0;
  for (const c of picked) {
    const k = normalizeUrlKey(c.source_url);
    if (existingUrls.has(k)) continue;
    existingUrls.add(k);
    state.records.push({
      doc_id: nextDocId(),
      language: c.language,
      platform: c.platform,
      source_url: c.source_url,
      title_or_context: c.title_or_context,
      text_excerpt: c.text_excerpt,
      query_cluster: state.activeCluster,
      post_year: c.post_year
    });
    added += 1;
  }
  state.batchCandidates = [];
  els.batchSection.classList.add('hidden');
  await saveRecords();
  renderAll();
  resetFormDefaults();
  setStatus(`批量保存成功：新增 ${added} 条到 ${state.activeCluster}（当前总计 ${state.records.length} 条）！`);
});

els.cleanPiiBtn.addEventListener('click', () => {
  const t1 = redactPII(els.titleInput.value);
  const t2 = redactPII(els.textInput.value);
  els.titleInput.value = t1.text;
  els.textInput.value = t2.text;
  els.piiInfo.textContent = `已清理换行并脱敏 ${t1.scrubbed + t2.scrubbed} 处`;
  updateLiveValidation();
});

els.langSelect.addEventListener('change', updateLiveValidation);
els.textInput.addEventListener('input', updateLiveValidation);
els.urlInput.addEventListener('input', updateLiveValidation);
els.clusterSelect.addEventListener('change', async () => {
  state.activeCluster = els.clusterSelect.value;
  state.queryCycleIdx = 0;
  await chrome.storage.local.set({ activeCluster: state.activeCluster });
  renderQuotas();
});

els.resetFormBtn.addEventListener('click', () => {
  resetFormDefaults();
  setStatus('表单已清空。');
});

els.clipForm.addEventListener('submit', async (ev) => {
  ev.preventDefault();
  const doc_id = cleanSingleLine(els.docIdInput.value);
  const language = els.langSelect.value;
  const platform = cleanSingleLine(els.platformInput.value);
  const source_url = cleanCanonicalUrl(els.urlInput.value);
  const title_or_context = redactPII(els.titleInput.value).text;
  const text_excerpt = redactPII(els.textInput.value).text;
  const query_cluster = els.clusterSelect.value;
  const post_year = cleanSingleLine(els.yearInput.value);

  if (!doc_id || !platform || !source_url || !title_or_context || !text_excerpt) {
    setStatus('请确保编号、平台、链接、标题和正文都不为空。', 'err');
    return;
  }
  if (!/^https?:\/\//i.test(source_url)) {
    setStatus('链接必须以 http:// 或 https:// 开头。', 'err');
    return;
  }
  if (language === 'zh' && countHanChars(text_excerpt) < 30) {
    setStatus(`中文正文不足 30 汉字（当前 ${countHanChars(text_excerpt)} 字），请选更完整的内容。`, 'warn');
    return;
  }
  if (language === 'en' && countEnWords(text_excerpt) < 25) {
    setStatus(`英文正文不足 25 词（当前 ${countEnWords(text_excerpt)} 词），请选更完整的内容。`, 'warn');
    return;
  }

  const urlKey = normalizeUrlKey(source_url);
  const dupIdx = state.records.findIndex((r, idx) =>
    idx !== state.editingIndex && normalizeUrlKey(r.source_url) === urlKey
  );
  if (dupIdx !== -1) {
    setStatus(`保存拦截：该 URL 已存在于 ${state.records[dupIdx].doc_id}，避免重复录入！`, 'err');
    return;
  }

  const record = {
    doc_id, language, platform, source_url,
    title_or_context, text_excerpt, query_cluster, post_year
  };

  if (state.editingIndex >= 0) {
    state.records[state.editingIndex] = record;
    setStatus(`已更新 ${doc_id}。`);
  } else {
    state.records.push(record);
    setStatus(`已保存 ${doc_id}（当前共 ${state.records.length} 条）！`);
  }

  await saveRecords();
  renderAll();
  resetFormDefaults();
});

document.addEventListener('keydown', (ev) => {
  if ((ev.metaKey || ev.ctrlKey) && ev.key === 'Enter') {
    ev.preventDefault();
    els.clipForm.requestSubmit();
  }
});

els.exportCsvBtn.addEventListener('click', async () => {
  if (state.records.length === 0) {
    setStatus('还没有可导出的记录。', 'warn');
    return;
  }
  const prof = MEMBER_PROFILES[state.member];
  const csvStr = buildCsvString(state.records);
  const blob = new Blob([csvStr], { type: 'text/csv;charset=utf-8' });
  const blobUrl = URL.createObjectURL(blob);
  try {
    await chrome.downloads.download({
      url: blobUrl,
      filename: prof.filename,
      saveAs: true
    });
    setStatus(`已导出 ${state.records.length} 条到 ${prof.filename}（UTF-8 带 BOM，可直接质检合并）。`);
  } catch (err) {
    setStatus(`导出失败：${err.message}`, 'err');
  } finally {
    setTimeout(() => URL.revokeObjectURL(blobUrl), 5000);
  }
});

els.importCsvBtn.addEventListener('click', () => els.importFileInput.click());
els.importFileInput.addEventListener('change', async (ev) => {
  const file = ev.target.files?.[0];
  if (!file) return;
  const content = await file.text();
  const imported = parseCsvText(content);
  const existingUrls = new Set(state.records.map((r) => normalizeUrlKey(r.source_url)));
  let added = 0;
  for (const r of imported) {
    const k = normalizeUrlKey(r.source_url);
    if (!k || existingUrls.has(k)) continue;
    existingUrls.add(k);
    if (!r.doc_id) r.doc_id = nextDocId();
    state.records.push(r);
    added += 1;
  }
  await saveRecords();
  renderAll();
  resetFormDefaults();
  els.importFileInput.value = '';
  setStatus(`导入完成：新增 ${added} 条（自动跳过 ${imported.length - added} 条重复）。`);
});

els.clearAllBtn.addEventListener('click', () => {
  if (state.records.length === 0) return;
  els.confirmClearDialog.showModal();
});
els.cancelClearBtn.addEventListener('click', () => els.confirmClearDialog.close());
els.confirmClearBtn.addEventListener('click', async () => {
  state.records = [];
  await saveRecords();
  renderAll();
  resetFormDefaults();
  els.confirmClearDialog.close();
  setStatus('已清空本组记录。');
});

chrome.runtime.onMessage.addListener((message) => {
  if (message?.type === 'PENDING_CLIP_READY' && message.clip) {
    hydrateFromClip(message.clip);
    chrome.storage.local.remove('pendingClip');
  }
});

(async () => {
  const initData = await chrome.storage.local.get(['selectedMember2P', 'activeCluster', 'pendingClip']);
  const member = initData.selectedMember2P && MEMBER_PROFILES[initData.selectedMember2P] ? initData.selectedMember2P : 'ZH';
  els.memberSelect.value = member;
  if (initData.activeCluster) state.activeCluster = initData.activeCluster;
  await loadMemberState(member);
  if (initData.pendingClip) {
    hydrateFromClip(initData.pendingClip);
    await chrome.storage.local.remove('pendingClip');
  }
})();
