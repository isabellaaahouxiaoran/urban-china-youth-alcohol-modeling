// Manifest V3 Service Worker v1.1.0 — Corpus Clipper (BASIS Shenzhen Research Team)
// Supports both Single Selection Clip (with answer-level permalink resolution)
// AND 1-Click Batch Extraction of multi-answer/multi-comment pages (Zhihu, Reddit, Quora, Douban, Weibo, XHS, Bilibili).

const MENU_CLIP_ID = 'clip-to-alcohol-corpus';

chrome.runtime.onInstalled.addListener(async () => {
  try {
    await chrome.sidePanel.setPanelBehavior({ openPanelOnActionClick: true });
  } catch (err) {
    console.error('setPanelBehavior failed:', err);
  }

  chrome.contextMenus.removeAll(() => {
    chrome.contextMenus.create({
      id: MENU_CLIP_ID,
      title: '一键抓取到酒精研究表 (Clip to Corpus)',
      contexts: ['selection', 'page']
    });
  });
});

chrome.runtime.onStartup.addListener(async () => {
  try {
    await chrome.sidePanel.setPanelBehavior({ openPanelOnActionClick: true });
  } catch (err) {
    console.error('onStartup setPanelBehavior failed:', err);
  }
});

// ---------------- In-Tab Single Extractor (with Answer-Level URL/Year Detection) ----------------
function extractPageClipFromDom(fallbackSelection) {
  let url = window.location.href;
  const host = window.location.hostname.toLowerCase();

  const extractYear = (str) => {
    if (!str) return '';
    const m = String(str).match(/\b(202[0-6]|201[5-9])\b/);
    return m ? m[1] : '';
  };

  const pickFirstText = (root, selectors) => {
    for (const sel of selectors) {
      const el = root.querySelector(sel);
      if (el) {
        const t = (el.innerText || el.textContent || '').trim();
        if (t.length >= 20) return t;
      }
    }
    return '';
  };

  let selectedText = '';
  let selectionContainer = null;
  try {
    const sel = window.getSelection();
    if (sel && sel.toString().trim().length > 0) {
      selectedText = sel.toString().trim();
      const node = sel.anchorNode;
      const el = node && node.nodeType === 1 ? node : node?.parentElement;
      if (el) {
        selectionContainer = el.closest(
          '.AnswerItem, .List-item, .ContentItem, shreddit-comment, .Comment, .reply-item, .note-item'
        );
      }
    }
  } catch (_) {}
  if (!selectedText && fallbackSelection) {
    selectedText = String(fallbackSelection).trim();
  }

  // If user highlighted inside a specific Zhihu answer or Reddit comment, grab THAT item's permalink & year!
  let itemYear = '';
  if (selectionContainer) {
    if (host.includes('zhihu.com')) {
      const ansLink = selectionContainer.querySelector('a[href*="/answer/"]');
      if (ansLink && ansLink.href) url = ansLink.href;
      const timeEl = selectionContainer.querySelector('.ContentItem-time, a[href*="/answer/"]');
      itemYear = extractYear(timeEl?.textContent || '');
    } else if (host.includes('reddit.com')) {
      const pl = selectionContainer.getAttribute('permalink');
      if (pl) url = new URL(pl, window.location.origin).href;
      else {
        const a = selectionContainer.querySelector('a[href*="/comments/"]');
        if (a && a.href) url = a.href;
      }
      const tEl = selectionContainer.querySelector('time[datetime], faceplate-timeago');
      itemYear = extractYear(tEl?.getAttribute('datetime') || tEl?.getAttribute('ts') || tEl?.textContent || '');
    }
  }

  let mainText = '';
  if (!selectedText) {
    if (host.includes('zhihu.com')) {
      mainText = pickFirstText(document, [
        '.AnswerItem .RichContent-inner',
        '.QuestionAnswer-content .RichContent-inner',
        '.Post-RichTextContainer',
        '.RichText'
      ]);
    } else if (host.includes('xiaohongshu.com')) {
      mainText = pickFirstText(document, [
        '#detail-desc .note-text',
        '#detail-desc',
        '.note-content .desc',
        '.note-scroller .desc'
      ]);
    } else if (host.includes('weibo.com') || host.includes('weibo.cn')) {
      mainText = pickFirstText(document, ['[class*="detail_wbtext"]', '.WB_text', 'article']);
    } else if (host.includes('douban.com')) {
      mainText = pickFirstText(document, ['.topic-richtext', '.topic-content .rich-content', '#link-report']);
    } else if (host.includes('bilibili.com')) {
      mainText = pickFirstText(document, ['.desc-info-text', '.video-desc-container', '.opus-module-content', '.article-content']);
    } else if (host.includes('reddit.com')) {
      mainText = pickFirstText(document, [
        'shreddit-post [slot="text-body"]',
        '[data-test-id="post-content"]',
        '.expando .usertext-body',
        'shreddit-comment [slot="comment"]',
        'article'
      ]);
    } else if (host.includes('quora.com')) {
      mainText = pickFirstText(document, ['.q-box.spacing_log_answer_content', '[class*="AnswerBase"]', 'article']);
    } else {
      mainText = pickFirstText(document, ['article', 'main', 'p']);
    }
  }

  let title = '';
  if (host.includes('zhihu.com')) {
    title = pickFirstText(document, ['h1.QuestionHeader-title', 'h1.Post-Title', 'h1']) || document.title;
  } else if (host.includes('xiaohongshu.com')) {
    title = pickFirstText(document, ['#detail-title', '.note-content .title', 'h1']) || document.title;
  } else if (host.includes('reddit.com')) {
    title = pickFirstText(document, ['shreddit-post h1', 'h1[slot="title"]', 'h1']) || document.title;
  } else {
    title = pickFirstText(document, ['h1']) || document.title;
  }

  let year = itemYear;
  if (!year) {
    const timeEls = Array.from(document.querySelectorAll('time[datetime], meta[property*="published"], meta[name*="date"], .ContentItem-time'));
    for (const el of timeEls.slice(0, 25)) {
      const y = extractYear(el.getAttribute('datetime') || el.getAttribute('content') || el.textContent || '');
      if (y) { year = y; break; }
    }
  }

  return {
    url,
    title: (title || '').trim(),
    text: (selectedText || mainText || '').trim(),
    usedSelection: Boolean(selectedText),
    year
  };
}

// ---------------- In-Tab Batch Extractor (Multi-Answer / Multi-Comment Pages) ----------------
function extractBatchFromDom() {
  const pageUrl = window.location.href;
  const host = window.location.hostname.toLowerCase();
  const items = [];
  const seenLocalUrls = new Set();

  const extractYear = (str) => {
    if (!str) return '';
    const m = String(str).match(/\b(202[0-6]|201[5-9])\b/);
    return m ? m[1] : '';
  };

  const getTitle = (sels) => {
    for (const s of sels) {
      const el = document.querySelector(s);
      if (el && el.textContent.trim().length > 2) return el.textContent.trim();
    }
    return document.title || '';
  };

  const pushItem = (url, title, text, year) => {
    const cleanText = String(text || '').replace(/\s+/g, ' ').trim();
    if (!cleanText || cleanText.length < 15) return;
    const key = String(url || '').split('#')[0];
    if (seenLocalUrls.has(key)) return;
    seenLocalUrls.add(key);
    items.push({
      url: url || pageUrl,
      title: String(title || '').trim(),
      text: cleanText,
      year: year || ''
    });
  };

  // 1. Zhihu Question Page (multiple .AnswerItem / .List-item blocks)
  if (host.includes('zhihu.com')) {
    const qTitle = getTitle(['h1.QuestionHeader-title', 'h1.Post-Title', 'h1']);
    const cards = Array.from(document.querySelectorAll('.AnswerItem, .List-item .ContentItem'));
    const seenEls = new Set();
    for (const card of cards) {
      const itemEl = card.closest('.AnswerItem') || card;
      if (seenEls.has(itemEl)) continue;
      seenEls.add(itemEl);
      // Skip ads explicitly
      if (itemEl.closest('.Pc-card, .Pc-feedAd-container, [class*="AdCard"], [class*="Advert"]')) continue;
      const fullTxt = itemEl.textContent || '';
      if (fullTxt.includes('的广告') || fullTxt.includes('广告 ·')) continue;

      const bodyEl = itemEl.querySelector('.RichContent-inner .RichText, .RichContent-inner, .RichText');
      if (!bodyEl) continue;
      const ansLink = itemEl.querySelector('a[href*="/answer/"]');
      const ansUrl = ansLink && ansLink.href ? ansLink.href : `${pageUrl}#ans_${items.length + 1}`;
      const timeEl = itemEl.querySelector('.ContentItem-time, a[href*="/answer/"]');
      const yr = extractYear(timeEl?.textContent || ansLink?.textContent || '');
      pushItem(ansUrl, qTitle, bodyEl.innerText || bodyEl.textContent, yr);
    }
  }
  // 2. Reddit Post + Top-Level Comments
  else if (host.includes('reddit.com')) {
    const rTitle = getTitle(['shreddit-post h1', 'h1[slot="title"]', 'h1']);
    const postEl = document.querySelector('shreddit-post');
    if (postEl) {
      const postBody = postEl.querySelector('[slot="text-body"], [data-test-id="post-content"]');
      const postYear = extractYear(postEl.getAttribute('created-timestamp') || document.querySelector('time[datetime]')?.getAttribute('datetime') || '');
      if (postBody) pushItem(pageUrl, rTitle, postBody.innerText || postBody.textContent, postYear);
    }
    const comments = Array.from(document.querySelectorAll('shreddit-comment'));
    for (const c of comments) {
      const author = (c.getAttribute('author') || '').toLowerCase();
      if (author === 'automoderator' || author === '[deleted]') continue;
      const bodyEl = c.querySelector('[slot="comment"]');
      if (!bodyEl) continue;
      const pl = c.getAttribute('permalink');
      const cUrl = pl ? new URL(pl, window.location.origin).href : `${pageUrl}#c_${items.length + 1}`;
      const tEl = c.querySelector('time[datetime], faceplate-timeago');
      const yr = extractYear(tEl?.getAttribute('datetime') || tEl?.getAttribute('ts') || tEl?.textContent || '');
      pushItem(cUrl, rTitle, bodyEl.innerText || bodyEl.textContent, yr);
    }
  }
  // 3. Xiaohongshu Note Detail + Comments
  else if (host.includes('xiaohongshu.com')) {
    const xTitle = getTitle(['#detail-title', '.note-content .title', 'h1']);
    const descEl = document.querySelector('#detail-desc .note-text, #detail-desc, .note-content .desc');
    const dateEl = document.querySelector('.bottom-container .date, .date');
    const yr = extractYear(dateEl?.textContent || '');
    if (descEl) pushItem(pageUrl, xTitle, descEl.innerText || descEl.textContent, yr);
    const cmts = Array.from(document.querySelectorAll('.comment-item .content, .note-text'));
    let idx = 1;
    for (const cm of cmts) {
      if (cm === descEl || descEl?.contains(cm)) continue;
      const pItem = cm.closest('.comment-item');
      const cyr = extractYear(pItem?.querySelector('.date')?.textContent || '') || yr;
      pushItem(`${pageUrl}#comment_${idx}`, xTitle, cm.innerText || cm.textContent, cyr);
      idx += 1;
    }
  }
  // 4. Douban Group Topic + Replies
  else if (host.includes('douban.com')) {
    const dTitle = getTitle(['h1', '.article h1']);
    const mainEl = document.querySelector('.topic-richtext, #link-report');
    const mainYear = extractYear(document.querySelector('.create-time, .color-green')?.textContent || '');
    if (mainEl) pushItem(pageUrl, dTitle, mainEl.innerText || mainEl.textContent, mainYear);
    const replies = Array.from(document.querySelectorAll('#comments .comment-item, .reply-item'));
    let idx = 1;
    for (const r of replies) {
      const txtEl = r.querySelector('.reply-content, p');
      if (!txtEl) continue;
      const cid = r.getAttribute('data-cid') || r.id || `r_${idx}`;
      const ryr = extractYear(r.querySelector('.pubtime')?.textContent || '') || mainYear;
      pushItem(`${pageUrl}#${cid}`, dTitle, txtEl.innerText || txtEl.textContent, ryr);
      idx += 1;
    }
  }
  // 5. Quora Multi-Answer Question Page
  else if (host.includes('quora.com')) {
    const qTitle = getTitle(['h1', '[class*="QuestionText"]']);
    const answers = Array.from(document.querySelectorAll('.q-box.spacing_log_answer_content, [class*="AnswerBase"]'));
    let idx = 1;
    for (const a of answers) {
      const linkEl = a.closest('.q-box')?.querySelector('a[href*="/answer/"]');
      const aUrl = linkEl && linkEl.href ? linkEl.href : `${pageUrl}#ans_${idx}`;
      const yr = extractYear(a.closest('.q-box')?.textContent || '');
      pushItem(aUrl, qTitle, a.innerText || a.textContent, yr);
      idx += 1;
    }
  }
  // 6. Weibo / Bilibili / Generic Multi-Comment Fallback
  else {
    const gTitle = getTitle(['h1']);
    const candidates = Array.from(document.querySelectorAll('[class*="detail_wbtext"], .WB_text, .reply-content, article, .comment-content'));
    let idx = 1;
    for (const el of candidates) {
      const aLink = el.closest('article, .card, .feed-card')?.querySelector('a[href*="weibo.com/"], a[href*="/status/"]');
      const u = aLink?.href || (idx === 1 ? pageUrl : `${pageUrl}#item_${idx}`);
      const yr = extractYear(el.closest('article, .card')?.textContent || '');
      pushItem(u, gTitle, el.innerText || el.textContent, yr);
      idx += 1;
    }
  }

  return {
    pageUrl,
    totalFound: items.length,
    items
  };
}

function showPageToast(message) {
  const existing = document.getElementById('basis-corpus-clipper-toast');
  if (existing) existing.remove();
  const toast = document.createElement('div');
  toast.id = 'basis-corpus-clipper-toast';
  toast.textContent = message;
  Object.assign(toast.style, {
    position: 'fixed',
    top: '18px',
    right: '18px',
    zIndex: '2147483647',
    background: '#111111',
    color: '#FFFFFF',
    fontFamily: 'Helvetica Neue, Arial, PingFang SC, sans-serif',
    fontSize: '13px',
    fontWeight: '500',
    padding: '10px 16px',
    borderRadius: '6px',
    boxShadow: '0 4px 16px rgba(0,0,0,0.22)',
    opacity: '0',
    transition: 'opacity 160ms ease'
  });
  document.documentElement.appendChild(toast);
  requestAnimationFrame(() => { toast.style.opacity = '1'; });
  setTimeout(() => {
    toast.style.opacity = '0';
    setTimeout(() => toast.remove(), 200);
  }, 2200);
}

async function captureTabAndNotify(tab, fallbackSelection = '') {
  if (!tab || !tab.id || !tab.url || tab.url.startsWith('chrome://') || tab.url.startsWith('edge://')) {
    return { ok: false, error: '当前页面不支持抓取（请在知乎/小红书/Reddit等普通网页使用）。' };
  }
  try {
    const results = await chrome.scripting.executeScript({
      target: { tabId: tab.id },
      func: extractPageClipFromDom,
      args: [fallbackSelection]
    });
    const clip = results?.[0]?.result;
    if (!clip) {
      return { ok: false, error: '未能读取页面文本，请先用鼠标选中要采集的段落后再试。' };
    }
    clip.capturedAt = Date.now();
    await chrome.storage.local.set({ pendingClip: clip });
    try {
      await chrome.runtime.sendMessage({ type: 'PENDING_CLIP_READY', clip });
    } catch (_) {}
    const modeHint = clip.usedSelection ? '已抓取选中回答/段落' : '已抓取主帖正文';
    await chrome.scripting.executeScript({
      target: { tabId: tab.id },
      func: showPageToast,
      args: [`${modeHint} → 请在右侧边栏按 ⌘/Ctrl+Enter 保存`]
    });
    return { ok: true, clip };
  } catch (err) {
    return { ok: false, error: `抓取失败：${err.message}` };
  }
}

async function batchExtractActiveTab(tab) {
  if (!tab || !tab.id || !tab.url || tab.url.startsWith('chrome://') || tab.url.startsWith('edge://')) {
    return { ok: false, error: '当前页面不支持批量提取（请在知乎问题页/Reddit帖子页/小红书/豆瓣/Quora使用）。' };
  }
  try {
    const results = await chrome.scripting.executeScript({
      target: { tabId: tab.id },
      func: extractBatchFromDom
    });
    const batch = results?.[0]?.result;
    if (!batch || !batch.items || batch.items.length === 0) {
      return { ok: false, error: '本页未识别到多条回答结构，请用鼠标划选单条正文按 Alt+Shift+C 抓取。' };
    }
    await chrome.scripting.executeScript({
      target: { tabId: tab.id },
      func: showPageToast,
      args: [`已扫描本页 ${batch.items.length} 条回答 → 请在右侧边栏勾选保存`]
    });
    return { ok: true, batch };
  } catch (err) {
    return { ok: false, error: `批量扫描失败：${err.message}` };
  }
}

chrome.contextMenus.onClicked.addListener(async (info, tab) => {
  if (info.menuItemId !== MENU_CLIP_ID || !tab) return;
  try { await chrome.sidePanel.open({ windowId: tab.windowId }); } catch (_) {}
  await captureTabAndNotify(tab, info.selectionText || '');
});

chrome.commands.onCommand.addListener(async (command) => {
  if (command !== 'clip-current-selection') return;
  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  if (!tab) return;
  try { await chrome.sidePanel.open({ windowId: tab.windowId }); } catch (_) {}
  await captureTabAndNotify(tab, '');
});

chrome.runtime.onMessage.addListener((message, sender, sendResponse) => {
  if (message?.type === 'CAPTURE_ACTIVE_TAB') {
    (async () => {
      const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
      sendResponse(await captureTabAndNotify(tab, ''));
    })();
    return true;
  }
  if (message?.type === 'BATCH_EXTRACT_ACTIVE_TAB') {
    (async () => {
      const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
      sendResponse(await batchExtractActiveTab(tab));
    })();
    return true;
  }
  if (message?.type === 'UPDATE_BADGE') {
    (async () => {
      const n = Number(message.count || 0);
      await chrome.action.setBadgeText({ text: n > 0 ? String(n) : '' });
      await chrome.action.setBadgeBackgroundColor({ color: '#111111' });
      sendResponse({ ok: true });
    })();
    return true;
  }
});
