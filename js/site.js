/* site.js: dark mode, the contents sidebar, search, and small reading aids.
   Plain JavaScript, no dependencies. Loaded with `defer`, so it runs after
   the page (and the notes' own jQuery TOC script) has been parsed. */
(function () {
  'use strict';

  var root = document.documentElement;
  var body = document.body;
  var mainContent = document.querySelector('.main-content');

  function el(tag, attrs, html) {
    var e = document.createElement(tag);
    if (attrs) for (var k in attrs) e.setAttribute(k, attrs[k]);
    if (html != null) e.innerHTML = html;
    return e;
  }
  function escapeHtml(s) {
    return String(s).replace(/[&<>"']/g, function (c) {
      return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c];
    });
  }
  function cleanLabel(s) {
    return s.replace(/\s+/g, ' ').replace(/[:：]\s*$/, '').trim();
  }

  /* ---------------------------------------------------------------- Theme */
  var darkQuery = window.matchMedia ? window.matchMedia('(prefers-color-scheme: dark)') : null;
  function currentTheme() {
    var t = root.getAttribute('data-theme');
    if (t) return t;
    return darkQuery && darkQuery.matches ? 'dark' : 'light';
  }
  function setTheme(t) {
    root.setAttribute('data-theme', t);
    try { localStorage.setItem('theme', t); } catch (e) {}
    updateThemeButton();
  }
  var themeBtn = el('button', { type: 'button', 'class': 'nav-tool theme-toggle' });
  function updateThemeButton() {
    var dark = currentTheme() === 'dark';
    themeBtn.innerHTML = '<i class="fa ' + (dark ? 'fa-sun-o' : 'fa-moon-o') + '" aria-hidden="true"></i>';
    themeBtn.setAttribute('aria-label', dark ? 'Switch to light mode' : 'Switch to dark mode');
    themeBtn.title = themeBtn.getAttribute('aria-label');
  }
  themeBtn.addEventListener('click', function () {
    setTheme(currentTheme() === 'dark' ? 'light' : 'dark');
  });
  if (darkQuery && darkQuery.addEventListener) darkQuery.addEventListener('change', updateThemeButton);
  updateThemeButton();

  /* ------------------------------------------------------------ Nav tools */
  var searchBtn = el('button', { type: 'button', 'class': 'nav-tool search-open', 'aria-label': 'Search the notes', title: 'Search the notes (press /)' },
    '<i class="fa fa-search" aria-hidden="true"></i><span>Search</span><kbd>/</kbd>');
  var navItems = document.querySelector('.main-nav-items');
  var tools = el(navItems ? 'li' : 'div', { 'class': 'nav-tools' + (navItems ? '' : ' floating') });
  tools.appendChild(searchBtn);
  tools.appendChild(themeBtn);
  (navItems || body).appendChild(tools);

  /* --------------------------------------------------- Contents sidebar */
  // Notes mark their sections like this:
  //   ## Introduction {: #content1}
  //   1. **CNNs:**{: .bodyContents1 #bodyContents11}
  // The sidebar lists every content<N> heading with its bodyContents<N> items.
  function buildToc() {
    if (!mainContent) return null;
    var heads = mainContent.querySelectorAll('h2[id^="content"]');
    var items = [];
    heads.forEach(function (h) {
      var m = h.id.match(/^content(\d+)$/);
      if (!m) return;
      var n = m[1];
      var subs = mainContent.querySelectorAll('.bodyContents' + n + '[id]');
      items.push({ el: h, label: cleanLabel(h.textContent), subs: Array.prototype.map.call(subs, function (s) {
        return { el: s, label: cleanLabel(s.textContent) };
      }) });
    });
    // Pages without that markup: fall back to their h2/h3 headings.
    if (!items.length) {
      var hs = mainContent.querySelectorAll('h2[id], h3[id]');
      if (hs.length < 3) return null;
      var cur = null;
      hs.forEach(function (h) {
        if (h.tagName === 'H2' || !cur) { cur = { el: h, label: cleanLabel(h.textContent), subs: [] }; items.push(cur); }
        else cur.subs.push({ el: h, label: cleanLabel(h.textContent) });
      });
    }
    var total = items.reduce(function (a, it) { return a + 1 + it.subs.length; }, 0);
    if (total < 3) return null;

    var aside = el('nav', { 'class': 'toc-sidebar', 'aria-label': 'Contents' });
    aside.appendChild(el('h2', null, 'Contents'));
    var ol = el('ol');
    var links = [];
    items.forEach(function (it) {
      var li = el('li', { 'class': 'toc-l1' });
      var a = el('a', { href: '#' + it.el.id });
      a.textContent = it.label;
      li.appendChild(a);
      links.push({ a: a, target: it.el });
      if (it.subs.length) {
        var sub = el('ol');
        it.subs.forEach(function (s) {
          if (!s.el.id || !s.label) return;
          var sli = el('li', { 'class': 'toc-l2' });
          var sa = el('a', { href: '#' + s.el.id });
          sa.textContent = s.label;
          sli.appendChild(sa);
          sub.appendChild(sli);
          links.push({ a: sa, target: s.el });
        });
        li.appendChild(sub);
      }
      ol.appendChild(li);
    });
    aside.appendChild(ol);

    // Put the sidebar and the note side by side.
    var layout = el('div', { 'class': 'note-layout' });
    mainContent.parentNode.insertBefore(layout, mainContent);
    layout.appendChild(aside);
    layout.appendChild(mainContent);
    body.classList.add('has-toc');

    // Drawer for narrow screens.
    var fab = el('button', { type: 'button', 'class': 'toc-fab', 'aria-label': 'Show contents', title: 'Contents' }, '<i class="fa fa-list-ul" aria-hidden="true"></i>');
    var backdrop = el('div', { 'class': 'toc-backdrop' });
    function closeDrawer() { body.classList.remove('toc-open'); }
    fab.addEventListener('click', function () { body.classList.toggle('toc-open'); });
    backdrop.addEventListener('click', closeDrawer);
    aside.addEventListener('click', function (e) { if (e.target.closest('a')) closeDrawer(); });
    document.addEventListener('keydown', function (e) { if (e.key === 'Escape') closeDrawer(); });
    body.appendChild(fab);
    body.appendChild(backdrop);

    // Highlight the section being read.
    var active = null;
    if (links.length > 25) aside.classList.add('collapsing');
    function setActive(link) {
      if (link === active) return;
      if (active) active.a.classList.remove('active');
      active = link;
      var open = aside.querySelector('.toc-l1.open');
      var li = link ? link.a.closest('.toc-l1') : aside.querySelector('.toc-l1');
      if (open !== li) {
        if (open) open.classList.remove('open');
        if (li) li.classList.add('open');
      }
      if (!link) return;
      link.a.classList.add('active');
      var box = aside.getBoundingClientRect(), r = link.a.getBoundingClientRect();
      if (getComputedStyle(aside).position === 'sticky' && (r.top < box.top + 40 || r.bottom > box.bottom - 40)) {
        aside.scrollTop += r.top - box.top - box.height / 3;
      }
    }
    var ticking = false;
    function onScroll() {
      if (ticking) return;
      ticking = true;
      requestAnimationFrame(function () {
        ticking = false;
        var y = window.innerHeight * 0.25, found = null;
        for (var i = 0; i < links.length; i++) {
          var t = links[i].target.getBoundingClientRect().top;
          if (t <= y) found = links[i]; else break;
        }
        setActive(found);
      });
    }
    window.addEventListener('scroll', onScroll, { passive: true });
    onScroll();
    return aside;
  }
  buildToc();

  /* ------------------------------------------ Link icons on section titles */
  if (mainContent) {
    mainContent.querySelectorAll('[id^="bodyContents"], h2[id^="content"]').forEach(function (t) {
      var a = el('a', { href: '#' + t.id, 'class': 'section-link', 'aria-label': 'Link to this section', title: 'Link to this section' }, '#');
      t.insertAdjacentElement('afterend', a);
    });
  }

  /* ------------------------------------- Reading progress and back-to-top */
  var bar = el('div', { 'class': 'read-progress', 'aria-hidden': 'true' });
  var toTop = el('button', { type: 'button', 'class': 'to-top', 'aria-label': 'Back to top', title: 'Back to top' }, '<i class="fa fa-arrow-up" aria-hidden="true"></i>');
  toTop.addEventListener('click', function () { window.scrollTo({ top: 0, behavior: 'smooth' }); });
  body.appendChild(bar);
  body.appendChild(toTop);
  var raf = false;
  window.addEventListener('scroll', function () {
    if (raf) return;
    raf = true;
    requestAnimationFrame(function () {
      raf = false;
      var h = document.documentElement.scrollHeight - window.innerHeight;
      bar.style.width = (h > 0 ? Math.min(100, window.scrollY / h * 100) : 0) + '%';
      toTop.classList.toggle('show', window.scrollY > 900);
    });
  }, { passive: true });

  /* ------------------------------ Typeset math revealed by "Show" buttons */
  // showTextPopInject() adds text (often with math) after the page has been
  // typeset, so MathJax needs to look at it again.
  document.addEventListener('click', function (e) {
    var b = e.target.closest && e.target.closest('button');
    if (!b || !window.MathJax || !MathJax.typesetPromise) return;
    setTimeout(function () {
      var next = b.nextElementSibling;
      if (next && next.offsetParent !== null) MathJax.typesetPromise([next]).catch(function () {});
    }, 0);
  });

  /* ----------------------------------------- Keep wide math on the page */
  // MathJax 4 wraps long equations, but some can't wrap (matrices, long \text,
  // inline math in deep lists). Any that still stick out of the text column
  // become a scrollable block instead of widening the whole page on phones.
  function fitWideMath() {
    if (!mainContent) return;
    var limit = mainContent.getBoundingClientRect().right + 1;
    var wide = [];
    // Measure everything first, then change classes, so layout runs once.
    mainContent.querySelectorAll('mjx-container:not(.math-scroll)').forEach(function (m) {
      if (m.offsetParent === null) return;
      var over = m.getBoundingClientRect().right > limit;
      // A wrapped inline formula can have one piece that still sticks out.
      var kids = over ? [] : m.querySelectorAll('mjx-math > *, mjx-linebox, mjx-mstyle, mjx-texatom, mjx-mtable');
      for (var i = 0; i < kids.length && !over; i++) over = kids[i].getBoundingClientRect().right > limit;
      if (over) wide.push(m);
    });
    wide.forEach(function (m) { m.classList.add('math-scroll'); });
  }
  function whenMathReady(fn) {
    if (window.MathJax && MathJax.startup && MathJax.startup.promise) MathJax.startup.promise.then(fn);
    else setTimeout(function () { whenMathReady(fn); }, 200);
  }
  whenMathReady(function () { fitWideMath(); setTimeout(fitWideMath, 1500); });
  var resizeTimer = null;
  window.addEventListener('resize', function () { clearTimeout(resizeTimer); resizeTimer = setTimeout(fitWideMath, 250); });

  /* --------------------------------------------------------------- Search */
  var overlay = el('div', { 'class': 'search-overlay', role: 'dialog', 'aria-modal': 'true', 'aria-label': 'Search the notes' });
  overlay.innerHTML =
    '<div class="search-box no-math">' +
      '<div class="search-input-row"><i class="fa fa-search" aria-hidden="true"></i>' +
        '<input class="search-input" type="search" placeholder="Search all notes, e.g. dropout, KL divergence, LSTM" autocomplete="off" spellcheck="false" aria-label="Search">' +
        '<button type="button" class="search-close">Esc</button></div>' +
      '<ul class="search-results" role="listbox"></ul>' +
      '<div class="search-status"></div>' +
      '<div class="search-hint">↑ ↓ to move · Enter to open · matches jump to the section</div>' +
    '</div>';
  body.appendChild(overlay);
  var input = overlay.querySelector('.search-input');
  var list = overlay.querySelector('.search-results');
  var status = overlay.querySelector('.search-status');
  var index = null, loading = null, sel = -1, lastFocus = null;

  function loadIndex() {
    if (index) return Promise.resolve(index);
    if (loading) return loading;
    status.textContent = 'Loading the index…';
    loading = fetch((window.SEARCH_INDEX_URL || '/search.json'), { credentials: 'same-origin' })
      .then(function (r) { if (!r.ok) throw new Error(r.status); return r.json(); })
      .then(function (data) {
        // Flatten: one record per page intro and one per section.
        var recs = [];
        data.forEach(function (p) {
          var title = p[0], url = p[1];
          recs.push({ page: title, url: url, head: '', text: p[2] || '', hay: (title + ' ' + (p[2] || '')).toLowerCase(), ht: title.toLowerCase(), hh: '' });
          (p[3] || []).forEach(function (s) {
            recs.push({ page: title, url: url + '#bodyContents' + s[0], head: s[1], text: s[2] || '',
              hay: (title + ' ' + s[1] + ' ' + (s[2] || '')).toLowerCase(), ht: title.toLowerCase(), hh: s[1].toLowerCase() });
          });
        });
        index = recs;
        status.textContent = '';
        return index;
      })
      .catch(function () { loading = null; status.textContent = 'Search is unavailable right now.'; });
    return loading;
  }

  function score(rec, terms, phrase) {
    var s = 0;
    for (var i = 0; i < terms.length; i++) {
      var t = terms[i];
      if (rec.hay.indexOf(t) < 0) return 0;
      if (rec.hh && rec.hh.indexOf(t) >= 0) s += 12;
      if (rec.ht.indexOf(t) >= 0) s += rec.head ? 4 : 10;
      s += 1;
    }
    if (phrase && terms.length > 1) {
      if (rec.hh.indexOf(phrase) >= 0) s += 20;
      else if (rec.hay.indexOf(phrase) >= 0) s += 6;
    }
    if (!rec.head) s -= 2;          // prefer a section over a whole page
    return s;
  }

  function snippet(text, terms) {
    if (!text) return '';
    var lower = text.toLowerCase(), pos = -1;
    for (var i = 0; i < terms.length && pos < 0; i++) pos = lower.indexOf(terms[i]);
    var start = Math.max(0, pos - 60);
    var out = (start > 0 ? '…' : '') + text.slice(start, start + 180) + (text.length > start + 180 ? '…' : '');
    out = escapeHtml(out);
    terms.forEach(function (t) {
      if (t.length < 2) return;
      out = out.replace(new RegExp('(' + t.replace(/[.*+?^${}()|[\]\\]/g, '\\$&') + ')', 'ig'), '<mark>$1</mark>');
    });
    return out;
  }

  function render() {
    var q = input.value.trim().toLowerCase();
    list.innerHTML = '';
    sel = -1;
    if (!q) { status.textContent = index ? 'Type to search ' + index.length.toLocaleString() + ' sections of notes.' : ''; return; }
    if (!index) return;
    var terms = q.split(/\s+/).filter(Boolean);
    var hits = [];
    for (var i = 0; i < index.length; i++) {
      var sc = score(index[i], terms, q);
      if (sc > 0) hits.push([sc, index[i]]);
    }
    hits.sort(function (a, b) { return b[0] - a[0]; });
    var seen = {}, shown = 0;
    for (var j = 0; j < hits.length && shown < 40; j++) {
      var r = hits[j][1];
      if (seen[r.url]) continue;
      seen[r.url] = 1;
      shown++;
      var li = el('li', { role: 'option' });
      var a = el('a', { href: r.url });
      a.innerHTML = (r.head ? '<span class="r-page">' + escapeHtml(r.page) + '</span>' : '') +
        '<span class="r-title">' + escapeHtml(r.head || r.page) + '</span>' +
        '<span class="r-snip">' + snippet(r.text, terms) + '</span>';
      li.appendChild(a);
      list.appendChild(li);
    }
    status.textContent = shown ? (hits.length > shown ? 'Showing the best ' + shown + ' of ' + hits.length + ' matches.' : '') : 'No matches. Try fewer or shorter words.';
  }

  function move(d) {
    var as = list.querySelectorAll('a');
    if (!as.length) return;
    if (sel >= 0 && as[sel]) as[sel].classList.remove('sel');
    sel = (sel + d + as.length) % as.length;
    as[sel].classList.add('sel');
    as[sel].scrollIntoView({ block: 'nearest' });
  }

  function openSearch() {
    lastFocus = document.activeElement;
    overlay.classList.add('open');
    body.style.overflow = 'hidden';
    input.focus();
    input.select();
    loadIndex().then(render);
  }
  function closeSearch() {
    overlay.classList.remove('open');
    body.style.overflow = '';
    if (lastFocus && lastFocus.focus) lastFocus.focus();
  }

  // Homepage: a big search box above the topic cards.
  if (body.classList.contains('page-home') && mainContent) {
    var hs = el('button', { type: 'button', 'class': 'home-search' },
      '<i class="fa fa-search" aria-hidden="true"></i><span>Search every note and section…</span><kbd>/</kbd>');
    hs.addEventListener('click', openSearch);
    mainContent.insertBefore(hs, mainContent.firstChild);
  }
  // 404: suggest notes that live near the missing address, and offer a
  // search seeded with the words from it.
  if (body.classList.contains('page-404')) {
    var GENERIC = /^(work|files|work_files|research|content|html|dl|index|\d+)$/i;
    var segs = decodeURIComponent(location.pathname).replace(/\.html$/, '').split('/').filter(Boolean);
    var words = [];
    segs.join(' ').split(/[\s_\-.&]+/).forEach(function (w) {
      w = w.toLowerCase();
      if (w && !GENERIC.test(w) && words.indexOf(w) < 0) words.push(w);
    });
    var b404 = document.querySelector('.search-404');
    if (b404) b404.addEventListener('click', function () {
      openSearch();
      if (!input.value && words.length) { input.value = words.slice(-2).join(' '); loadIndex().then(render); }
    });
    var box = document.querySelector('.suggest-404');
    if (box && segs.length && segs[0] !== '404.html') loadIndex().then(function (idx) {
      if (!idx) return;
      var cands = [];
      idx.forEach(function (r) {
        if (r.head) return;                       // whole pages only
        var us = r.url.split('/').filter(Boolean), k = 0, s = 0;
        while (k < us.length && k < segs.length && us[k] === segs[k]) { if (!GENERIC.test(us[k])) s += 4; k++; }
        words.forEach(function (w) {
          if (r.ht.indexOf(w) >= 0) s += 4;
          else if (r.url.toLowerCase().indexOf(w) >= 0) s += 2;
        });
        if (/\bTITLE\b/.test(r.page)) s = 0;      // unfinished stub pages
        if (s >= 2) cands.push([s, r]);
      });
      cands.sort(function (a, b) {
        return b[0] - a[0] || a[1].url.localeCompare(b[1].url, undefined, { numeric: true });
      });
      var ul = box.querySelector('ul');
      cands.slice(0, 8).forEach(function (c) {
        var li = el('li');
        var a = el('a', { href: c[1].url });
        a.textContent = c[1].page;
        li.appendChild(a);
        li.appendChild(el('code', null, escapeHtml(c[1].url)));
        ul.appendChild(li);
      });
      if (ul.children.length) box.hidden = false;
    });
  }

  var debounce = null;
  input.addEventListener('input', function () { clearTimeout(debounce); debounce = setTimeout(render, 80); });
  input.addEventListener('keydown', function (e) {
    if (e.key === 'ArrowDown') { e.preventDefault(); move(1); }
    else if (e.key === 'ArrowUp') { e.preventDefault(); move(-1); }
    else if (e.key === 'Enter') {
      var as = list.querySelectorAll('a');
      var target = as[sel >= 0 ? sel : 0];
      if (target) { e.preventDefault(); closeSearch(); window.location.href = target.href; }
    }
  });
  overlay.addEventListener('click', function (e) {
    if (e.target === overlay || e.target.closest('.search-close')) closeSearch();
    else if (e.target.closest('.search-results a')) closeSearch();
  });
  searchBtn.addEventListener('click', openSearch);
  document.addEventListener('keydown', function (e) {
    var typing = /^(INPUT|TEXTAREA|SELECT)$/.test(document.activeElement.tagName) || document.activeElement.isContentEditable;
    if (overlay.classList.contains('open')) {
      if (e.key === 'Escape') { e.preventDefault(); closeSearch(); }
      return;
    }
    if ((e.key === '/' && !typing) || ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k')) {
      e.preventDefault();
      openSearch();
    }
  });
})();
