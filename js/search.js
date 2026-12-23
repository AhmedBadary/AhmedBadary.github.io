// Search across all notes. The index (/search.json, built by zz-search.json)
// is downloaded the first time search is opened; nothing leaves the browser.
(function () {
  var MAX = 30;
  var base = document.currentScript.getAttribute('data-base') || '';
  var dialog, input, status, results, index, loading, timer;

  function el(tag, cls, text) {
    var e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text) e.textContent = text;
    return e;
  }
  function decode(s) {
    return s.indexOf('&') < 0 ? s : new DOMParser().parseFromString(s.replace(/</g, '&lt;'), 'text/html').documentElement.textContent;
  }

  function load() {
    return loading = loading || fetch(base + '/search.json').then(function (r) {
      if (!r.ok) throw new Error(r.status);
      return r.json();
    }).then(function (pages) {
      // When two files share a permalink, the later one is what gets published.
      var last = {};
      pages.forEach(function (p) { last[p.u] = p; });
      index = [];
      pages.forEach(function (p) {
        if (last[p.u] !== p) return;
        var seen = {}, title = decode(p.t);
        p.s.forEach(function (s) {
          var id = s[0], n = 1;
          if (id) { n = seen[id] = (seen[id] || 0) + 1; }
          if (id === 'table-of-contents') return;
          var head = decode(s[1]).replace(/\s*:\s*$/, ''), text = decode(s[2]).replace(/^\s*:\s*/, '');
          if (!head && !text && id) return;
          index.push({
            url: base + p.u + (id ? '#' + encodeURIComponent(n > 1 ? id + '--' + n : id) : ''),
            title: title, head: head, text: text,
            lt: title.toLowerCase(), lh: head.toLowerCase(), lx: text.toLowerCase()
          });
        });
      });
    }).catch(function (e) { loading = null; throw e; });
  }

  // Every word must appear in the section (or its note's title).
  function find(query) {
    var words = query.toLowerCase().split(/\s+/).filter(Boolean), phrase = words.join(' '), hits = [];
    var starts = words.map(function (w) {
      return new RegExp('(^|[^a-z0-9])' + w.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'));
    });
    index.forEach(function (d) {
      var score = 0, own = false;
      for (var i = 0; i < words.length; i++) {
        var w = words[i], h = d.lh.indexOf(w) >= 0, x = d.lx.indexOf(w) >= 0, t = d.lt.indexOf(w) >= 0;
        if (!h && !x && !t) return;
        own = own || h || x || !d.head;
        if (h) score += starts[i].test(d.lh) ? 12 : 4;
        if (t) score += starts[i].test(d.lt) ? 6 : 2;
        if (x) score += starts[i].test(d.lx) ? 3 : 1;
      }
      if (!own) return;
      if (d.lh === phrase) score += 30;
      else if (d.lh.indexOf(phrase) >= 0) score += 12;
      if (d.lt.indexOf(phrase) >= 0) score += d.head ? 4 : 30;
      if (d.lx.indexOf(phrase) >= 0) score += 5;
      hits.push([score, d]);
    });
    hits.sort(function (a, b) { return b[0] - a[0]; });
    return { words: words, hits: hits.map(function (h) { return h[1]; }) };
  }

  // Append text with matches marked, leaving \( math \) whole for MathJax.
  function append(parent, text, words) {
    var re = new RegExp('(' + words.slice().sort(function (a, b) { return b.length - a.length; })
      .map(function (w) { return w.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'); }).join('|') + ')', 'ig');
    text.split(/(\\\([\s\S]*?\\\)|\\\[[\s\S]*?\\\])/).forEach(function (part, i) {
      if (i % 2) return parent.append('\\(' + part.slice(2, -2) + '\\)');
      part.split(re).forEach(function (s, j) { if (s) parent.append(j % 2 ? el('mark', '', s) : s); });
    });
  }
  function snippet(d, words) {
    // Start at the match whose next 140 characters contain the most words.
    var at = -1, best = 0;
    words.forEach(function (w) {
      for (var i = d.lx.indexOf(w), k = 0; i >= 0 && k < 50; i = d.lx.indexOf(w, i + 1), k++) {
        var near = d.lx.substr(i, 140);
        var n = words.filter(function (v) { return near.indexOf(v) >= 0; }).length;
        if (n > best) { best = n; at = i; }
      }
    });
    var from = Math.max(0, at - 60), to = from + 200, m;
    if (from) from = d.text.indexOf(' ', from) + 1 || from;
    to = to < d.text.length ? Math.max(d.text.lastIndexOf(' ', to), at + 1) : d.text.length;
    var re = /\\\([\s\S]*?\\\)|\\\[[\s\S]*?\\\]/g;
    while ((m = re.exec(d.text)) && m.index < to) {
      var end = m.index + m[0].length;
      if (m.index < from && end > from) from = m.index;
      if (end > to) to = m[0].length > 250 ? m.index : end;
    }
    return (from ? '\u2026 ' : '') + d.text.slice(from, to) + (to < d.text.length ? ' \u2026' : '');
  }

  function render() {
    var q = input.value.trim(), mj = window.MathJax;
    if (mj && mj.typesetClear) mj.typesetClear([results]);
    results.replaceChildren();
    if (q.length < 2) { status.textContent = 'Type at least two letters.'; return; }
    if (!index) { status.textContent = 'Loading notes\u2026'; return; }
    var r = find(q);
    status.textContent = !r.hits.length ? 'No matches.' :
      r.hits.length > MAX ? 'Top ' + MAX + ' of ' + r.hits.length + ' matches' :
      r.hits.length + (r.hits.length === 1 ? ' match' : ' matches');
    r.hits.slice(0, MAX).forEach(function (d) {
      var li = el('li'), a = el('a'), head = el('span', 'search-head'), text = el('span', 'search-text');
      a.href = d.url;
      append(head, d.head || d.title, r.words);
      a.append(head);
      if (d.head) a.append(el('span', 'search-page', d.title));
      append(text, snippet(d, r.words), r.words);
      a.append(text);
      li.append(a);
      results.append(li);
    });
    if (mj && mj.typesetPromise) mj.typesetPromise([results]).catch(function () {});
  }

  function build() {
    dialog = el('dialog', 'search');
    dialog.setAttribute('aria-label', 'Search notes');
    var bar = el('div', 'search-bar'), close = el('button', 'search-close', '\u2715');
    input = el('input');
    input.type = 'search';
    input.placeholder = 'Search all notes\u2026';
    input.setAttribute('aria-label', 'Search all notes');
    input.autocomplete = 'off';
    close.type = 'button';
    close.setAttribute('aria-label', 'Close search');
    status = el('p', 'search-status');
    status.setAttribute('role', 'status');
    results = el('ol', 'search-results');
    bar.append(input, close);
    dialog.append(bar, status, results);
    document.body.append(dialog);

    close.addEventListener('click', function () { dialog.close(); });
    input.addEventListener('input', function () { clearTimeout(timer); timer = setTimeout(render, 120); });
    dialog.addEventListener('click', function (e) {
      if (e.target === dialog || e.target.closest('.search-results a')) dialog.close();
    });
    dialog.addEventListener('keydown', function (e) {
      var links = Array.prototype.slice.call(results.querySelectorAll('a')), i = links.indexOf(document.activeElement);
      if (e.key === 'Escape') { e.preventDefault(); dialog.close(); return; }
      if (e.key === 'Enter' && document.activeElement === input) {
        e.preventDefault();
        clearTimeout(timer);
        render();
        var top = results.querySelector('a');
        if (top) top.click();
        return;
      }
      if (e.key !== 'ArrowDown' && e.key !== 'ArrowUp') return;
      e.preventDefault();
      i += e.key === 'ArrowDown' ? 1 : -1;
      if (i < 0) input.focus(); else if (links[i]) links[i].focus();
    });
  }

  function open() {
    if (!dialog) build();
    if (dialog.open) return;
    dialog.showModal();
    input.focus();
    input.select();
    render();
    load().then(render, function () { status.textContent = 'Search could not load. Check your connection and reopen it.'; });
  }

  document.addEventListener('keydown', function (e) {
    var t = e.target, typing = /^(INPUT|TEXTAREA|SELECT)$/.test(t.tagName) || t.isContentEditable;
    if ((e.key === '/' && !typing && !e.ctrlKey && !e.metaKey && !e.altKey) ||
        (e.key.toLowerCase() === 'k' && (e.ctrlKey || e.metaKey))) { e.preventDefault(); open(); }
  });
  // Any element with data-open-search (homepage, 404) opens the same dialog.
  document.querySelectorAll('[data-open-search]').forEach(function (b) { b.addEventListener('click', open); });

  var button = el('button', 'search-toggle');
  button.type = 'button';
  button.title = 'Search notes (press /)';
  button.setAttribute('aria-label', 'Search notes');
  button.innerHTML = '<svg viewBox="0 0 24 24" width="20" height="20" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" aria-hidden="true"><circle cx="10.5" cy="10.5" r="6.5"/><path d="M15.5 15.5L21 21"/></svg>';
  button.addEventListener('click', open);
  document.body.append(button);
})();
