// Builds the table of contents on every note from its real headings:
//   sections = h1/h2 with an id;  items = h3s and "bodyContents" entries.
// It replaces the contents of a handwritten .TOC box, or adds a box when a
// note has none. Loaded at the end of the page, before MathJax runs.
(function () {
  var main = document.querySelector('.main-content');
  if (!main) return;

  // Notes copied from one another repeat ids, so links always hit the first.
  // Give repeats a unique id. js/search.js applies the same rule.
  var seen = {};
  var marks = Array.prototype.filter.call(
    main.querySelectorAll('h1[id], h2[id], h3[id], [id^="bodyContents"]'),
    function (el) {
      var n = seen[el.id] = (seen[el.id] || 0) + 1;
      if (n > 1) el.id += '--' + n;
      var nested = el.parentElement.closest('h1[id], h2[id], h3[id]');
      return !nested && !el.closest('.TOC') && el.textContent.trim();
    });
  if (location.hash.indexOf('--') > 0) {
    var target = document.getElementById(decodeURIComponent(location.hash.slice(1)));
    if (target) addEventListener('load', function () { target.scrollIntoView(); });
  }

  var box = main.querySelector('.TOC');
  if (!marks.length || (!box && marks.length < 3)) return;

  function entry(el) {
    var li = document.createElement('li');
    var a = document.createElement('a');
    a.href = '#' + encodeURIComponent(el.id);
    var copy = el.cloneNode(true);
    copy.querySelectorAll('[id]').forEach(function (x) { x.removeAttribute('id'); });
    copy.querySelectorAll('a').forEach(function (x) { x.replaceWith.apply(x, x.childNodes); });
    copy.querySelectorAll('br, img, button').forEach(function (x) { x.replaceWith(' '); });
    a.append.apply(a, copy.childNodes);
    var last = a.lastChild;
    if (last && last.nodeType === 3) last.data = last.data.replace(/\s*:\s*$/, '');
    li.appendChild(a);
    return li;
  }

  var list = document.createElement('ul');
  var section = null, items = null;
  marks.forEach(function (el) {
    var li = entry(el);
    if (/^H[12]$/.test(el.tagName)) {
      list.appendChild(section = li);
      items = null;
    } else if (section) {
      if (!items) section.appendChild(items = document.createElement('ol'));
      items.appendChild(li);
    } else {
      list.appendChild(li);
    }
  });

  if (!box) {
    box = document.createElement('div');
    box.className = 'TOC';
    main.prepend(box);
  }
  var title = document.createElement('h1');
  title.id = 'table-of-contents';
  title.textContent = 'Table of Contents';
  box.replaceChildren(title, list);
})();
