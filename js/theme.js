// Light/dark toggle. The theme itself is set early in _includes/head.html so
// pages don't flash. Follows the system setting until the reader picks one.
(function () {
  var root = document.documentElement;
  var system = window.matchMedia('(prefers-color-scheme: dark)');
  var button = document.createElement('button');
  button.type = 'button';
  button.className = 'theme-toggle';

  function saved() {
    try { return localStorage.getItem('theme'); } catch (e) { return null; }
  }
  function apply(theme) {
    var dark = theme === 'dark';
    root.setAttribute('data-theme', theme);
    button.textContent = dark ? '\u2600\uFE0E' : '\u263E\uFE0E';
    button.setAttribute('aria-label', dark ? 'Switch to light mode' : 'Switch to dark mode');
    button.title = button.getAttribute('aria-label');
  }

  button.addEventListener('click', function () {
    var theme = root.getAttribute('data-theme') === 'dark' ? 'light' : 'dark';
    try { localStorage.setItem('theme', theme); } catch (e) {}
    apply(theme);
  });
  system.addEventListener('change', function (e) {
    if (!saved()) apply(e.matches ? 'dark' : 'light');
  });

  apply(root.getAttribute('data-theme') || 'light');
  document.body.appendChild(button);
})();
