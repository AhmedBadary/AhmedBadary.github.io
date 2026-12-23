---
layout: default
title: 'Ahmad Badary'
tagline: 'Notes on machine learning, deep learning and mathematics'
---
<p class="home-intro">These are my working notes. Browse by topic below, or search all of them at once.</p>
<p><button type="button" class="home-search" data-open-search>Search the notes</button></p>

<div class="cards cards-notes">
{% for s in site.data.notes %}<section class="card" id="{{ s.id }}">
<h2>{% if s.url %}<a href="{{ s.url }}">{{ s.title }}</a>{% else %}{{ s.title }}{% endif %}</h2>
<ul>
{% for n in s.notes %}<li><a href="{{ n.url }}">{{ n.title }}</a></li>
{% endfor %}</ul>
</section>
{% endfor %}<section class="card" id="resources">
<h2>Outside Resources</h2>
<ul>
<li><a href="https://www.youtube.com/playlist?list=PLLssT5z_DsK-h9vYZkQkYNWcItqhlRJLN">Andrew Ng's Machine Learning Course</a></li>
<li><a href="https://github.com/TSiege/Tech-Interview-Cheat-Sheet">Tech Interview Cheat Sheet</a></li>
<li><a href="https://github.com/afshinea/stanford-cs-229-machine-learning">Super VIP ML Cheat Sheet (Stanford CS 229)</a></li>
</ul>
</section>
</div>
