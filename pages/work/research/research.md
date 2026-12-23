---
layout: page
title: Research
permalink: /work_files/research.html
prevLink: /work
---
<h2>Deep Learning</h2>
<div class="cards">
{% assign ids = "archits,concepts,theory,nlp,cv,practical" | split: "," %}{% for id in ids %}{% assign s = site.data.notes | where: "id", id | first %}
<a class="card card-link" href="{{ s.url }}"><strong>{{ s.title }}</strong><span>{{ s.about }}</span><em>{{ s.notes | size }} note{% if s.notes.size != 1 %}s{% endif %}</em></a>
{% endfor %}</div>
<h2>Machine Learning and Math</h2>
<div class="cards">
{% assign ids = "ml,classical_nlp,stats,math,opt" | split: "," %}{% for id in ids %}{% assign s = site.data.notes | where: "id", id | first %}
<a class="card card-link" href="{{ s.url }}"><strong>{{ s.title }}</strong><span>{{ s.about }}</span><em>{{ s.notes | size }} note{% if s.notes.size != 1 %}s{% endif %}</em></a>
{% endfor %}</div>
