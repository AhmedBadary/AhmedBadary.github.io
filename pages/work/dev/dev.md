---
layout: page
title: Computer Science
permalink: /work_files/dev.html
prevLink: /work
---
<div class="cards">
{% assign ids = "security,databases,web" | split: "," %}{% for id in ids %}{% assign s = site.data.notes | where: "id", id | first %}
<a class="card card-link" href="{{ s.url }}"><strong>{{ s.title }}</strong><span>{{ s.about }}</span><em>{{ s.notes | size }} note{% if s.notes.size != 1 %}s{% endif %}</em></a>
{% endfor %}</div>

<h2 id="more">Algorithms and Tools</h2>
{% include section.html id="cs" %}
