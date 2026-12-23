---
layout: page
title: My Work Space
permalink: /work
---
<p class="message">All the topics I have written notes about.</p>
<div class="cards">
{% assign ids = "archits,concepts,theory,ml,cv,nlp,classical_nlp,practical,stats,math,opt,security,databases,web,cs,courses" | split: "," %}{% for id in ids %}{% assign s = site.data.notes | where: "id", id | first %}
<a class="card card-link" href="{{ s.url }}"><strong>{{ s.title }}</strong><span>{{ s.about }}</span><em>{{ s.notes | size }} note{% if s.notes.size != 1 %}s{% endif %}</em></a>
{% endfor %}</div>
