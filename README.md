# ahmedbadary.github.io

My notes on machine learning, deep learning, mathematics and computer science, published at <https://ahmedbadary.github.io>.

## Layout

| Path | What it holds |
|---|---|
| `content/` | The notes |
| `_data/notes.yml` | The list of notes shown on the homepage and section pages |
| `pages/` | Section pages |
| `main_files/`, `assets/` | Images and other files used by the notes |
| `_layouts/`, `_includes/`, `css/`, `js/` | Theme, search, dark mode and tables of contents |

## Adding a note

1. Create a Markdown file in `content/` with `layout: NotesPage`, `title`, `permalink` and `prevLink`. The [syntax guide](https://ahmedbadary.github.io/work_files/misc/syntax_guide) covers the formatting.
2. Add its title and address to `_data/notes.yml`.

Everything in this repository is public, including its history.

## Running it locally

```
bundle install
bundle exec jekyll serve
```

Then open <http://localhost:8889>.
