# Local preview: bundle install && bundle exec jekyll serve
# The github-pages gem pins the same Jekyll and plugin versions that
# GitHub Pages uses, so local builds match the live site.
source "https://rubygems.org"

gem "github-pages", group: :jekyll_plugins
gem "webrick", "~> 1.7" # needed by `jekyll serve` on Ruby 3+

# Windows has no zoneinfo files
gem "tzinfo-data", platforms: [:windows, :jruby]
