# Local preview that matches what GitHub Pages builds.
#
#   bundle install
#   bundle exec jekyll serve --livereload
#
# GitHub Pages builds this site with the `github-pages` gem, which pins Jekyll,
# kramdown and every allowed plugin. Keep this file to that one gem so local
# builds use exactly the same versions. To pick up a new Pages release, run
# `bundle update github-pages`.
source "https://rubygems.org"

gem "github-pages", group: :jekyll_plugins

# Ruby 3 no longer bundles webrick, which `jekyll serve` needs.
gem "webrick", "~> 1.8"

# Windows has no zoneinfo files of its own.
gem "tzinfo-data", platforms: [:windows, :jruby]
