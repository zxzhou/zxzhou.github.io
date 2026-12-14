# Dave Zhou — Portfolio

Personal homepage and writing archive, built with Jekyll for GitHub Pages.

## Local preview

```sh
export PATH="/opt/homebrew/opt/ruby@3.3/bin:$PATH"
bundle install # only when dependencies are missing
bundle exec jekyll serve --host 127.0.0.1 --port 4000
```

Open http://127.0.0.1:4000. Jekyll rebuilds on file changes; refresh the browser to see updates. The homepage uses Liquid templates and needs Jekyll, including for local previews.

## Content and design

- `index.html`: personal introduction, latest weekly read, essays and projects.
- `_data/weekly.json` stores the public reading notes. The homepage shows the newest entry, and `weekly.html` groups the complete archive by month.
- `_data/projects.json`: all 12 projects; the first three are featured.
- `_posts/`: Markdown essays. The latest four appear automatically on the homepage.
- `_layouts/`: shared shell, writing archive, and article layout.
- `assets/css/styles.css`: responsive design, with no external CSS or font dependencies.
- `controller.js`: optional enhancement for the native projects disclosure.

Existing blog URLs are retained. The homepage, archive, and posts share navigation and footer styling. Reduced-motion preferences and keyboard navigation are supported.

## Adding a weekly read

Choose one engineering article from the week and verify its original URL. Add one object to `_data/weekly.json` with the Sunday date in `week` (YYYY-MM-DD), a unique HTTPS `url`, `source`, `title`, `summary` and `why`. The date identifies the reading week. Write `summary` as an array of three plain-text paragraphs. Aim for roughly 130–170 words in all. Explain the problem with an example, walk through the design and discuss results or trade-offs. Attribute measurements and preserve their scope. Use `why` for a separate engineering judgment. Include only public copy. The shared template supplies the question heading and link. Check both the home page and `/weekly/#week-YYYY-MM-DD` after building.

## Build

```sh
bundle exec jekyll build
```

Output is generated in the ignored `_site/` directory. Preview changes locally before pushing to the GitHub Pages publishing branch.

Live site: https://zxzhou.github.io/ · [LinkedIn](https://www.linkedin.com/in/zxzhou/)
