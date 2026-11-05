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

- `index.html`: homepage and inline system illustration.
- `_data/projects.json`: all 12 projects; the first three are featured.
- `_posts/`: Markdown essays. The latest four appear automatically on the homepage.
- `_layouts/`: shared shell, writing archive, and article layout.
- `assets/css/styles.css`: responsive design, with no external CSS or font dependencies.
- `controller.js`: optional enhancement for the native projects disclosure.

Existing blog URLs are retained. The homepage, archive, and posts share navigation and footer styling. Reduced-motion preferences and keyboard navigation are supported.

## Build

```sh
bundle exec jekyll build
```

Output is generated in the ignored `_site/` directory. Preview changes locally before pushing to the GitHub Pages publishing branch.

Live site: https://zxzhou.github.io/ · [LinkedIn](https://www.linkedin.com/in/zxzhou/)
