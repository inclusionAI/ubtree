# Website

The project page uses static HTML, CSS, and JavaScript. No frontend package
installation is required. Build and preview it from the project directory:

```bash
python scripts/build_site.py dist/site
python -m http.server 8000 --directory dist/site
```

Open `http://localhost:8000`. The builder requires a new output directory;
choose another path such as `dist/site-preview` for a subsequent build.

`configs/site-files.json` lists the page and its CSS, JavaScript, images,
videos, and paper. The builder checks local HTML references and copies the
listed assets. It rejects symlink sources and unexpected output files.

The `Deploy website` workflow uploads `dist/site` and deploys it through the
`github-pages` environment. Set the repository's Pages source to **GitHub
Actions**. The build artifact is retained for one day.

| File or directory | Content |
| --- | --- |
| `index.html` | Page text and model quick-start tabs |
| `static/css/style.css` | Theme and layout |
| `static/js/data.js` | Chart and table values |
| `static/js/main.js` | Tabs, charts, walkthrough, and copy buttons |
| `static/img/` | Figures and logos |
| `static/video/` | Tiny/Flash demonstrations |

The website's Code link points to this repository. Its SGLang link identifies
the selected inference branch. Keep quick-start commands synchronized with
the README and serving profiles.

## README media

The README reuses the website's tree mark, green U/B wordmark, Inclusion AI
logo, and method figure. The light/dark wordmarks are
`static/img/ubtree-logo-light.svg` and `static/img/ubtree-logo-dark.svg`.

The README's Tiny/Flash GIFs are converted from the website videos. Clicking
one opens its MP4. They replay single-prompt demonstrations; the on-screen
timers show generation time. The conversions preserve playback timing at
960-pixel width and 10 frames per second.

Optional benchmark chart assets are also available in `static/img/`. Their
model-card sources and aggregation details are in
`static/data/readme-benchmarks.json`. They are separate from the README's
benchmark tables and are not currently embedded.

To regenerate the media, install FFmpeg and the optional Matplotlib
dependency, then run:

```bash
python -m pip install matplotlib
python scripts/render_readme_media.py
```

Use `--only charts` or `--only gifs` to rebuild one group. GIF resolution and
frame sampling can be set with `--gif-width` and `--gif-fps`.
