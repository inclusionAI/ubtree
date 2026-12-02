# Website

The existing project page is plain HTML/CSS/JavaScript and requires no build
step. GitHub Pages publishes a generated directory with an explicit file
allowlist in `configs/site-files.json`.

Preview locally from the project directory:

```bash
python scripts/build_site.py dist/site
python3 -m http.server 8000 --directory dist/site
```

Open `http://localhost:8000`.

The builder copies only the listed page, JavaScript, CSS, images, videos, and
paper. It checks local page references, rejects symlinks and unexpected output
files, and scans the selected inputs and generated output for private content.
Existing output directories are preserved; choose a fresh directory to rebuild.
Code, training examples, model metadata, and source manifests are accessed
through GitHub links.

The `Publish website` workflow uploads only `dist/site` and deploys it through
the `github-pages` environment. The repository's Pages source must be set to
**GitHub Actions**. The new Pages artifact expires after one day.

| File or directory | Content |
| --- | --- |
| `index.html` | Page text and three model quick-start tabs |
| `static/css/style.css` | Theme and layout |
| `static/js/data.js` | Recorded chart and table values |
| `static/js/main.js` | Tabs, charts, walkthrough, and copy buttons |
| `static/img/` | Paper figures, project logos, and README benchmark charts |
| `static/video/` | Original Tiny/Flash MP4s and README GIF versions |
| `static/data/readme-benchmarks.json` | README chart values and model-card source links |

The README reuses the website's tree mark, green U/B wordmark, Inclusion AI
logo, and method figure. Its standalone wordmarks are
`static/img/ubtree-logo-light.svg` and `static/img/ubtree-logo-dark.svg`.
Keep their shapes and colors aligned with the website when changing branding.
The README selects the light/dark variants with GitHub's supported
[`picture` markup](https://docs.github.com/en/get-started/writing-on-github/getting-started-with-writing-and-formatting-on-github/quickstart-for-writing-on-github#adding-an-image-to-suit-your-visitors).

The Code link points to this repository. The SGLang link points to the
selected unified inference branch. Quick-start commands use the project
launchers; keep them synchronized with the README.

Historical chart values and demonstration media are preserved from the
project page. They are not new measurements of the release integration.
Keep paper results and checkpoint model-card results labeled with their
respective configurations.

## README charts and demos

The README displays the Tiny/Flash demo GIFs. Benchmark chart assets are
retained for future use. The optional three-panel chart uses mean end-to-end
TPS from the released model cards. Source values, model-card links, and
aggregation details are in
`static/data/readme-benchmarks.json`. Tiny/Flash use the published Avg. entries;
Qwen uses the six-dataset average from its recorded TP8 comparison. Each panel
labels its own TP, thinking mode, and UBTree verification budget.

The light/dark SVGs follow the website palette; the PNG is a portable fallback.
The GIFs are complete conversions of the existing website MP4s, using 960-pixel
width, 10 fps, and an optimized palette. Frame sampling preserves the source
playback timeline. These are presentation replays of single prompts; the
displayed timers give generation time. Clicking a README GIF opens its MP4.

To rebuild the checked-in assets, install FFmpeg and the optional Matplotlib
dependency, then run from the project root:

```bash
python -m pip install matplotlib
python scripts/render_readme_media.py
```

Use `--only charts` or `--only gifs` to rebuild one asset group. GIF resolution
and frame sampling can be set with `--gif-width` and `--gif-fps`. These tools
are only needed to regenerate media; serving uses the checked-in assets.
