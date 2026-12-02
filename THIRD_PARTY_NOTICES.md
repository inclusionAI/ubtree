# Third-party notices

| Material | Source / location | License |
| --- | --- | --- |
| UBTree integration and original draft components | Root LICENSE; inference UBTree component license | MIT, The DeepSpec Authors |
| SpecForge training snapshot | training/LICENSE | MIT, sgl-project |
| SGLang inference snapshot | inference/sglang/LICENSE | Apache-2.0, SGLang Team |
| Additional vendored SGLang dependencies and assets | Original notices retained in inference/sglang/ | Their original licenses |
| Ling3 UBTree draft weights | Linked HF model cards | MIT |
| Qwen3.8 UBTree draft weights | [HF model card](https://huggingface.co/inclusionAI/Qwen3.8-27B-UBTree); models/qwen38-27b/LICENSE | MIT |
| Qwen3.8 target | Separate model distribution; reference license in models/qwen38-27b/licenses/ | Apache-2.0 |
| Paper pipeline figure | Liang et al., Figure 2, arXiv:2609.39972v1 | CC BY 4.0 |

The root MIT license applies to the release integration; it does not replace
the licenses of vendored source, target models, or assets.
Source snapshots preserve their original copyright and license files.

The pipeline figures in the model cards and project README are reused from
[Figure 2](https://arxiv.org/html/2609.39972v1#S2.F2) under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The existing project website and paper assets retain their original provenance.
The README wordmarks reuse the website's UBTree tree mark and colors;
the Inclusion AI logo is the existing website asset.

The optional throughput charts redraw the published model-card results; source
model cards are linked in `static/data/readme-benchmarks.json`. Its demo GIFs
are converted from the existing Tiny/Flash website videos in `static/video/`.
