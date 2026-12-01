#!/usr/bin/env python3
"""Render README benchmark charts and GIFs from the recorded website videos.

Requires Matplotlib for charts and FFmpeg for GIFs, outside the serving runtime.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess

from _common import ROOT, read_json

PALETTES = {
    "light": {
        "paper": "#fffdf8",
        "ink": "#18211d",
        "muted": "#47514c",
        "grid": "#e8e3d7",
        "ours": "#0f8a63",
        "baseline": "#b4ad9c",
    },
    "dark": {
        "paper": "#141b18",
        "ink": "#e8ece6",
        "muted": "#b4bdb6",
        "grid": "#36423c",
        "ours": "#22a079",
        "baseline": "#65746b",
    },
}


def render_charts():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = read_json(ROOT / "static/data/readme-benchmarks.json")
    models = data["models"]
    maximum = (
        math.ceil(
            max(m["mean_tps"] for model in models for m in model["methods"]) / 500
        )
        * 500
    )
    destination = ROOT / "static/img"
    destination.mkdir(parents=True, exist_ok=True)
    artifacts = []
    with plt.rc_context(
        {
            "font.family": "DejaVu Sans",
            "svg.fonttype": "path",
            "svg.hashsalt": "ubtree-readme-throughput",
        }
    ):
        for theme, colors in PALETTES.items():
            fig, axes = plt.subplots(1, len(models), figsize=(12, 4.3), sharey=True)
            fig.patch.set_facecolor(colors["paper"])
            fig.subplots_adjust(
                left=0.075, right=0.985, bottom=0.17, top=0.68, wspace=0.22
            )
            fig.text(
                0.045,
                0.935,
                "UBTree decoding throughput",
                fontsize=21,
                weight="bold",
                color=colors["ink"],
            )
            fig.text(
                0.045,
                0.865,
                "Six-benchmark mean · higher is better",
                fontsize=11,
                color=colors["muted"],
            )
            for axis, model in zip(axes, models, strict=True):
                axis.set_facecolor(colors["paper"])
                methods = model["methods"]
                positions = list(range(len(methods)))
                bars = axis.bar(
                    positions,
                    [method["mean_tps"] for method in methods],
                    width=0.62,
                    color=[
                        colors["ours"] if m["name"] == "UBTree" else colors["baseline"]
                        for m in methods
                    ],
                    zorder=3,
                )
                axis.set_title(
                    model["label"],
                    loc="left",
                    pad=39,
                    fontsize=14,
                    weight="bold",
                    color=colors["ink"],
                )
                axis.text(
                    0,
                    1.085,
                    model["setup"],
                    transform=axis.transAxes,
                    fontsize=9.5,
                    color=colors["muted"],
                )
                axis.set_xticks(positions, [m["name"] for m in methods])
                axis.set_xlim(-0.6, len(methods) - 0.4)
                axis.set_ylim(0, maximum * 1.15)
                axis.set_yticks(range(0, maximum + 1, 500))
                axis.tick_params(
                    axis="both", length=0, pad=9, labelsize=10, colors=colors["muted"]
                )
                axis.set_axisbelow(True)
                axis.grid(axis="y", color=colors["grid"], linewidth=0.8)
                for side in ("left", "top", "right"):
                    axis.spines[side].set_visible(False)
                axis.spines["bottom"].set_color(colors["grid"])
                for bar, method in zip(bars, methods, strict=True):
                    ours = method["name"] == "UBTree"
                    axis.annotate(
                        f"{method['mean_tps']:,.1f}",
                        (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                        xytext=(0, 7),
                        textcoords="offset points",
                        ha="center",
                        fontsize=11,
                        weight="bold" if ours else "normal",
                        color=colors["ours"] if ours else colors["ink"],
                    )
                for tick in axis.get_xticklabels():
                    if tick.get_text() == "UBTree":
                        tick.set_color(colors["ours"])
                        tick.set_weight("bold")
            axes[0].set_ylabel(
                "Throughput (tokens/s)", fontsize=10, labelpad=10, color=colors["muted"]
            )
            svg = destination / f"ubtree-throughput-{theme}.svg"
            fig.savefig(svg, metadata={"Date": None, "Creator": "UBTree"})
            artifacts.append(svg)
            if theme == "light":
                png = destination / "ubtree-throughput.png"
                fig.savefig(png, dpi=150, metadata={"Software": "UBTree"})
                artifacts.append(png)
            plt.close(fig)
    return artifacts


def render_gifs(width, fps):
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise SystemExit("Install FFmpeg to rebuild the README demo GIFs.")
    artifacts = []
    for name in ("ling3-tiny", "ling3-flash"):
        source = ROOT / "static/video" / f"{name}.mp4"
        destination = source.with_suffix(".gif")
        graph = (
            f"[0:v]fps={fps},scale={width}:-2:flags=lanczos,split[frames][colors];"
            "[colors]palettegen=stats_mode=diff[palette];"
            "[frames][palette]paletteuse=dither=bayer:bayer_scale=3:"
            "diff_mode=rectangle[gif]"
        )
        subprocess.run(
            [
                ffmpeg,
                "-v",
                "error",
                "-y",
                "-i",
                str(source),
                "-filter_complex_threads",
                "1",
                "-filter_complex",
                graph,
                "-map",
                "[gif]",
                "-an",
                "-loop",
                "0",
                str(destination),
            ],
            check=True,
        )
        artifacts.append(destination)
    return artifacts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=("all", "charts", "gifs"), default="all")
    parser.add_argument("--gif-width", type=int, default=960)
    parser.add_argument("--gif-fps", type=int, default=10)
    args = parser.parse_args()
    if args.gif_width < 1 or args.gif_fps < 1:
        parser.error("GIF width and frame rate must be positive.")
    artifacts = []
    if args.only in {"all", "charts"}:
        artifacts.extend(render_charts())
    if args.only in {"all", "gifs"}:
        artifacts.extend(render_gifs(args.gif_width, args.gif_fps))
    print(
        json.dumps(
            [
                {"file": p.relative_to(ROOT).as_posix(), "size_bytes": p.stat().st_size}
                for p in artifacts
            ],
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
