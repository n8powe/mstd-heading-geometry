#!/usr/bin/env python3
"""
Replot Gu et al. 2010 MSTd tuning widths in the current heading convention.

Input convention in the spreadsheet:
  0 deg = forward

Current convention used by the other figures:
  90 deg = forward, 270 deg = backward, 0 deg = lateral right

The conversion is therefore:
  current_azimuth = (original_preferred_direction + 90) mod 360
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Dict, List, Sequence, Tuple
from zipfile import ZipFile
from xml.etree import ElementTree as ET

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


XLSX_NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}


def sanitize_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_\-]+", "_", str(name).strip()).strip("_") or "dataset"


def column_index(cell_ref: str) -> int:
    letters = "".join(ch for ch in str(cell_ref) if ch.isalpha())
    idx = 0
    for ch in letters.upper():
        idx = idx * 26 + ord(ch) - ord("A") + 1
    return idx - 1


def read_simple_xlsx(path: Path) -> pd.DataFrame:
    """Read the first sheet from a simple xlsx without requiring openpyxl."""
    path = Path(path)
    with ZipFile(path) as zf:
        shared_strings: List[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in root.findall("m:si", XLSX_NS):
                shared_strings.append("".join(t.text or "" for t in si.findall(".//m:t", XLSX_NS)))

        workbook = ET.fromstring(zf.read("xl/workbook.xml"))
        first_sheet = workbook.find(".//m:sheets/m:sheet", XLSX_NS)
        if first_sheet is None:
            raise ValueError(f"{path} does not contain a worksheet")
        sheet_xml = "xl/worksheets/sheet1.xml"
        root = ET.fromstring(zf.read(sheet_xml))

    rows: List[Dict[int, object]] = []
    for row in root.findall(".//m:sheetData/m:row", XLSX_NS):
        values: Dict[int, object] = {}
        for cell in row.findall("m:c", XLSX_NS):
            value_node = cell.find("m:v", XLSX_NS)
            if value_node is None:
                continue
            raw = value_node.text
            if cell.attrib.get("t") == "s":
                value: object = shared_strings[int(raw)]
            else:
                try:
                    value = float(raw)
                except (TypeError, ValueError):
                    value = raw
            values[column_index(cell.attrib.get("r", ""))] = value
        rows.append(values)

    if not rows:
        raise ValueError(f"{path} contains no rows")
    max_col = max(max(row.keys(), default=0) for row in rows)
    header = [str(rows[0].get(i, "")).strip() for i in range(max_col + 1)]
    data = [[row.get(i, np.nan) for i in range(max_col + 1)] for row in rows[1:]]
    df = pd.DataFrame(data, columns=header)
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def find_column(columns: Sequence[str], patterns: Sequence[str]) -> str:
    lower = {str(c).lower().replace(" ", "").replace("_", ""): c for c in columns}
    for pattern in patterns:
        key = pattern.lower().replace(" ", "").replace("_", "")
        for clean, original in lower.items():
            if key in clean:
                return original
    raise ValueError(f"Could not find a column matching {patterns}; columns={list(columns)}")


def load_gu_widths(path: Path) -> pd.DataFrame:
    df = read_simple_xlsx(path)
    pref_col = find_column(df.columns, ["preferred direction", "preferreddirection"])
    filled_col = find_column(df.columns, ["tuningwidth filled", "filled"])
    unfilled_col = find_column(df.columns, ["tuningwidthunfilled", "unfilled"])

    out = pd.DataFrame({
        "preferred_direction_original_deg": df[pref_col],
        "preferred_azimuth_deg": (df[pref_col] + 90.0) % 360.0,
        "width_full_deg": df[filled_col],
        "width_forward_window_deg": df[unfilled_col],
    })
    out = out.dropna(subset=["preferred_direction_original_deg"], how="any")
    return out


def pooled_widths(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, row in df.iterrows():
        if np.isfinite(row["width_full_deg"]):
            rows.append({
                "width_type": "pooled",
                "source_column": "TuningWidth FILLED",
                "preferred_direction_original_deg": row["preferred_direction_original_deg"],
                "preferred_azimuth_deg": row["preferred_azimuth_deg"],
                "width_deg": row["width_full_deg"],
            })
        if np.isfinite(row["width_forward_window_deg"]):
            rows.append({
                "width_type": "pooled",
                "source_column": "TuningWidthUNFILLED",
                "preferred_direction_original_deg": row["preferred_direction_original_deg"],
                "preferred_azimuth_deg": row["preferred_azimuth_deg"],
                "width_deg": row["width_forward_window_deg"],
            })
    return pd.DataFrame(rows)


def circular_running_mean(
    az_deg: np.ndarray,
    values: np.ndarray,
    *,
    step_deg: float,
    window_deg: float,
    min_n: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    az = np.asarray(az_deg, float) % 360.0
    values = np.asarray(values, float)
    ok = np.isfinite(az) & np.isfinite(values)
    az = az[ok]
    values = values[ok]
    centers = np.arange(0.0, 360.0, float(step_deg))
    means = np.full(centers.shape, np.nan, float)
    counts = np.zeros(centers.shape, int)
    half = 0.5 * float(window_deg)
    for i, center in enumerate(centers):
        dist = np.abs(((az - center + 180.0) % 360.0) - 180.0)
        mask = dist <= half
        counts[i] = int(np.sum(mask))
        if counts[i] >= int(min_n):
            means[i] = float(np.nanmean(values[mask]))
    return centers, means, counts


def set_publication_style() -> None:
    plt.rcParams.update({
        "font.size": 15,
        "axes.titlesize": 17,
        "axes.labelsize": 16,
        "axes.linewidth": 2.0,
        "xtick.labelsize": 14,
        "ytick.labelsize": 14,
        "legend.fontsize": 14,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })


def style_axis(ax) -> None:
    ax.tick_params(axis="both", which="major", width=1.8, length=7, pad=4)
    for spine in ax.spines.values():
        spine.set_linewidth(2.0)


def plot_gu_widths(df: pd.DataFrame, out_base: Path, args: argparse.Namespace) -> None:
    pooled = pooled_widths(df)

    set_publication_style()
    fig = plt.figure(figsize=(9.2, 6.6), constrained_layout=False)
    gs = fig.add_gridspec(2, 1, height_ratios=[1.05, 3.6], left=0.11, right=0.96, top=0.82, bottom=0.12, hspace=0.08)
    ax_hist = fig.add_subplot(gs[0, 0])
    ax = fig.add_subplot(gs[1, 0], sharex=ax_hist)

    bins = np.arange(0.0, 360.0 + float(args.hist_bin_deg), float(args.hist_bin_deg))
    point_color = "#3f7ea6"
    line_color = "#0d3b66"

    ax_hist.hist(
        pooled["preferred_azimuth_deg"],
        bins=bins,
        density=True,
        color=point_color,
        alpha=0.45,
        edgecolor="none",
    )
    ax_hist.set_ylabel("PD density")
    ax_hist.tick_params(axis="x", labelbottom=False)
    ax_hist.grid(axis="y", alpha=0.18, linewidth=0.8)
    ax_hist.spines["right"].set_visible(False)
    ax_hist.spines["top"].set_visible(False)
    style_axis(ax_hist)

    ax.scatter(
        pooled["preferred_azimuth_deg"],
        pooled["width_deg"],
        s=24,
        alpha=0.58,
        color=point_color,
        edgecolors="none",
    )

    centers, means, _counts = circular_running_mean(
        pooled["preferred_azimuth_deg"],
        pooled["width_deg"],
        step_deg=float(args.running_step_deg),
        window_deg=float(args.running_window_deg),
        min_n=int(args.running_min_n),
    )
    ax.plot(centers, means, color=line_color, lw=3.2)

    for x, label in [(90.0, "forward"), (270.0, "backward")]:
        ax.axvline(x, color="0.2", lw=1.4, ls="--", alpha=0.45)
        ax_hist.axvline(x, color="0.2", lw=1.2, ls="--", alpha=0.35)
        ax.annotate(
            label,
            xy=(x, 1.0),
            xycoords=("data", "axes fraction"),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=13,
            color="0.25",
        )

    ax.set_xlim(0, 360)
    ax.set_xticks([0, 90, 180, 270, 360])
    ax.set_xlabel("Preferred azimuth (deg)")
    ax.set_ylabel("Tuning width (deg)")
    ax.grid(True, alpha=0.18, linewidth=0.8)
    style_axis(ax)

    handles = [
        Line2D([0], [0], color=line_color, lw=3.2, marker="o", markersize=6, markerfacecolor=point_color,
               markeredgecolor="none", label=f"Pooled widths (n={len(pooled)})"),
    ]
    fig.legend(handles=handles, frameon=False, loc="upper right", bbox_to_anchor=(0.965, 0.91), ncol=1, handlelength=2.2)
    fig.suptitle("Gu et al. 2010 MSTd tuning widths", fontsize=19, fontweight="bold", y=0.985)

    out_base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_base.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(out_base.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(out_base.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)


def save_summary(df: pd.DataFrame, outdir: Path, stem: str) -> None:
    long_df = pooled_widths(df)
    long_df.to_csv(outdir / f"{stem}_long.csv", index=False)

    summary = (
        long_df.groupby("width_type")["width_deg"]
        .agg(n="count", mean="mean", median="median", std="std", min="min", max="max")
        .reset_index()
    )
    summary.to_csv(outdir / f"{stem}_summary.csv", index=False)


def parse_args() -> argparse.Namespace:
    here = Path(__file__).resolve().parent
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, default=here.parent / "Gu_2010_Fig4D.xlsx")
    p.add_argument("--outdir", type=Path, default=here.parent / "final_figures_common_run_20260818" / "publication_quality_recent")
    p.add_argument("--out-stem", type=str, default="gu2010_mstd_tuning_widths")
    p.add_argument("--hist-bin-deg", type=float, default=15.0)
    p.add_argument("--running-step-deg", type=float, default=2.5)
    p.add_argument("--running-window-deg", type=float, default=27.0)
    p.add_argument("--running-min-n", type=int, default=8)
    p.add_argument("--forward-running-min-n", type=int, default=3)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    df = load_gu_widths(args.input)
    stem = sanitize_name(args.out_stem)
    df.to_csv(args.outdir / f"{stem}_converted.csv", index=False)
    plot_gu_widths(df, args.outdir / stem, args)
    save_summary(df, args.outdir, stem)
    print(f"[done] wrote Gu 2010 MSTd width figure and CSVs to {args.outdir.resolve()}")


if __name__ == "__main__":
    main()
