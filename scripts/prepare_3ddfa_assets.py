#!/usr/bin/env python3
"""Build compact browser decoder data from an official 3DDFA_V2 checkout."""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np


def load_pickle(path: Path):
    with path.open("rb") as source:
        return pickle.load(source, encoding="latin1")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path, help="3DDFA_V2 repository root")
    parser.add_argument("output", type=Path, help="Output binary path")
    args = parser.parse_args()

    config = args.source / "configs"
    bfm = load_pickle(config / "bfm_noneck_v3.pkl")
    normalization = load_pickle(config / "param_mean_std_62d_120x120.pkl")
    keypoints = np.asarray(bfm["keypoints"], dtype=np.int64)
    arrays = (
        normalization["mean"],
        normalization["std"],
        bfm["u"][keypoints],
        bfm["w_shp"][keypoints, :40],
        bfm["w_exp"][keypoints, :10],
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("wb") as destination:
        for array in arrays:
            np.asarray(array, dtype="<f4").reshape(-1).tofile(destination)


if __name__ == "__main__":
    main()
