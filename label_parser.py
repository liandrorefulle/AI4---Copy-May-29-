"""
label_parser.py

Parses DMD OpenLABEL/VCD JSON annotation files (face_setup_n_labels.json)
and fills the `class` column of landmarks_setup_n.csv with per-frame labels.

Classes (per README):
    alert | drowsy | microsleep

Priority when multiple annotations overlap on the same frame:
    microsleep > drowsy > alert

Expected project layout (paths resolved relative to this script):

    Machine Project 4/
    ├── Video Dataset/
    │   └── setup_n/
    │       ├── face_setup_n.mp4
    │       └── face_setup_n_labels.json
    ├── CSV Dataset/
    │   └── landmarks_setup_n.csv        <-- 'class' column gets patched in place
    └── Notebooks/
        └── label_parser.py              <-- you are here

Usage (from the Notebooks/ folder):
    python label_parser.py

Dependencies:
    pip install pandas
"""

import json
from pathlib import Path
import pandas as pd



REPO_ROOT      = Path(__file__).resolve().parent
PROJECT_ROOT   = REPO_ROOT.parent
VIDEO_DATASET  = PROJECT_ROOT / "Video Dataset"
CSV_DATASET    = PROJECT_ROOT / "CSV Dataset"

ACTION_TO_LABEL = {
    "eyes_state/open":              "alert",
    "eyes_state/opening":           "alert",
    "eyes_state/close":             "drowsy",
    "eyes_state/closing":           "drowsy",
    "yawning/Yawning with hand":    "drowsy",
    "yawning/Yawning without hand": "drowsy",
    "microsleep":                   "microsleep",
}

LABEL_PRIORITY = {
    "alert":      0,
    "drowsy":     1,
    "microsleep": 2,
}

DEFAULT_LABEL = "alert"

SETUPS = [1, 2, 3, 4, 5]



def build_frame_labels(json_path: Path, num_frames: int) -> list[str]:
    """
    Read the JSON's action catalog and produce a label for every frame from
    0 to num_frames-1, applying priority rules on overlap.
    """
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    actions = data["openlabel"].get("actions", {})

    labels           = [DEFAULT_LABEL] * num_frames
    current_priority = [LABEL_PRIORITY[DEFAULT_LABEL]] * num_frames

    unmapped_types: set[str] = set()

    for _action_id, action_def in actions.items():
        atype = action_def.get("type", "")

        if atype not in ACTION_TO_LABEL:
            unmapped_types.add(atype)
            continue

        mapped_label    = ACTION_TO_LABEL[atype]
        mapped_priority = LABEL_PRIORITY[mapped_label]

        for interval in action_def.get("frame_intervals", []):
            start = max(interval["frame_start"], 0)
            end   = min(interval["frame_end"], num_frames - 1)
            for frame in range(start, end + 1):
                if mapped_priority > current_priority[frame]:
                    labels[frame]           = mapped_label
                    current_priority[frame] = mapped_priority

    if unmapped_types:
        print(f"  [info] ignored (not in mapping): {sorted(unmapped_types)}")

    return labels


def process_setup(setup_n: int) -> None:
    """Patch the `class` column of one setup's landmarks CSV in place."""
    csv_path  = CSV_DATASET / f"landmarks_setup_{setup_n}.csv"
    json_path = VIDEO_DATASET / f"setup_{setup_n}" / f"face_setup_{setup_n}_labels.json"

    if not csv_path.exists():
        print(f"[skip] setup_{setup_n}: CSV not found at {csv_path}")
        return
    if not json_path.exists():
        print(f"[skip] setup_{setup_n}: JSON not found at {json_path}")
        return

    print(f"[run]  setup_{setup_n}")
    df = pd.read_csv(csv_path)

    if "class" not in df.columns:
        print(f"  [warn] no 'class' column in {csv_path.name}; skipping")
        return

    num_frames = len(df)
    labels     = build_frame_labels(json_path, num_frames)

    df["class"] = labels

    counts = df["class"].value_counts().to_dict()
    print(f"  frames: {num_frames}, label counts: {counts}")

    df.to_csv(csv_path, index=False)
    print(f"  [ok] wrote {csv_path.name}")


def main() -> None:
    print(f"Video dataset: {VIDEO_DATASET}")
    print(f"CSV dataset:   {CSV_DATASET}\n")

    for n in SETUPS:
        process_setup(n)


if __name__ == "__main__":
    main()