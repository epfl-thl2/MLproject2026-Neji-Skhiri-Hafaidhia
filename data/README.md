# Data organization

Recordings are large and are not part of this repository: keep them in your own storage and copy them into `data/raw/` before training. Do not commit recordings, ROMs, firmware, screenshots or checkpoints to Git.

Each recording session must have a unique ID, such as `player1_mariocircuit1_001`. Store its screenshots and its CSV manifest together. Subfolders in `data/raw/` are supported.

```text
data/raw/
  player1_mariocircuit1_001/
    player1_mariocircuit1_001_manifest.csv
    player1_mariocircuit1_001_frame_00000006.png
    player1_mariocircuit1_001_frame_00000012.png
```

Required CSV columns:

| Column | Meaning |
|---|---|
| `session_id` | One unique ID per recorded race |
| `frame_index` | Frame number within the recording or export |
| `frame_path` | Screenshot path relative to the CSV file |
| `steering` | `left`, `right` or `straight` |

Optional columns include `pressed_buttons`, which is a pipe-delimited list of the observed controller buttons.

The baseline uses the controller's steering input as its target. `straight` means neither direction is held. Simultaneous left and right inputs are ambiguous and are excluded by the export script. The recording session is the unit of the train/validation split.

Use `python -m kart_assist inspect --data data/raw --check-images` before training to detect unreadable images and review byte-identical files shared by sessions. Paths must remain inside each manifest folder (no absolute paths or `..` components).

Test races are marked in `data/splits.csv` and never used for training or model selection. Races kept in a separate folder (same manifest format) can also be scored with `python -m kart_assist evaluate --data <folder>`. Evaluation checks session IDs against both training and validation IDs stored in new checkpoints. Preserve IDs when moving recordings; renaming a race does not make it an independent test session.
