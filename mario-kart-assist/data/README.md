# Data organization

Keep large files in the team's shared storage. Copy or synchronize them into `data/raw/` locally before training. Do not commit recordings, ROMs, firmware, screenshots or checkpoints to Git.

Each recording session must have a unique ID, such as `amine_mariocircuit1_001`. Store its screenshots and its CSV manifest together. Subfolders in `data/raw/` are supported.

```text
data/raw/
  amine_mariocircuit1_001/
    amine_mariocircuit1_001_manifest.csv
    amine_mariocircuit1_001_frame_00000006.png
    amine_mariocircuit1_001_frame_00000012.png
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

Recordings used to test the physical iPhone camera setup must have different session IDs and should be kept apart from baseline training data.


Use `python -m kart_assist inspect --data data/raw --check-images` before training to detect unreadable images and review byte-identical files shared by sessions. Paths must remain inside each manifest folder (no absolute paths or `..` components).

Keep final test recordings outside `data/raw` when training on that directory, for example in `data/test-emulator` and `data/test-camera`. The test directories use the same manifest schema. Evaluation checks session IDs against both training and validation IDs stored in new checkpoints. Preserve IDs when moving recordings; renaming a race does not make it an independent test session.
