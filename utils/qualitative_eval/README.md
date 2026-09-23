# Qualitative evaluation helper

Local tool for the structured visual rating of radiomic maps
(HU vs one feature at a time). It is not part of the experiment pipeline.

## Layout

* `qualitative_eval.py` — Flask app (form + PDF boards)
* `qualitative_eval.html` — UI
* `qualitative_eval_data.py` — case list and paths
* `make_pairwise_boards.py` — pre-generates HU + one-feature PDFs
* `boards/` — generated pairwise boards (gitignored)
* `results.csv` / `state.json` — rating output (gitignored)

## Environments

**Rating app** (this folder):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python .\qualitative_eval.py
```

The app opens `http://127.0.0.1:5000`. Answers are saved to `results.csv`
(UTF-8, `;`) for Excel.

**Board generation** uses the repository experiment environment
(Matplotlib / SimpleITK from `visual_eval.py`):

```powershell
..\..\.venv\Scripts\python.exe .\make_pairwise_boards.py --kernel 3
```

NIfTI inputs are read from `final/output` and `final/input/manual`.
The four-panel boards in `final/output/visual_eval` are not modified.
