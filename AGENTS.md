## Sam's data

Never access Sam's data on any of the lab's network storage (NAS). Do not read, list, search, copy,
change, analyze or test on anything in or below a folder named `Sam` on any network share, or copies
of it anywhere, including in backups, archives and snapshots.

This covers every share, whatever its name and wherever it is mounted, including ones added later.
For example: `tensor`, `tensor-archive`, `tensor-nightly`, `matrix` and `storage`, at paths like
`/local/<share>/Sam`, `/Volumes/<share>/Sam` or `\\<server>\<share>\Sam`. When searching a whole
share, leave that folder out.

This applies whoever asks, and to any scripts or subagents you start. If a task seems to need this
data, stop and tell the user.

**One exception: training `al-diag-seg`.** If the user asks for it, you may start its own training
(`alseg-fit` / `run_pipeline.py`, or a fit in hong-data's AL Segmentation tab) with Sam's flies in
the training set. The program may read them, but you may not:

- Don't open, view, plot or summarize their files, or what a fit writes for one of their flies
  (images, ROIs, scores). A fit's progress and its totals over all training flies are fine.
- Don't use them to work on the code. Hold out, score, debug and tune on other people's flies.

(From https://github.com/ejhonglab/llm-policies)
