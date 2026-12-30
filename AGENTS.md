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

**One exception: `al-diag-seg` fits.** If the user asks for it, you may start its own fits
(`alseg-fit` / `run_pipeline.py`, or one in hong-data's AL Segmentation tab) with Sam's flies in the
training or held-out set. The program may read their files, but you may not:

- What a fit writes is fine to use, also for Sam's flies: scores, predicted ROIs, and the saved
  model, including the responses to diagnostic odors in it.
- Don't open, view, plot or summarize the files it reads (movies, dF/F images, drawn ROIs), and
  don't change it, or write other code, to show you what is in them. Debug on other people's flies.

(From https://github.com/ejhonglab/llm-policies)
