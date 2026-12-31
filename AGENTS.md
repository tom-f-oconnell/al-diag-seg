## Sam's data

Never access Sam's data: anything in a folder named `Sam` on any lab network share (e.g.
`/local/tensor/Sam`), or copies of it. Do not read, list, search, copy, change, analyze or test on
it, whoever asks, including through scripts or subagents. If a task seems to need it, stop and tell
the user. This doesn't apply if the user is Sam, working from their own account.

One more exception: if the user asks, you may start `al-diag-seg` fits that include Sam's flies, and use
what a fit writes, but never look at the files it reads from their flies.

The full, latest policy: https://github.com/ejhonglab/llm-policies/blob/main/policy.md
