# D3b run: exact commands

Scratch lane notes, not a repo doc. Authority: owner consent "D3b = yes, sandboxed"
(2026-12-10), plan `docs/investigations/qwen4-35b-a3b-port.md` section 5, D3, form items 1-7.
Item 7: a reviewer other than lane D reads `d3b_cases.py` (the adapter is `SegmentTokenizer`)
and `sbx.sh` BEFORE the first run; the coordinator runs it. No GPU, no network, no lock needed
(the device is never opened), but nothing else should be writing the out-dir.

The venv is `/var/cache/rivoli/scratch/qwen4-35b-work/d3b/venv` (coordinator-built on the system
`/usr/bin/python3.13`, tiktoken 0.13.0 + regex 2026.12.10, `--no-deps`; build log
`venv-build.log`). Its interpreter is outside `/home`, so the plan's bwrap line runs literally;
sbx.sh refuses a venv whose interpreter resolves under `/home` or `/tmp`.

## 1. Self-test (deviceless, fake encoder, never the vendored one)

```bash
/var/cache/rivoli/scratch/qwen4-35b-work/d3b/venv/bin/python -I -B \
  /var/cache/rivoli/scratch/qwen4-35b-work/d3b/test_d3b_cases.py \
  --work /var/cache/rivoli/scratch/qwen4-35b-work/d3b/selftest/work \
  --d3a-dir /home/rhansen/orca/workspaces/rivoli/noddy/crates/artifact/tests/qwen4-moe-d3a \
  --reference-dir /home/rhansen/orca/workspaces/rivoli/noddy/docs/measurement/qwen4-35b-a3b-reference \
  > /var/cache/rivoli/scratch/qwen4-35b-work/d3b/selftest/selftest.out 2>&1; echo "rc=$?"
```

Expect `rc=0` and the last line `ALL PLANTS RED, CLEAN GREEN` (37 plants). `--reference-dir`
only reads the README and `tokenization_qwen4.py` as data (README parse, 36 ids, wrapper facts).

## 2. The consented run (executes encoding_qwen4.py, in bwrap only)

The two hashes are those of the `d3b_cases.py` and `cases.json` the reviewer read; sbx.sh refuses
before bwrap if either differs (form item 1). Substitute the reviewed values if they changed.

```bash
mkdir -p /var/cache/rivoli/scratch/qwen4-35b-work/d3b/out
/var/cache/rivoli/scratch/qwen4-35b-work/d3b/sbx.sh \
  /home/rhansen/orca/workspaces/rivoli/noddy \
  /var/cache/rivoli/scratch/qwen4-35b-work/d3b/venv \
  /var/cache/rivoli/scratch/qwen4-35b-work/d3b \
  /var/cache/rivoli/scratch/qwen4-35b-work/d3b/out \
  92dc0de04e054ebfa83bb2aa0233538ba2bfa9ffd0b9bff3d2f3de24a868702f \
  a2e11c20cfdeddb12c0701db20531a72a5600bbfd56e306ffe82f823aed7d430 \
  > /var/cache/rivoli/scratch/qwen4-35b-work/d3b/run.out 2> /var/cache/rivoli/scratch/qwen4-35b-work/d3b/run.err
echo "exit=$?"
```

Expected wall-clock: under 30 s (the 248,044-rank vocabulary parse dominates; 100 small cases).

| exit | meaning | written |
|---|---|---|
| 0 | all expectations met | `out/d3b_cases_out.json` |
| 3 | an expectation mismatched (listed on stderr and in `mismatches`) | `out/d3b_cases_out.MISMATCH.json`, never the clean name |
| 2 | refused: sbx.sh before bwrap (paths, pins, interpreter), or the driver (pin, sandbox, census, case shape) | nothing |
| 1 | an uncaught exception: a Python traceback on stderr (a crash, not a refusal; e.g. an input file missing, or an encoder exception outside ValueError/TypeError/KeyError) | nothing |

## 3. What the run may NOT do, and how each is stopped

| hazard | stopped by |
|---|---|
| a different encoder file executes | sbx.sh sha256 check before bwrap; driver re-hashes the exact bytes it compiles |
| an unreviewed driver or case file runs | sbx.sh checks both against the hashes passed in, before bwrap |
| network | `--unshare-all`; driver refuses unless `/proc/self/net/dev` lists only `lo` |
| writes outside out-dir | `--ro-bind / /`; driver refuses unless the only writable bind is `--out-dir`; sbx.sh refuses an out-dir equal to or containing the driver dir, the venv or the worktree |
| run outside the sandbox | driver refuses unless pid 1 is bwrap with `--unshare-all --die-with-parent` |
| env leaks / tiktoken cache | `--clearenv`; driver refuses any variable but TIKTOKEN_CACHE_DIR (empty), LANG, LC_CTYPE, and PWD equal to the out-dir (bwrap sets PWD after `--clearenv`) |
| bytecode / user site | `python -I -B`; driver checks `sys.flags` |
| checkpoint dir as input or cwd | driver refuses a reference dir holding safetensors, or cwd == reference dir |
