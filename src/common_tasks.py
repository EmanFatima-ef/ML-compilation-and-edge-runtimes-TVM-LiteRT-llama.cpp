# %% [markdown]
# ---
# # Analysis
#
# The cells above install the toolchain, prepare the data, export the models and run the verification
# checks. The cells below carry out the analysis for this environment.
#
# **Checkpoints.** Every result is written to `WORK/results_<session>.json` as soon as it is
# measured, and every long step (MetaSchedule tuning, quantization, perplexity, benchmarks) is skipped
# when its result is already on disk. If a run is interrupted, copy the previous `ai624_a5/` output
# into place (or set `RESUME_FROM` below) and run all cells again.

# %%
# ===================== Task helpers (all sessions) =====================
import json, shutil, glob, math, zipfile

# Optional: folder holding the ai624_a5 output of an earlier run. Its files are copied into WORK
# without overwriting.
RESUME_FROM = None

if RESUME_FROM and pathlib.Path(RESUME_FROM).exists():
    for src in pathlib.Path(RESUME_FROM).rglob('*'):
        dst = WORK / src.relative_to(RESUME_FROM)
        if src.is_file() and not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
    print('Resumed from', RESUME_FROM)

RES_PATH = WORK / 'results_{}.json'.format(SESSION)
RES = json.loads(RES_PATH.read_text()) if RES_PATH.exists() else {}
FIG = WORK / 'figures'
FIG.mkdir(exist_ok=True)


def save(key, value):
    # Store one result and write the JSON file immediately (checkpoint).
    RES[key] = value
    RES_PATH.write_text(json.dumps(RES, indent=2, default=str))
    return value


def dump(rel_path, text):
    # Save an IR, code or log dump under WORK and return its path.
    p = WORK / rel_path
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)
    return p


def md_table(header, rows):
    # Markdown table, ready to paste into results.md.
    out = ['| ' + ' | '.join(map(str, header)) + ' |',
           '|' + '|'.join('---' for _ in header) + '|']
    out += ['| ' + ' | '.join(map(str, r)) + ' |' for r in rows]
    return '\n'.join(out)


MD = []  # markdown snippets collected for results.md


def report(title, text):
    print('\n### ' + title + '\n' + text)
    MD.append('### ' + title + '\n\n' + text + '\n')
    dump('report_{}.md'.format(SESSION), '\n'.join(MD))
