"""Build the per-session assignment notebooks.

Each notebook = the course tutorial notebook (pa5_tutorial.ipynb, with SESSION fixed)
              + src/common_tasks.py + src/tasks_<session>.py

Task sources use '# %%' cell markers ('# %% [markdown]' for markdown cells).

    python src/build_notebooks.py            # writes notebooks/pa5_<session>.ipynb
    python src/build_notebooks.py --test     # also writes test variants (offline hook) to /tmp
"""
import json, pathlib, re, sys, copy

SRC = pathlib.Path(__file__).resolve().parent
OUT = SRC.parent / 'notebooks'
SESSIONS = ['tvm', 'litert', 'llamacpp']

TEST_HOOK = r'''
# ===== OFFLINE TEST HOOK (test builds only; never in the shipped notebooks) =====
# Random-weight models with the real architectures, and fake data with the real shapes.
TEST_MODE = True
import numpy as _np
_rng = _np.random.default_rng(0)
(WORK / 'data').mkdir(parents=True, exist_ok=True)
if not (WORK / 'data' / 'images_200.npy').exists():
    _np.save(WORK / 'data' / 'images_200.npy', _rng.standard_normal((200, 3, 224, 224)).astype(_np.float32))
if not (WORK / 'data' / 'wikitext_windows.npy').exists():
    _np.save(WORK / 'data' / 'wikitext_windows.npy', _rng.integers(0, 50257, (50, 128)).astype(_np.int64))
for _f in ['wiki.test.raw', 'calib.train.txt']:
    if not (WORK / 'data' / _f).exists():
        (WORK / 'data' / _f).write_text(' '.join(['the quick brown fox jumps over the lazy dog .'] * 20000))
if SESSION in ('tvm', 'litert'):
    import torch as _torch, torchvision as _tv, transformers as _tf
    _orig_rn = _tv.models.resnet18
    _tv.models.resnet18 = lambda weights=None, **kw: (_torch.manual_seed(0), _orig_rn(weights=None, **kw))[1]
    def _fake_gpt2(cls, name, attn_implementation='eager', **kw):
        _torch.manual_seed(0)
        cfg = _tf.GPT2Config()
        cfg._attn_implementation = attn_implementation
        return cls(cfg)
    _tf.GPT2LMHeadModel.from_pretrained = classmethod(_fake_gpt2)
if SESSION == 'llamacpp':
    import huggingface_hub as _hh, shutil as _sh
    _FIX = pathlib.Path('/home/claude/fixtures')
    _hh.snapshot_download = lambda repo, **kw: str(_FIX / 'gpt2')
    def _fake_hf(repo, filename, local_dir=None, **kw):
        dst = pathlib.Path(local_dir) / filename
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            _sh.copy(_FIX / 'gguf' / filename, dst)
        return str(dst)
    _hh.hf_hub_download = _fake_hf
'''


def parse_py_cells(path):
    cells, cur, kind = [], [], None
    for line in path.read_text().splitlines():
        m = re.match(r'^# %%(\s*\[markdown\])?\s*$', line)
        if m:
            if kind is not None:
                cells.append((kind, cur))
            kind, cur = ('markdown' if m.group(1) else 'code'), []
            continue
        cur.append(line)
    if kind is not None:
        cells.append((kind, cur))
    out = []
    for kind, lines in cells:
        while lines and not lines[-1].strip():
            lines.pop()
        while lines and not lines[0].strip():
            lines.pop(0)
        if kind == 'markdown':
            lines = [re.sub(r'^# ?', '', l) for l in lines]
        out.append(make_cell(kind, '\n'.join(lines)))
    return out


def make_cell(kind, text):
    src = [l + '\n' for l in text.split('\n')]
    if src:
        src[-1] = src[-1].rstrip('\n')
    c = {'cell_type': kind, 'metadata': {}, 'source': src}
    if kind == 'code':
        c.update(outputs=[], execution_count=None)
    return c


def build(session, test=False):
    nb = json.loads((SRC / 'pa5_tutorial.ipynb').read_text())
    cells = []
    for c in nb['cells']:
        c = copy.deepcopy(c)
        if c['cell_type'] == 'code':
            c['outputs'], c['execution_count'] = [], None
        text = ''.join(c['source'])
        if "SESSION = os.environ.get('AI624_SESSION')" in text:
            text = text.replace("SESSION = os.environ.get('AI624_SESSION') or 'tvm'",
                                "SESSION = '{}'  # fixed for this notebook".format(session))
            c['source'] = make_cell('code', text)['source']
        if "pip_install(spec('ai-edge-litert'), spec('litert-torch')," in text:
            # jax >= 0.12 lowers GELU to StableHLO ops the LiteRT converter cannot serialize
            # ("failed to convert VHLO to v1.19.0"); 0.9.2 is tested to work with litert-torch 0.9.4.
            text = text.replace("spec('ai-edge-quantizer'), *explorer, 'datasets')",
                                "spec('ai-edge-quantizer'), *explorer, 'datasets',\n                "
                                "'jax==0.9.2', 'jaxlib==0.9.2')  # pinned: see README")
            c['source'] = make_cell('code', text)['source']
        cells.append(c)
        if test and text.startswith('# ===================== Working directory'):
            cells.append(make_cell('code', TEST_HOOK.strip()))
    header = make_cell('markdown',
                       '# ML compilation and edge runtimes — `{0}` environment\n\nEnvironment setup and verification cells, '
                       'followed by the analysis cells from `src/tasks_{0}.py`. CPU only; requires internet access. '
                       'See README.md.'.format(session))
    cells = [header] + cells + parse_py_cells(SRC / 'common_tasks.py') + parse_py_cells(SRC / 'tasks_{}.py'.format(session))
    nb['cells'] = cells
    nb.setdefault('metadata', {})['kernelspec'] = {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}
    return nb


if __name__ == '__main__':
    test = '--test' in sys.argv
    OUT.mkdir(exist_ok=True)
    for s in SESSIONS:
        if not (SRC / 'tasks_{}.py'.format(s)).exists():
            continue
        (OUT / 'pa5_{}.ipynb'.format(s)).write_text(json.dumps(build(s), indent=1))
        print('wrote', OUT / 'pa5_{}.ipynb'.format(s))
        if test:
            p = pathlib.Path('/tmp/pa5_test_{}.ipynb'.format(s))
            p.write_text(json.dumps(build(s, test=True), indent=1))
            print('wrote', p)
