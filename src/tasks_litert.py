# %% [markdown]
# ## Task 3: Converting and running with LiteRT
#
# All LiteRT measurements use the CPU with `num_threads=2` (Interpreter argument) and
# `--num_threads=2` (benchmark_model). Latency uses the Python Interpreter with the course `bench`
# rule (10 warm-up + 20 timed runs, median); per-operator profiles come from `benchmark_model`.
#
# ### T3.1 Convert and compare graphs
# Each model is converted in a separate Python process, so the converter's whole log (the Python
# stage messages and the C++/MLIR messages) is saved to `logs/convert_<model>.txt`, the conversion
# time excludes model loading, and the notebook does not run out of memory on GPT-2.

# %%
# ===================== T3.1 Conversion (subprocess, logged and timed) =====================
TEST_MODE = globals().get('TEST_MODE', False)
CONVERT_SCRIPT = r'''
import os, sys, time, numpy as np, torch
which, data_dir, out = sys.argv[1], sys.argv[2], sys.argv[3]
torch.manual_seed(0)
torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '2')))
if which == 'resnet18':
    import torchvision
    w = None if os.environ.get('AI624_TEST') else torchvision.models.ResNet18_Weights.IMAGENET1K_V1
    model = torchvision.models.resnet18(weights=w).eval()
    x = torch.from_numpy(np.load(os.path.join(data_dir, 'images_200.npy'))[:1].copy())
else:
    from transformers import GPT2LMHeadModel, GPT2Config
    class GPT2Logits(torch.nn.Module):
        def __init__(self):
            super().__init__()
            if os.environ.get('AI624_TEST'):
                cfg = GPT2Config(); cfg._attn_implementation = 'eager'
                self.m = GPT2LMHeadModel(cfg).eval()
            else:
                self.m = GPT2LMHeadModel.from_pretrained('openai-community/gpt2',
                                                         attn_implementation='eager').eval()
        def forward(self, input_ids):
            return self.m(input_ids=input_ids, use_cache=False).logits
    model = GPT2Logits().eval()
    x = torch.from_numpy(np.load(os.path.join(data_dir, 'wikitext_windows.npy'))[:1].copy())
import litert_torch
t0 = time.perf_counter()
edge = litert_torch.convert(model, (x,))
t1 = time.perf_counter()
edge.export(out)
t2 = time.perf_counter()
print('AI624_TIMES convert_s={:.2f} export_s={:.2f}'.format(t1 - t0, t2 - t1), flush=True)
'''
dump('scripts/convert_litert.py', CONVERT_SCRIPT)

MODELS = {'resnet18': WORK / 'models' / 'resnet18_fp32.tflite',
          'gpt2': WORK / 'models' / 'gpt2_fp32.tflite'}
for name in ['gpt2', 'resnet18']:  # GPT-2 first, as the setup guide advises
    key = 'T3.1_{}_convert'.format(name)
    log = WORK / 'logs' / 'convert_{}.txt'.format(name)
    if key not in RES or not MODELS[name].exists():
        env = 'AI624_TEST=1 ' if TEST_MODE else ''
        t0 = time.perf_counter()
        out = sh('{}TF_CPP_MIN_LOG_LEVEL=0 {} {} {} {} {}'.format(
            env, sys.executable, WORK / 'scripts' / 'convert_litert.py', name, WORK / 'data', MODELS[name]),
            quiet=True, check=False)
        wall = time.perf_counter() - t0
        out = re.sub(r'\x1b\[[0-9;]*m', '', out)  # strip the converter's terminal colours
        log.write_text(out)
        m = re.search(r'AI624_TIMES convert_s=([\d.]+) export_s=([\d.]+)', out)
        if not m:
            print(out[-3000:])
            raise RuntimeError('conversion of {} failed; see {}'.format(name, log))
        stages = re.findall(r'\[ DONE\] (.*?) \(\+(\d\d:\d\d)\)', out)
        save(key, {'convert_s': float(m.group(1)), 'export_s': float(m.group(2)), 'subprocess_wall_s': wall,
                   'size_MB': MODELS[name].stat().st_size / 1e6, 'stages': stages,
                   'mlir_lines': [l for l in out.splitlines() if 'mlir' in l.lower() or 'flatbuffer' in l.lower()][:20]})
    r = RES[key]
    print('{}: convert {:.1f} s + export {:.1f} s, {:.1f} MB'.format(name, r['convert_s'], r['export_s'], r['size_MB']))
report('T3.1 converter stages (from logs/convert_gpt2.txt)',
       md_table(['stage', 'time (mm:ss)'], RES['T3.1_gpt2_convert']['stages']))

# %%
# ===================== T3.1 Correctness vs PyTorch =====================
N_CHECK = 20
with torch.no_grad():
    torch_logits_img = resnet(torch.from_numpy(images[:N_CHECK].copy())).numpy()
    torch_logits_txt = gpt2(x_ids).numpy()[0]


def check_resnet(it):
    outs = np.concatenate([run_interp(it, images[i:i + 1])[0] for i in range(N_CHECK)])
    return {'max_abs_logit_err': float(np.abs(outs - torch_logits_img).max()),
            'top1_agreement': '{}/{}'.format(int((outs.argmax(1) == torch_logits_img.argmax(1)).sum()), N_CHECK)}


def check_gpt2(it):
    out = run_interp(it, windows[:1])[0][0]
    return {'max_abs_logit_err': float(np.abs(out - torch_logits_txt).max()),
            'argmax_agreement': '{}/{}'.format(int((out.argmax(-1) == torch_logits_txt.argmax(-1)).sum()), out.shape[0])}


for name, fn in [('resnet18', check_resnet), ('gpt2', check_gpt2)]:
    key = 'T3.1_{}_correctness'.format(name)
    if key not in RES:
        save(key, {'xnnpack': fn(make_interp(MODELS[name])), 'builtin': fn(make_interp(MODELS[name], xnnpack=False))})
    print(name, RES[key])

# %%
# ===================== T3.1 Operator histograms and graph details =====================
def op_table(path, xnnpack=False):
    # One row per node of the (optionally delegated) interpreter, with tensor names and dtypes.
    it = make_interp(path, xnnpack=xnnpack)
    tensors = {t['index']: t for t in it.get_tensor_details()}
    rows = []
    for op in it._get_ops_details():
        outs = [tensors[i] for i in op['outputs'] if i in tensors]
        ins = [tensors[i] for i in op['inputs'] if i >= 0 and i in tensors]
        rows.append({'index': op['index'], 'op': op['op_name'],
                     'out_names': [t['name'] for t in outs], 'out_shapes': [[int(d) for d in t['shape']] for t in outs],
                     'in_dtypes': [np.dtype(t['dtype']).name for t in ins]})
    return rows


def flatbuffer_options(path):
    # Fused-activation attributes, read from the FlatBuffer schema shipped with ai-edge-litert (if present).
    try:
        from ai_edge_litert import schema_py_generated as schema
    except Exception:
        return None
    m = schema.ModelT.InitFromObj(schema.Model.GetRootAsModel(bytearray(open(path, 'rb').read()), 0))
    names = {v: k for k, v in schema.BuiltinOperator.__dict__.items() if not k.startswith('_')}
    act = {v: k for k, v in schema.ActivationFunctionType.__dict__.items() if not k.startswith('_')}
    found = collections.Counter()
    for op in m.subgraphs[0].operators:
        code = m.operatorCodes[op.opcodeIndex]
        opname = names.get(max(code.builtinCode, code.deprecatedBuiltinCode), '?')
        fa = getattr(op.builtinOptions, 'fusedActivationFunction', None)
        if fa:
            found['{} + fused {}'.format(opname, act.get(fa, fa))] += 1
    return dict(found)


t31 = {}
for name in ['resnet18', 'gpt2']:
    rows = op_table(MODELS[name])
    dump('logs/{}_fp32_ops.json'.format(name), json.dumps(rows, indent=1, default=str))
    hist = collections.Counter(r['op'] for r in rows)
    # ops of one GPT-2 block: the converter keeps the module path in tensor names
    blk = [r for r in rows if any(re.search(r'(^|[^\d])h\.0([^\d]|$)|h_0[^\d]|\.0/|;h\.0', n) for n in r['out_names'])] \
        if name == 'gpt2' else []
    t31[name] = {'n_ops': len(rows), 'hist': dict(hist.most_common()),
                 'fused_activations': flatbuffer_options(MODELS[name]),
                 'block0_ops': len(blk), 'block0_hist': dict(collections.Counter(r['op'] for r in blk)),
                 'sample_tensor_names': rows[min(30, len(rows) - 1)]['out_names']}
save('T3.1_graph', t31)
for name in ['resnet18', 'gpt2']:
    r = t31[name]
    report('T3.1 {} LiteRT operator histogram ({} operators)'.format(name, r['n_ops']),
           md_table(['LiteRT built-in operator', 'count'], list(r['hist'].items()))
           + '\n\nFused activations found in the FlatBuffer: {}'.format(r['fused_activations']))
if t31['gpt2']['block0_ops']:
    report('T3.1 GPT-2 operators attributed to block h.0 (by tensor name): {}'.format(t31['gpt2']['block0_ops']),
           md_table(['operator', 'count'], list(t31['gpt2']['block0_hist'].items())))
print('example tensor names (to check the block attribution):', t31['gpt2']['sample_tensor_names'])

# %% [markdown]
# **T3.1 (manual):** open `models/gpt2_fp32.tflite` next to `models/gpt2.pt2` (and the ResNet-18 pair)
# in Model Explorer's split view, and take screenshots of: a fused operator (e.g. `CONV_2D` with
# fused ReLU, or a `FULLY_CONNECTED` that absorbed its bias), a decomposed operator (e.g. layer norm),
# and an inserted `TRANSPOSE`. The tables above tell you where to look.
#
# ### T3.2 Delegation and operator profiling

# %%
# ===================== T3.2 Latency: XNNPACK vs built-in kernels =====================
for name, x in [('resnet18', x_img.numpy()), ('gpt2', x_ids.numpy())]:
    key = 'T3.2_{}_latency'.format(name)
    if key not in RES:
        it_x, it_b = make_interp(MODELS[name]), make_interp(MODELS[name], xnnpack=False)
        save(key, {'xnnpack': bench(lambda: run_interp(it_x, x)), 'builtin': bench(lambda: run_interp(it_b, x))})
    print(name, RES[key])

# Delegation as seen from Python: each partition XNNPACK claimed appears as one extra DELEGATE node
# (the interpreter still lists the original nodes too, so fallbacks come from benchmark_model below).
for name in ['resnet18', 'gpt2']:
    h = collections.Counter(r['op'] for r in op_table(MODELS[name], xnnpack=True))
    save('T3.2_{}_delegation_python'.format(name), {'delegate_nodes': h.get('DELEGATE', 0)})
    print(name, RES['T3.2_{}_delegation_python'.format(name)])

# %%
# ===================== T3.2 Operator profiles with benchmark_model =====================
def parse_bm(out):
    res = {}
    m = re.search(r'Explicitly applied XNNPACK delegate.*', out)
    res['delegation_line'] = m.group(0) if m else None
    m = re.search(r'Replacing (\d+) out of (\d+) node\(s\) with delegate.*?(\d+) partitions', out)
    if m:
        res['replaced_nodes'], res['total_nodes'], res['partitions'] = map(int, m.groups())
    m = re.search(r'w/ (\d+) delegate kernels', out)
    if m:
        res['delegate_kernels'] = int(m.group(1))
    m = re.search(r'Inference timings in us: (.*)', out)
    res['timings_us'] = m.group(1) if m else None
    sec = out[out.find(PROFILE_HEADER):] if PROFILE_HEADER in out else ''
    summ = sec[sec.find('Summary by node type'):]
    rows = []
    for line in summ.splitlines()[2:]:
        parts = [p for p in re.split(r'\t+|\s{2,}', line.strip()) if p]
        if len(parts) < 4 or not re.match(r'^[\d.]+$', parts[1]):
            if rows:
                break
            continue
        rows.append({'node_type': parts[0], 'count': int(float(parts[1])), 'avg_ms': float(parts[2]),
                     'pct': parts[3]})
    res['summary_by_node_type'] = rows
    return res


bm_ok = BM.exists()
if not bm_ok:
    print('benchmark_model is not available here; T3.2 profiles skipped (see check L5).')
for name in ['resnet18', 'gpt2'] if bm_ok else []:
    for xnn in [True, False]:
        key = 'T3.2_{}_bm_{}'.format(name, 'xnnpack' if xnn else 'builtin')
        if key not in RES:
            save(key, parse_bm(run_benchmark_model(MODELS[name], xnnpack=xnn)))
        r = RES[key]
        print(key, r['delegation_line'] or r.get('partitions'), r['timings_us'])
        report('T3.2 {} top-5 operator types ({})'.format(name, 'XNNPACK' if xnn else 'built-in kernels'), md_table(
            ['node type', 'count', 'avg ms', '% of run'],
            [[x['node_type'], x['count'], x['avg_ms'], x['pct']] for x in sorted(
                r['summary_by_node_type'], key=lambda x: -x['avg_ms'])[:5]]))

rows = []
for name in ['resnet18', 'gpt2']:
    lat = RES['T3.2_{}_latency'.format(name)]
    dl = RES['T3.2_{}_delegation_python'.format(name)]
    bmx = RES.get('T3.2_{}_bm_xnnpack'.format(name), {})
    rows.append([name, '{:.2f}'.format(lat['xnnpack']['median_ms']), '{:.2f}'.format(lat['builtin']['median_ms']),
                 '{:.2f}x'.format(lat['builtin']['median_ms'] / lat['xnnpack']['median_ms']),
                 dl['delegate_nodes'], '{} of {} nodes'.format(bmx['replaced_nodes'], bmx['total_nodes']) if 'replaced_nodes' in bmx else '-',
                 bmx.get('delegation_line') or '-'])
report('T3.2 latency (Python Interpreter, 2 threads, median) and delegation', md_table(
    ['model', 'XNNPACK (ms)', 'built-in only (ms)', 'speed-up', 'DELEGATE nodes (partitions)', 'nodes replaced by XNNPACK',
     'benchmark_model delegation line'], rows))
# Operators that stayed on built-in kernels = rows of the XNNPACK profile that are not 'Delegate/...'
for name in ['resnet18', 'gpt2']:
    log = WORK / 'logs' / 'benchmark_model_{}_fp32_xnnpack.txt'.format(name)
    if log.exists():
        txt = log.read_text()
        sec = txt[txt.find(PROFILE_HEADER):]
        run_order = sec[:sec.find('Top by Computation Time')]
        fallback = collections.Counter(l.split()[0] for l in run_order.splitlines()[3:]
                                       if l.strip() and 'Delegate/' not in l and re.match(r'^\s+[A-Z_0-9]+\s', l))
        save('T3.2_{}_fallback_ops'.format(name), dict(fallback))
        print(name, 'operators left on built-in kernels:', dict(fallback) or 'none')

# %% [markdown]
# ### T3.3 Dynamic-range INT8 quantization (INT8 weights, FP32 activations)

# %%
# ===================== T3.3 Quantize =====================
from ai_edge_quantizer import quantizer, recipe
QMODELS = {n: WORK / 'models' / '{}_int8_dr.tflite'.format(n) for n in MODELS}
for name in ['resnet18', 'gpt2']:
    key = 'T3.3_{}_quantize'.format(name)
    if key not in RES or not QMODELS[name].exists():
        t0 = time.perf_counter()
        qt = quantizer.Quantizer(str(MODELS[name]))
        qt.load_quantization_recipe(recipe.dynamic_wi8_afp32())
        qt.quantize().export_model(str(QMODELS[name]), overwrite=True)
        save(key, {'quantize_s': time.perf_counter() - t0})
    print(name, RES[key])

# %%
# ===================== T3.3 Size, latency, accuracy =====================
def ppl_from_logits(logits_list, ids):
    # Next-token perplexity over all windows (127 predictions per 128-token window).
    nll, n = 0.0, 0
    for lg, w in zip(logits_list, ids):
        lg = lg.astype(np.float64)[:-1]
        lse = np.log(np.exp(lg - lg.max(-1, keepdims=True)).sum(-1)) + lg.max(-1)
        nll += float((lse - lg[np.arange(len(lg)), w[1:]]).sum())
        n += len(lg)
    return math.exp(nll / n)


t33 = RES.get('T3.3', {})
if 'pytorch_gpt2_ppl' not in t33:
    with torch.no_grad():
        t33['pytorch_gpt2_ppl'] = ppl_from_logits([gpt2(torch.from_numpy(w[None]))[0].numpy() for w in windows], windows)
    with torch.no_grad():
        t33['pytorch_resnet_top1'] = resnet(torch.from_numpy(images)).numpy().argmax(1).tolist()
    save('T3.3', t33)
for name in ['resnet18', 'gpt2']:
    for prec, path in [('fp32', MODELS[name]), ('int8', QMODELS[name])]:
        k = '{}_{}'.format(name, prec)
        if k in t33:
            continue
        it = make_interp(path)
        x = x_img.numpy() if name == 'resnet18' else x_ids.numpy()
        r = {'size_MB': path.stat().st_size / 1e6, 'latency': bench(lambda: run_interp(it, x))}
        if name == 'resnet18':
            r['top1'] = [int(run_interp(it, images[i:i + 1])[0].argmax()) for i in range(len(images))]
        else:
            r['ppl'] = ppl_from_logits([run_interp(it, w[None])[0][0] for w in windows], windows)
        r['ops'] = dict(collections.Counter(o['op'] for o in op_table(path)))
        r['int8_tensors'] = sum(1 for t in make_interp(path, xnnpack=False).get_tensor_details()
                                if np.dtype(t['dtype']) == np.int8)
        t33[k] = r
        save('T3.3', t33)
rows = []
for name in ['resnet18', 'gpt2']:
    f, q = t33[name + '_fp32'], t33[name + '_int8']
    if name == 'resnet18':
        acc_f = 'top-1 agreement vs PyTorch: {}/200'.format(sum(a == b for a, b in zip(f['top1'], t33['pytorch_resnet_top1'])))
        acc_q = 'top-1 agreement vs FP32 .tflite: {}/200 (vs PyTorch {}/200)'.format(
            sum(a == b for a, b in zip(q['top1'], f['top1'])), sum(a == b for a, b in zip(q['top1'], t33['pytorch_resnet_top1'])))
    else:
        acc_f = 'perplexity {:.3f} (PyTorch {:.3f})'.format(f['ppl'], t33['pytorch_gpt2_ppl'])
        acc_q = 'perplexity {:.3f}'.format(q['ppl'])
    for prec, r, acc in [('FP32', f, acc_f), ('INT8 dynamic range', q, acc_q)]:
        rows.append([name, prec, '{:.1f}'.format(r['size_MB']), '{:.2f}'.format(r['latency']['median_ms']),
                     acc, RES['T3.3_{}_quantize'.format(name)]['quantize_s'] if prec != 'FP32' else '-'])
report('T3.3 FP32 vs dynamic-range INT8 (XNNPACK, 2 threads, median latency)', md_table(
    ['model', 'precision', 'size (MB)', 'latency (ms)', 'accuracy (200 images / 50 windows)', 'quantization time (s)'], rows))
for name in ['resnet18', 'gpt2']:
    f, q = t33[name + '_fp32']['ops'], t33[name + '_int8']['ops']
    keys = sorted(set(f) | set(q))
    report('T3.3 {} graph change after quantization'.format(name), md_table(
        ['operator', 'FP32 count', 'INT8 count'], [[k, f.get(k, 0), q.get(k, 0)] for k in keys if f.get(k, 0) != q.get(k, 0)] or [['(no change in operator counts)', '', '']])
        + '\n\nINT8 tensors: FP32 model {}, INT8 model {}'.format(t33[name + '_fp32']['int8_tensors'], t33[name + '_int8']['int8_tensors']))

# PyTorch eager latency in this session (for reference; T4.2 uses the TVM session's measurement)
if 'T3_pytorch' not in RES:
    with torch.no_grad():
        save('T3_pytorch', {'resnet18': bench(lambda: resnet(x_img)), 'gpt2': bench(lambda: gpt2(x_ids)),
                            'torch': torch.__version__})
print('PyTorch eager in the litert session:', RES['T3_pytorch'])

# %%
# ===================== Package this session's outputs =====================
def make_zip():
    out = WORK.parent / 'ai624_a5_{}_outputs.zip'.format(SESSION)
    skipped = []
    with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as z:
        for p in sorted(WORK.rglob('*')):
            if not p.is_file():
                continue
            if p.stat().st_size > 50e6 or p.suffix in ('.gguf', '.so'):
                skipped.append('{} ({:.0f} MB)'.format(p.relative_to(WORK), p.stat().st_size / 1e6))
                continue
            z.write(p, p.relative_to(WORK.parent))
    print('Wrote {} ({:.1f} MB). Skipped (> 50 MB; rebuild with the README commands):'.format(out, out.stat().st_size / 1e6))
    print('\n'.join('  ' + s for s in skipped) or '  none')
    return out


make_zip()
