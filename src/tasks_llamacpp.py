# %% [markdown]
# ## Part B: Inside an LLM runtime with llama.cpp
#
# Uses the objects the tutorial cells created: `LLAMA`, `BIN` (binaries), `F32` (GPT-2 F32 GGUF),
# `Q8` (GPT-2 Q8_0 `--pure`), `qwen` (downloaded Qwen2.5-1.5B FP16 and official Q4_K_M), `peak_rss`.
#
# Thread rules: every reported **timing** uses `-t 2`. Accuracy-only runs (quantization, perplexity,
# importance matrix) use all vCPUs (`-t $(nproc)`).

# %%
# ===================== Part B helpers =====================
TEST_MODE = globals().get('TEST_MODE', False)
import gguf
from gguf import GGUFReader, GGMLQuantizationType as QT
NPROC = os.cpu_count()
TALL = '-t {}'.format(NPROC)
MODELS_DIR = WORK / 'models'
QDIR = SCRATCH / 'qwen'
QDIR.mkdir(exist_ok=True)
commit = sh('cd {} && git rev-parse --short HEAD'.format(LLAMA), quiet=True).strip()
save('B_build', {'tag': LLAMA_CPP_TAG, 'commit': commit,
                 'cmake_flags': '-DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DLLAMA_OPENSSL=OFF',
                 'system_info': (re.search(r'system_info:.*', sh('{}/llama-perplexity --help'.format(BIN), quiet=True, check=False)) or [None])[0]})


def quantize(src, dst, qtype, extra=''):
    # llama-quantize, skipped when the output already exists. Returns the wall time (or None if cached).
    dst = pathlib.Path(dst)
    if dst.exists():
        return None
    t0 = time.perf_counter()
    out = sh('{}/llama-quantize {} {} {} {} {}'.format(BIN, extra, src, dst, qtype, NPROC), quiet=True)
    dump('logs/quantize_{}.txt'.format(dst.stem), out)
    return time.perf_counter() - t0


def type_histogram(path):
    hist = collections.defaultdict(lambda: [0, 0, 0])  # type -> [tensors, elements, bytes]
    for t in GGUFReader(str(path)).tensors:
        h = hist[t.tensor_type.name]
        h[0] += 1
        h[1] += int(t.n_elements)
        h[2] += int(t.n_bytes)
    return dict(hist)


def json_block(out):
    # llama-bench -o json prints a JSON array; other lines (wrapper output) are ignored.
    m = re.search(r'^\[\s*$.*?^\]\s*$', out, re.M | re.S)
    return json.loads(m.group(0)) if m else []


def llama_bench(model, args, tag):
    # Run llama-bench with JSON output under peak_rss; save the log; return (rows, peak MB).
    log = WORK / 'logs' / 'llama_bench_{}.txt'.format(tag)
    out = peak_rss('{}/llama-bench -m {} {} -o json'.format(BIN, model, args))
    log.write_text(out)
    m = re.search(r'Maximum resident set size \(kbytes\): (\d+)', out)
    rows = json_block(out)
    if not rows:
        print(out[-2000:])
        raise RuntimeError('llama-bench failed; see ' + str(log))
    return rows, (int(m.group(1)) / 1024 if m else None)


def perplexity(model, tag, extra=''):
    key = 'ppl/' + tag
    if key in RES.get('PPL', {}):
        return RES['PPL'][key]
    chunks = 4 if TEST_MODE else 40
    t0 = time.perf_counter()
    out = sh('{}/llama-perplexity -m {} -f {} -c 512 --chunks {} {} {}'.format(BIN, model, WIKI_RAW, chunks, TALL, extra),
             quiet=True, check=False)
    dump('logs/perplexity_{}.txt'.format(tag), out)
    m = re.search(r'Final estimate: PPL = ([\d.]+) \+/- ([\d.]+)', out)
    if not m:
        print(out[-2000:])
        raise RuntimeError('perplexity failed for ' + tag)
    r = {'ppl': float(m.group(1)), 'pm': float(m.group(2)), 'minutes': (time.perf_counter() - t0) / 60,
         'chunks': chunks, 'extra': extra}
    ppl = RES.get('PPL', {})
    ppl[key] = r
    save('PPL', ppl)
    return r


# %% [markdown]
# ## Task 5: GGUF and block quantization
# ### T5.1 Convert and inspect

# %%
# ===================== T5.1 Inspect the F32 GGUF =====================
dump('logs/gpt2_f32_gguf_dump.txt', sh('gguf-dump {} 2>&1'.format(F32), quiet=True, check=False))
r32 = GGUFReader(str(F32))


def field_value(f):
    try:
        v = f.contents()
    except Exception:
        v = [f.parts[i].tolist() for i in f.data]
    if isinstance(v, list) and len(v) > 8:
        return '[{} items, e.g. {}]'.format(len(v), v[:3])
    return v


meta = {k: field_value(f) for k, f in r32.fields.items()}
tensors = [{'name': t.name, 'type': t.tensor_type.name, 'ne (GGUF order)': [int(x) for x in t.shape],
            'numpy shape': list(np.asarray(t.data).shape)} for t in r32.tensors]
dump('logs/gpt2_f32_metadata.json', json.dumps(meta, indent=1, default=str))
dump('logs/gpt2_f32_tensors.json', json.dumps(tensors, indent=1))
report('T5.1 GPT-2 F32 GGUF metadata keys ({} keys)'.format(len(meta)),
       md_table(['key', 'value'], [[k, str(v)[:90]] for k, v in meta.items()]))
report('T5.1 GPT-2 F32 GGUF tensors: globals and block 0 ({} tensors in total)'.format(len(tensors)),
       md_table(['GGUF name', 'type', 'ne (GGUF order)', 'NumPy shape'],
                [[t['name'], t['type'], t['ne (GGUF order)'], t['numpy shape']] for t in tensors
                 if not t['name'].startswith('blk.') or t['name'].startswith('blk.0.')]))

# Map Hugging Face names to GGUF names by comparing the actual values (exact, or exact after a transpose).
from safetensors.numpy import load_file
hf = load_file(str(pathlib.Path(gpt2_dir) / 'model.safetensors'))
RULES = [(r'^wte\.', 'token_embd.'), (r'^wpe\.', 'position_embd.'), (r'^ln_f\.', 'output_norm.'),
         (r'^h\.(\d+)\.ln_1\.', r'blk.\1.attn_norm.'), (r'^h\.(\d+)\.attn\.c_attn\.', r'blk.\1.attn_qkv.'),
         (r'^h\.(\d+)\.attn\.c_proj\.', r'blk.\1.attn_output.'), (r'^h\.(\d+)\.ln_2\.', r'blk.\1.ffn_norm.'),
         (r'^h\.(\d+)\.mlp\.c_fc\.', r'blk.\1.ffn_up.'), (r'^h\.(\d+)\.mlp\.c_proj\.', r'blk.\1.ffn_down.')]
g32 = {t.name: np.asarray(t.data) for t in r32.tensors}
mapping = []
for hname, harr in hf.items():
    hname_s = re.sub(r'^transformer\.', '', hname)
    gname = None
    for pat, rep in RULES:
        if re.match(pat, hname_s):
            gname = re.sub(pat, rep, hname_s)
            break
    if gname is None or gname not in g32:
        mapping.append([hname, list(harr.shape), '(not stored)', '-', '-'])
        continue
    g = g32[gname]
    rel = 'identical' if g.shape == harr.shape and np.array_equal(g, harr) else \
        'transposed' if g.shape == harr.T.shape and np.array_equal(g, harr.T) else \
        'reshaped' if g.size == harr.size and np.array_equal(g.ravel(), harr.ravel()) else 'values differ'
    mapping.append([hname, list(harr.shape), gname, list(g.shape), rel])
save('T5.1', {'n_tensors': len(tensors), 'n_metadata': len(meta), 'mapping': mapping,
              'hf_only': [m[0] for m in mapping if m[2] == '(not stored)'],
              'gguf_only': sorted(set(g32) - {m[2] for m in mapping})})
report('T5.1 Hugging Face -> GGUF tensor names (block 0 and globals; all blocks follow the same rule)', md_table(
    ['Hugging Face name', 'HF shape', 'GGUF name', 'GGUF NumPy shape', 'data'],
    [m for m in mapping if not re.match(r'^(transformer\.)?h\.(?!0\.)', m[0])]))
print('HF tensors not stored:', RES['T5.1']['hf_only'][:5], '... GGUF-only tensors:', RES['T5.1']['gguf_only'])

# %% [markdown]
# ### T5.2 Dequantizer (own implementation, vectorized NumPy)
#
# From `ggml-common.h`:
# ```c
# #define QK8_0 32
# typedef struct { ggml_half d; int8_t qs[QK8_0]; } block_q8_0;      // 2 + 32 = 34 bytes / 32 weights
# #define QK4_0 32
# typedef struct { ggml_half d; uint8_t qs[QK4_0 / 2]; } block_q4_0; // 2 + 16 = 18 bytes / 32 weights
# ```
# Q8_0: `x[i] = d * qs[i]`. Q4_0: byte `j` (0..15) holds weight `j` in its low nibble and weight
# `j + 16` in its high nibble, each stored with an offset of 8: `x[j] = d * ((qs[j] & 0xF) - 8)`,
# `x[j + 16] = d * ((qs[j] >> 4) - 8)`.

# %%
# ===================== T5.2 Dequantizers =====================
def _blocks(raw, block_bytes):
    raw = np.ascontiguousarray(raw, dtype=np.uint8)
    rows = raw.shape[0] if raw.ndim > 1 else 1
    return raw.reshape(rows, -1, block_bytes)          # (rows, blocks per row, bytes per block)


def dequant_q8_0(raw_bytes):
    b = _blocks(raw_bytes, 34)
    d = b[..., 0:2].copy().view(np.float16).astype(np.float32)   # (rows, nb, 1)  FP16 scale
    q = b[..., 2:34].copy().view(np.int8).astype(np.float32)     # (rows, nb, 32) signed 8-bit values
    return (q * d).reshape(b.shape[0], -1)


def dequant_q4_0(raw_bytes):
    b = _blocks(raw_bytes, 18)
    d = b[..., 0:2].copy().view(np.float16).astype(np.float32)   # (rows, nb, 1)
    qs = b[..., 2:18]                                            # (rows, nb, 16) packed nibbles
    lo = (qs & 0x0F).astype(np.int8) - 8                         # weights 0..15 of the block
    hi = (qs >> 4).astype(np.int8) - 8                           # weights 16..31 of the block
    q = np.concatenate([lo, hi], axis=-1).astype(np.float32)     # (rows, nb, 32), in weight order
    return (q * d).reshape(b.shape[0], -1)


DEQUANT = {'Q8_0': dequant_q8_0, 'Q4_0': dequant_q4_0}
Q4P = MODELS_DIR / 'gpt2-q4_0-pure.gguf'
quantize(F32, Q4P, 'Q4_0', '--pure')


def tensor_class(name):
    if 'attn' in name and 'norm' not in name:
        return 'attention'
    if 'ffn' in name and 'norm' not in name:
        return 'MLP'
    if 'embd' in name or name == 'output.weight':
        return 'embeddings'
    return 'other'


t52 = {}
for fmt, path in [('Q8_0', Q8), ('Q4_0', Q4P)]:
    acc = collections.defaultdict(lambda: {'max_abs': 0.0, 'sq': 0.0, 'ref_sq': 0.0, 'n': 0, 'tensors': 0})
    max_vs_ref, all_equal, types = 0.0, True, collections.Counter()
    for t in GGUFReader(str(path)).tensors:
        types[t.tensor_type.name] += 1
        if t.tensor_type.name != fmt:
            continue
        mine = DEQUANT[fmt](t.data)
        ref = dequantize(t.data, t.tensor_type).reshape(mine.shape)
        max_vs_ref = max(max_vs_ref, float(np.abs(mine - ref).max()))
        all_equal &= bool(np.array_equal(mine, ref))
        orig = g32[t.name].reshape(mine.shape)
        err = mine.astype(np.float64) - orig
        a = acc[tensor_class(t.name)]
        a['max_abs'] = max(a['max_abs'], float(np.abs(err).max()))
        a['sq'] += float((err ** 2).sum())
        a['ref_sq'] += float((orig.astype(np.float64) ** 2).sum())
        a['n'] += err.size
        a['tensors'] += 1
    t52[fmt] = {'types_in_file': dict(types), 'max_abs_diff_vs_reference': max_vs_ref,
                'bit_exact_vs_reference': all_equal,
                'classes': {c: {'tensors': a['tensors'], 'weights': a['n'], 'max_abs_err': a['max_abs'],
                                'rmse': math.sqrt(a['sq'] / a['n']),
                                'relative_err': math.sqrt(a['sq'] / a['ref_sq'])} for c, a in acc.items()}}
save('T5.2', t52)
rows = []
for fmt in ['Q8_0', 'Q4_0']:
    for c, a in sorted(t52[fmt]['classes'].items()):
        rows.append([fmt, c, a['tensors'], '{:,}'.format(a['weights']), '{:.3e}'.format(a['max_abs_err']),
                     '{:.3e}'.format(a['rmse']), '{:.3%}'.format(a['relative_err'])])
report('T5.2 dequantization error vs the original FP32 weights (--pure files)', md_table(
    ['format', 'tensor class', 'tensors', 'weights', 'max abs error', 'RMSE', 'relative error ||W-Wq||/||W||'], rows))
report('T5.2 agreement with gguf-py reference dequantizer', md_table(
    ['format', 'max abs(mine - reference)', 'bit-exact', 'tensor types in file'],
    [[f, t52[f]['max_abs_diff_vs_reference'], t52[f]['bit_exact_vs_reference'], t52[f]['types_in_file']] for f in t52]))

# %% [markdown]
# ### T5.3 Bits per weight and file size (default mixes, no `--pure`)

# %%
# ===================== T5.3 =====================
BPW = {'F32': 32.0, 'F16': 16.0, 'Q8_0': (2 + 32) * 8 / 32, 'Q4_0': (2 + 16) * 8 / 32,
       'Q4_K': (2 + 2 + 12 + 128) * 8 / 256}  # by hand, from the block structs
GPT2_FILES = {'Q8_0': MODELS_DIR / 'gpt2-q8_0.gguf', 'Q4_0': MODELS_DIR / 'gpt2-q4_0.gguf',
              'Q4_K_M': MODELS_DIR / 'gpt2-q4_k_m.gguf'}
for fmt, path in GPT2_FILES.items():
    quantize(F32, path, fmt)
f32_tensor_bytes = sum(int(t.n_bytes) for t in r32.tensors)
overhead = F32.stat().st_size - f32_tensor_bytes        # header + metadata (tokenizer) + alignment
w2d = sum(int(t.n_elements) for t in r32.tensors if len(t.shape) == 2)
w1d = sum(int(t.n_elements) for t in r32.tensors if len(t.shape) == 1)
t53 = {'F32_file_bytes': F32.stat().st_size, 'metadata_bytes': overhead, 'weights_2d': w2d, 'weights_1d': w1d, 'files': {}}
rows, hist_rows = [], []
for fmt, path in GPT2_FILES.items():
    nominal = BPW['Q4_K' if fmt == 'Q4_K_M' else fmt]
    pred = w2d * nominal / 8 + w1d * 4 + overhead
    hist = type_histogram(path)
    actual = path.stat().st_size
    t53['files'][fmt] = {'predicted_bytes': pred, 'actual_bytes': actual, 'hist': hist,
                         'effective_bpw_all_weights': 8 * sum(v[2] for v in hist.values()) / sum(v[1] for v in hist.values())}
    rows.append([fmt, '{:.4g}'.format(nominal), '{:.2f}'.format(pred / 1e6), '{:.2f}'.format(actual / 1e6),
                 '{:+.1%}'.format(actual / pred - 1), '{:.3f}'.format(t53['files'][fmt]['effective_bpw_all_weights'])])
    for ty, (n, el, by) in sorted(hist.items(), key=lambda kv: -kv[1][2]):
        hist_rows.append([fmt, ty, n, '{:,}'.format(el), '{:.2f}'.format(by / 1e6), '{:.3f}'.format(8 * by / el)])
save('T5.3', t53)
report('T5.3 predicted vs actual GPT-2 file sizes', md_table(
    ['format', 'nominal bpw (by hand)', 'predicted size (MB)', 'actual size (MB)', 'difference', 'effective bpw (actual)'], rows)
    + '\n\nPrediction = all 2-D weights at the nominal bpw + 1-D tensors (norms, biases) in F32 + {:.2f} MB of header/metadata '
      '(F32 file size minus its tensor bytes).'.format(overhead / 1e6))
report('T5.3 tensor-type histograms', md_table(['file', 'tensor type', 'tensors', 'weights', 'MB', 'bits/weight'], hist_rows))

# %% [markdown]
# ## Task 6: The ggml graph

# %%
# ===================== T6.1 =====================
EVAL_LOG = WORK / 'logs' / 'gpt2_eval_callback_t6.txt'
NODE_RE = re.compile(r'^\w+:\s+(\S+) = \((\w+)\)\s+(\w+)\((.*)\) = \{([^}]*)\}', re.M)
if not EVAL_LOG.exists() or not NODE_RE.search(EVAL_LOG.read_text()):
    EVAL_LOG.write_text(sh('{}/llama-eval-callback -m {} -p {} -n 1 {}'.format(
        BIN, F32, shlex.quote('The capital of France is'), T), quiet=True, check=False))
nodes = NODE_RE.findall(EVAL_LOG.read_text())
first_graph = []
for n in nodes:
    first_graph.append(n)
    if n[0] == 'result_output':
        break
dump('logs/gpt2_ggml_graph_nodes.tsv', '\n'.join('\t'.join([n[0], n[2], n[4]]) for n in first_graph))
idx0 = [i for i, n in enumerate(first_graph) if n[0].endswith('-0')]
span = first_graph[idx0[0]:idx0[-1] + 1] if idx0 else []
VIEW_OPS = {'VIEW', 'RESHAPE', 'PERMUTE', 'TRANSPOSE'}
blk_hist = collections.Counter(n[2] for n in span)
t6 = {'graph_nodes': len(first_graph), 'block0_nodes': len(span),
      'block0_compute_nodes': sum(v for k, v in blk_hist.items() if k not in VIEW_OPS),
      'block0_hist': dict(blk_hist.most_common()),
      'block0_sequence': ['{} = {}  -> {{{}}}'.format(n[0], n[2], n[4]) for n in span],
      'graph_hist': dict(collections.Counter(n[2] for n in first_graph).most_common())}
save('T6.1', t6)
print('\n'.join(t6['block0_sequence']))
report('T6.1 ggml operators in GPT-2 block 0 ({} nodes, {} excluding view-only ops; {} nodes in the whole graph)'.format(
    t6['block0_nodes'], t6['block0_compute_nodes'], t6['graph_nodes']),
    md_table(['ggml op', 'count', 'kind'], [[k, v, 'view (no kernel)' if k in VIEW_OPS else 'kernel'] for k, v in blk_hist.most_common()]))

# %% [markdown]
# ## Task 7: Roofline analysis of prefill and decode
# ### T7.1 Bandwidth and predictions (written before the llama-bench runs in T7.2)

# %%
# ===================== T7.1 Memory bandwidth (STREAM-style copy, 1 GiB arrays) =====================
BW_C = r'''
#include <stdio.h>
#include <stdlib.h>
#include <omp.h>
int main(int argc, char **argv) {
    size_t bytes = argc > 1 ? strtoull(argv[1], 0, 10) : (1ULL << 30);
    size_t n = bytes / sizeof(double);
    int reps = 10;
    double *a = aligned_alloc(64, n * sizeof(double)), *b = aligned_alloc(64, n * sizeof(double));
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; i++) { a[i] = (double)i; b[i] = 0.0; }   /* first touch */
    double best = 1e30, sum = 0;
    for (int r = 0; r < reps; r++) {
        double t0 = omp_get_wtime();
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < n; i++) b[i] = a[i];
        double t = omp_get_wtime() - t0;
        if (r > 0) { sum += t; if (t < best) best = t; }
    }
    double moved = 2.0 * n * sizeof(double);            /* bytes read + bytes written */
    printf("threads=%d array_bytes=%zu best_GBps=%.3f mean_GBps=%.3f check=%.1f\n",
           omp_get_max_threads(), n * sizeof(double), moved / best / 1e9, moved / (sum / (reps - 1)) / 1e9, b[n / 3]);
    return 0;
}
'''
dump('scripts/bw_copy.c', BW_C)
BW_BIN = SCRATCH / 'bw_copy'
if not BW_BIN.exists():
    sh('gcc -O3 -march=native -fopenmp -o {} {}'.format(BW_BIN, WORK / 'scripts' / 'bw_copy.c'))
if 'T7.1_bw' not in RES:
    bw = {}
    for th in sorted({1, 2, NPROC}):
        out = sh('OMP_NUM_THREADS={} OMP_PROC_BIND=close {} {}'.format(th, BW_BIN, 1 << 30), quiet=True)
        m = re.search(r'best_GBps=([\d.]+) mean_GBps=([\d.]+)', out)
        bw[str(th)] = {'best_GBps': float(m.group(1)), 'mean_GBps': float(m.group(2)), 'raw': out.strip()}
    a = np.ones(1 << 27)                                 # NumPy cross-check (1 GiB, 1 thread)
    b = np.empty_like(a)
    ts = []
    for _ in range(6):
        t0 = time.perf_counter()
        np.copyto(b, a)
        ts.append(time.perf_counter() - t0)
    bw['numpy_1thread_GBps'] = 2 * a.nbytes / min(ts[1:]) / 1e9
    del a, b
    save('T7.1_bw', bw)
BWm = RES['T7.1_bw']
print(json.dumps(BWm, indent=1))
report('T7.1 memory bandwidth (copy of a 1 GiB array; bytes read + written; best of 9 runs)', md_table(
    ['threads', 'best GB/s', 'mean GB/s'], [[k, v['best_GBps'], v['mean_GBps']] for k, v in BWm.items() if isinstance(v, dict)])
    + '\n\nNumPy `copyto` cross-check (1 thread): {:.2f} GB/s'.format(BWm['numpy_1thread_GBps']))

# %%
# ===================== T7.1 Qwen formats (quantized from the official FP16 file) =====================
QWEN_F16 = qwen['qwen2.5-1.5b-instruct-fp16.gguf']
QWEN_OFFICIAL_Q4KM = qwen['qwen2.5-1.5b-instruct-q4_k_m.gguf']
QF = {'F16': pathlib.Path(QWEN_F16)}
for fmt in ['Q8_0', 'Q6_K', 'Q4_K_M', 'Q3_K_M', 'Q2_K']:
    QF[fmt] = QDIR / 'qwen2.5-1.5b-{}.gguf'.format(fmt.lower())
    t_q = quantize(QWEN_F16, QF[fmt], fmt)
    if t_q is not None:
        save('quantize_time/qwen_' + fmt, t_q)
qinfo = {fmt: {'bytes': p.stat().st_size, 'hist': type_histogram(p)} for fmt, p in QF.items()}
qinfo['official_Q4_K_M'] = {'bytes': pathlib.Path(QWEN_OFFICIAL_Q4KM).stat().st_size, 'hist': type_histogram(QWEN_OFFICIAL_Q4KM)}
save('qwen_files', qinfo)
report('Qwen2.5-1.5B files (own quantizations from FP16; official Q4_K_M as a check)', md_table(
    ['format', 'size (MB)', 'tensor types (tensors / MB)'],
    [[f, '{:.1f}'.format(v['bytes'] / 1e6), ', '.join('{} {}/{:.0f}'.format(k, h[0], h[2] / 1e6) for k, h in
                                                      sorted(v['hist'].items(), key=lambda kv: -kv[1][2]))] for f, v in qinfo.items()]))

# %%
# ===================== T7.1 Bytes per token and predicted decode speed =====================
def bytes_per_token(path):
    # Tensors read in full for every generated token. token_embd is read in full only when it is also
    # the output projection (tied embeddings: no output.weight in the file); otherwise only one row
    # (GET_ROWS) is read. KV-cache reads are excluded here (small at short context).
    r = GGUFReader(str(path))
    names = {t.name for t in r.tensors}
    tied = 'output.weight' not in names
    total, emb, rows_read = 0, 0, {}
    for t in r.tensors:
        nb = int(t.n_bytes)
        if t.name == 'token_embd.weight':
            emb = nb
            if not tied:
                nb = nb // int(t.shape[1])  # one row
        total += nb
    params_mm = sum(int(t.n_elements) for t in r.tensors if len(t.shape) == 2 and
                    (t.name != 'token_embd.weight' or tied) and t.name != 'position_embd.weight')
    return {'bytes_per_token': total, 'tied_embeddings': tied, 'token_embd_bytes': emb, 'matmul_params': params_mm}


GPT2_BENCH = {'F16': MODELS_DIR / 'gpt2-f16.gguf', 'Q8_0': GPT2_FILES['Q8_0'], 'Q4_0': GPT2_FILES['Q4_0']}
quantize(F32, GPT2_BENCH['F16'], 'F16')
pred = {}
for model, files in [('qwen2.5-1.5b', {k: QF[k] for k in ['F16', 'Q8_0', 'Q4_K_M', 'Q2_K']}), ('gpt2', GPT2_BENCH)]:
    for fmt, path in files.items():
        b = bytes_per_token(path)
        flops_tok = 2 * b['matmul_params']
        b.update({'pred_tg_1t': BWm['1']['best_GBps'] * 1e9 / b['bytes_per_token'],
                  'pred_tg_2t': BWm['2']['best_GBps'] * 1e9 / b['bytes_per_token'],
                  'decode_AI_flop_per_byte': flops_tok / b['bytes_per_token'],
                  'prefill512_AI_flop_per_byte': 512 * flops_tok / b['bytes_per_token'],
                  'flops_per_token': flops_tok, 'file_bytes': path.stat().st_size})
        pred['{}/{}'.format(model, fmt)] = b
save('T7.1_pred', pred)
report('T7.1 bytes per token and predicted decode upper bound (= bandwidth / bytes per token)', md_table(
    ['model / format', 'bytes per token (MB)', 'tied embeddings (lm_head = token_embd)', 'predicted tg, 1 thread (tok/s)',
     'predicted tg, 2 threads (tok/s)', 'decode AI (FLOP/byte)', 'prefill-512 AI (FLOP/byte)'],
    [[k, '{:.1f}'.format(v['bytes_per_token'] / 1e6), v['tied_embeddings'], '{:.1f}'.format(v['pred_tg_1t']),
      '{:.1f}'.format(v['pred_tg_2t']), '{:.2f}'.format(v['decode_AI_flop_per_byte']), '{:.0f}'.format(v['prefill512_AI_flop_per_byte'])]
     for k, v in pred.items()]))

# %% [markdown]
# ### T7.2 Measure (`llama-bench -p 512 -n 128 -r 5`, 1 and 2 threads)

# %%
# ===================== T7.2 =====================
BENCH_ARGS = '-p 512 -n 128 -r 5' if not TEST_MODE else '-p 32 -n 8 -r 2'
bench_res = RES.get('T7.2', {})
for model, files in [('gpt2', GPT2_BENCH), ('qwen2.5-1.5b', {k: QF[k] for k in ['F16', 'Q8_0', 'Q4_K_M', 'Q2_K']})]:
    for fmt, path in files.items():
        for th in [1, 2]:
            key = '{}/{}/t{}'.format(model, fmt, th)
            if key in bench_res:
                continue
            rows, rss = llama_bench(path, '{} -t {}'.format(BENCH_ARGS, th), key.replace('/', '_'))
            r = {'peak_rss_MB': rss, 'model_size': rows[0].get('model_size'), 'n_params': rows[0].get('model_n_params')}
            for row in rows:
                test = 'pp' if row['n_gen'] == 0 else 'tg'
                r[test] = {'avg_ts': row['avg_ts'], 'stddev_ts': row['stddev_ts'], 'n': row['n_prompt'] or row['n_gen']}
            bench_res[key] = r
            save('T7.2', bench_res)
            print(key, r['pp'], r['tg'])
rows = []
for key, r in bench_res.items():
    model, fmt, th = key.split('/')
    p = pred.get('{}/{}'.format(model, fmt), {})
    bound = p.get('pred_tg_{}'.format(th.replace('t', '') + 't'))
    rows.append([model, fmt, th[1:], '{:.2f} ± {:.2f}'.format(r['pp']['avg_ts'], r['pp']['stddev_ts']),
                 '{:.2f} ± {:.2f}'.format(r['tg']['avg_ts'], r['tg']['stddev_ts']),
                 '{:.1f}'.format(bound) if bound else '-', '{:.0%}'.format(r['tg']['avg_ts'] / bound) if bound else '-',
                 '{:.3f}'.format(8 * r['model_size'] / r['n_params'])])
report('T7.2 llama-bench results ({})'.format(BENCH_ARGS), md_table(
    ['model', 'format', 'threads', 'pp512 (tok/s)', 'tg128 (tok/s)', 'predicted tg bound (tok/s)', 'measured / bound',
     'bits per weight (file)'], rows))

# %%
# ===================== T7.2 Plots =====================
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(6, 5))
for model, marker in [('qwen2.5-1.5b', 'o'), ('gpt2', 's')]:
    for th, color in [(1, 'tab:blue'), (2, 'tab:orange')]:
        xs, ys, labels = [], [], []
        for key, r in bench_res.items():
            m, fmt, t = key.split('/')
            if m == model and t == 't{}'.format(th):
                xs.append(pred['{}/{}'.format(m, fmt)]['pred_tg_{}t'.format(th)])
                ys.append(r['tg']['avg_ts'])
                labels.append(fmt)
        ax.scatter(xs, ys, marker=marker, color=color, label='{}, {} thread(s)'.format(model, th))
        for x, y, l in zip(xs, ys, labels):
            ax.annotate(l, (x, y), fontsize=7, xytext=(3, 3), textcoords='offset points')
lim = max(ax.get_xlim()[1], ax.get_ylim()[1])
ax.plot([0, lim], [0, lim], 'k--', lw=1, label='measured = predicted')
ax.set_xscale('log'); ax.set_yscale('log')
ax.set_xlabel('predicted decode upper bound (tokens/s)')
ax.set_ylabel('measured tg128 (tokens/s)')
ax.set_title('Decode: predicted bound vs measured')
ax.legend(fontsize=7)
fig.tight_layout(); fig.savefig(FIG / 't7_pred_vs_measured.png', dpi=150)

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, test, title in [(axes[0], 'pp', 'Prompt processing (pp512)'), (axes[1], 'tg', 'Decode (tg128)')]:
    for th, color in [(1, 'tab:blue'), (2, 'tab:orange')]:
        pts = sorted((8 * r['model_size'] / r['n_params'], r[test]['avg_ts'], key.split('/')[1])
                     for key, r in bench_res.items() if key.startswith('qwen') and key.endswith('t{}'.format(th)))
        ax.plot([p[0] for p in pts], [p[1] for p in pts], 'o-', color=color, label='Qwen2.5-1.5B, {} thread(s)'.format(th))
        for x, y, l in pts:
            ax.annotate(l, (x, y), fontsize=7, xytext=(3, 3), textcoords='offset points')
    ax.set_xlabel('bits per weight (file size x 8 / parameters)')
    ax.set_ylabel('throughput (tokens/s)')
    ax.set_title(title)
    ax.legend(fontsize=7)
fig.tight_layout(); fig.savefig(FIG / 't7_throughput_vs_bpw.png', dpi=150)
plt.show()

# %% [markdown]
# ## Task 8: Accuracy, size and speed
# ### T8.1 Perplexity (`-c 512 --chunks 40`, all vCPUs) and decode speed (`-t 2`)

# %%
# ===================== T8.1 =====================
T8_FORMATS = ['F16', 'Q8_0', 'Q6_K', 'Q4_K_M', 'Q3_K_M', 'Q2_K']
for fmt in T8_FORMATS:
    print(fmt, perplexity(QF[fmt], 'qwen1.5b_' + fmt))
# decode speed at 2 threads: reuse T7.2, measure the formats T7.2 did not cover
for fmt in T8_FORMATS:
    key = 'qwen2.5-1.5b/{}/t2'.format(fmt)
    if key not in bench_res:
        rows, rss = llama_bench(QF[fmt], '-p 0 -n 128 -r 5 -t 2' if not TEST_MODE else '-p 0 -n 8 -r 2 -t 2', key.replace('/', '_'))
        bench_res[key] = {'tg': {'avg_ts': rows[0]['avg_ts'], 'stddev_ts': rows[0]['stddev_ts'], 'n': rows[0]['n_gen']},
                          'model_size': rows[0]['model_size'], 'n_params': rows[0]['model_n_params'], 'peak_rss_MB': rss}
        save('T7.2', bench_res)
t81 = []
for fmt in T8_FORMATS:
    p = RES['PPL']['ppl/qwen1.5b_' + fmt]
    b = bench_res['qwen2.5-1.5b/{}/t2'.format(fmt)]
    t81.append({'format': fmt, 'ppl': p['ppl'], 'pm': p['pm'], 'size_MB': QF[fmt].stat().st_size / 1e6,
                'tg_2t': b['tg']['avg_ts'], 'tg_2t_sd': b['tg']['stddev_ts']})


def pareto(points, better_x):
    # points: (x, ppl, label). Non-dominated: no other point has <= ppl and a better-or-equal x (one strictly).
    out = []
    for x, y, l in points:
        dominated = any((better_x(x2, x) or x2 == x) and y2 <= y and (x2, y2) != (x, y) for x2, y2, _ in points)
        if not dominated:
            out.append(l)
    return out


par_size = pareto([(r['size_MB'], r['ppl'], r['format']) for r in t81], lambda a, b: a < b)
par_speed = pareto([(r['tg_2t'], r['ppl'], r['format']) for r in t81], lambda a, b: a > b)
save('T8.1', {'rows': t81, 'pareto_size': par_size, 'pareto_speed': par_speed})
report('T8.1 Qwen2.5-1.5B-Instruct: perplexity (WikiText-2 test, -c 512, 40 chunks), size, decode speed', md_table(
    ['format', 'perplexity', 'file size (MB)', 'decode tg128, 2 threads (tok/s)', 'Pareto (size)', 'Pareto (speed)'],
    [[r['format'], '{:.4f} ± {:.4f}'.format(r['ppl'], r['pm']), '{:.1f}'.format(r['size_MB']),
      '{:.2f} ± {:.2f}'.format(r['tg_2t'], r['tg_2t_sd']), 'yes' if r['format'] in par_size else '',
      'yes' if r['format'] in par_speed else ''] for r in t81]))
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, xk, xl, par in [(axes[0], 'size_MB', 'file size (MB)', par_size), (axes[1], 'tg_2t', 'decode speed, 2 threads (tokens/s)', par_speed)]:
    ax.errorbar([r[xk] for r in t81], [r['ppl'] for r in t81], yerr=[r['pm'] for r in t81], fmt='o', color='tab:blue')
    pts = sorted([(r[xk], r['ppl']) for r in t81 if r['format'] in par])
    ax.plot([p[0] for p in pts], [p[1] for p in pts], '--', color='tab:red', label='Pareto front')
    for r in t81:
        ax.annotate(r['format'], (r[xk], r['ppl']), fontsize=8, xytext=(4, 4), textcoords='offset points')
    ax.set_xlabel(xl)
    ax.set_ylabel('WikiText-2 perplexity')
    ax.legend()
axes[0].set_title('Perplexity vs size'); axes[1].set_title('Perplexity vs decode speed')
fig.tight_layout(); fig.savefig(FIG / 't8_ppl_tradeoff.png', dpi=150)
plt.show()

# %% [markdown]
# ### T8.2 Importance matrix (calibration: WikiText-2 **train** split, so no overlap with the test split)

# %%
# ===================== T8.2 =====================
IMATRIX = QDIR / 'qwen1.5b-imatrix.gguf'
if not IMATRIX.exists():
    t0 = time.perf_counter()
    out = sh('{}/llama-imatrix -m {} -f {} -o {} -c 512 --chunks {} {}'.format(
        BIN, QWEN_F16, CALIB, IMATRIX, 4 if TEST_MODE else 40, TALL), quiet=True)
    dump('logs/imatrix_qwen1.5b.txt', out)
    save('T8.2_imatrix_s', time.perf_counter() - t0)
    shutil.copy2(IMATRIX, WORK / 'models' / IMATRIX.name) if IMATRIX.stat().st_size < 50e6 else None
for fmt in ['Q3_K_M', 'Q2_K']:
    QF[fmt + '-imat'] = QDIR / 'qwen2.5-1.5b-{}-imat.gguf'.format(fmt.lower())
    quantize(QWEN_F16, QF[fmt + '-imat'], fmt, '--imatrix {}'.format(IMATRIX))
    perplexity(QF[fmt + '-imat'], 'qwen1.5b_{}-imat'.format(fmt))
rows = []
for fmt in ['Q3_K_M', 'Q2_K']:
    a, b = RES['PPL']['ppl/qwen1.5b_' + fmt], RES['PPL']['ppl/qwen1.5b_{}-imat'.format(fmt)]
    f16 = RES['PPL']['ppl/qwen1.5b_F16']['ppl']
    rows.append([fmt, '{:.4f} ± {:.4f}'.format(a['ppl'], a['pm']), '{:.4f} ± {:.4f}'.format(b['ppl'], b['pm']),
                 '{:+.2%}'.format(b['ppl'] / a['ppl'] - 1), '{:+.2%}'.format(a['ppl'] / f16 - 1), '{:+.2%}'.format(b['ppl'] / f16 - 1),
                 '{:.1f}'.format(QF[fmt + '-imat'].stat().st_size / 1e6)])
save('T8.2', rows)
report('T8.2 perplexity with and without the importance matrix', md_table(
    ['format', 'PPL without imatrix', 'PPL with imatrix', 'change', 'without vs F16', 'with vs F16', 'size with imatrix (MB)'], rows))

# %% [markdown]
# ## Task 9: Deploying under a budget
# Constraints: peak RSS ≤ 1 GB including the KV cache, decode ≥ 8 tok/s on 2 threads with a filled
# 2,048-token context, context length 2,048. Memory is predicted first, then measured with
# `llama-bench -p 0 -n 64 -d 2048 -r 3 -t 2` run under `peak_rss` (that run's context is
# 2,048 + 64 tokens, so the measured memory is slightly conservative).

# %%
# ===================== T9 Candidates and predicted memory =====================
QWEN05_REPO = 'Qwen/Qwen2.5-0.5B-Instruct-GGUF'
Q05_F16 = pathlib.Path(hf_hub_download(QWEN05_REPO, 'qwen2.5-0.5b-instruct-fp16.gguf', local_dir=str(QDIR)))
QF['0.5B-Q8_0'] = QDIR / 'qwen2.5-0.5b-q8_0.gguf'
quantize(Q05_F16, QF['0.5B-Q8_0'], 'Q8_0')

FA_Q8 = '-ctk q8_0 -ctv q8_0 -fa on'          # llama-bench (b12223: -fa on|off|auto)
FA_Q8_PPL = '-ctk q8_0 -ctv q8_0 -fa on'      # llama-perplexity syntax
CANDIDATES = [
    # name, model file, KV type, llama-bench extra, llama-perplexity extra, reuse ppl key
    ('1.5B Q4_K_M, KV f16', 'Q4_K_M', 'f16', '', '', 'qwen1.5b_Q4_K_M'),
    ('1.5B Q4_K_M, KV q8_0', 'Q4_K_M', 'q8_0', FA_Q8, FA_Q8_PPL, None),
    ('1.5B Q3_K_M+imat, KV f16', 'Q3_K_M-imat', 'f16', '', '', 'qwen1.5b_Q3_K_M-imat'),
    ('1.5B Q3_K_M+imat, KV q8_0', 'Q3_K_M-imat', 'q8_0', FA_Q8, FA_Q8_PPL, None),
    ('1.5B Q2_K+imat, KV q8_0', 'Q2_K-imat', 'q8_0', FA_Q8, FA_Q8_PPL, None),
    ('0.5B Q8_0, KV f16', '0.5B-Q8_0', 'f16', '', '', None),
]
KV_BYTES = {'f16': 2.0, 'q8_0': 34 / 32}
N_CTX = 2048
N_UBATCH = 512


def hparams(path):
    f = GGUFReader(str(path)).fields
    arch = field_value(f['general.architecture'])
    g = lambda k: int(field_value(f['{}.{}'.format(arch, k)]))
    n_head = g('attention.head_count')
    return {'n_layer': g('block_count'), 'n_embd': g('embedding_length'), 'n_head': n_head,
            'n_kv_head': g('attention.head_count_kv'), 'd_head': g('embedding_length') // n_head,
            'n_ff': g('feed_forward_length'), 'n_vocab': len(f['tokenizer.ggml.tokens'].data)}


t9 = RES.get('T9', {})
for name, fmt, kv, bargs, pargs, reuse in CANDIDATES:
    hp = hparams(QF[fmt])
    weights = QF[fmt].stat().st_size
    kv_bytes = 2 * hp['n_layer'] * N_CTX * hp['n_kv_head'] * hp['d_head'] * KV_BYTES[kv]
    # compute buffer estimate for a 512-token micro-batch: attention scores (absent with flash attention),
    # FFN activations, and the logits of one output row; plus ~60 MB for the binary, libraries and buffers.
    scores = 0 if kv == 'q8_0' else hp['n_head'] * N_CTX * N_UBATCH * 4
    compute = scores + 3 * hp['n_ff'] * N_UBATCH * 4 + 4 * hp['n_embd'] * N_UBATCH * 4 + hp['n_vocab'] * 4
    pred_total = weights + kv_bytes + compute + 60e6
    t9.setdefault(name, {}).update({'format': fmt, 'kv': kv, 'hparams': hp, 'pred_weights_MB': weights / 1e6,
                                    'pred_kv_MB': kv_bytes / 1e6, 'pred_compute_MB': compute / 1e6,
                                    'pred_total_MB': pred_total / 1e6})
save('T9', t9)
report('T9 candidates and predicted memory (context 2,048)', md_table(
    ['candidate', 'weights (MB)', 'KV cache (MB)', 'compute + runtime (MB)', 'predicted peak (MB)', 'predicted to fit 1 GB?'],
    [[n, '{:.0f}'.format(v['pred_weights_MB']), '{:.1f}'.format(v['pred_kv_MB']), '{:.0f}'.format(v['pred_compute_MB'] + 60),
      '{:.0f}'.format(v['pred_total_MB']), 'yes' if v['pred_total_MB'] <= 1000 else 'no'] for n, v in t9.items()]))

# %%
# ===================== T9 Measurements =====================
T9_BENCH = '-p 0 -n 64 -d 2048 -r 3 -t 2' if not TEST_MODE else '-p 0 -n 8 -d 128 -r 1 -t 2'
for name, fmt, kv, bargs, pargs, reuse in CANDIDATES:
    r = t9[name]
    if 'tg_d2048' not in r:
        rows, rss = llama_bench(QF[fmt], '{} {}'.format(T9_BENCH, bargs), 't9_' + re.sub(r'\W+', '_', name))
        r.update({'tg_d2048': rows[0]['avg_ts'], 'tg_d2048_sd': rows[0]['stddev_ts'], 'peak_rss_MB': rss,
                  'bench_args': '{} {}'.format(T9_BENCH, bargs)})
        save('T9', t9)
    if 'ppl' not in r:
        p = RES['PPL'].get('ppl/' + reuse) if reuse else None
        if p is None:
            p = perplexity(QF[fmt], 't9_' + re.sub(r'\W+', '_', name), pargs)
        r.update({'ppl': p['ppl'], 'ppl_pm': p['pm']})
        save('T9', t9)
    r['meets'] = {'memory_1GB': r['peak_rss_MB'] * 1.048576 <= 1000,  # MiB -> MB
                  'decode_8tps': r['tg_d2048'] >= 8}
    print(name, {k: r[k] for k in ['peak_rss_MB', 'tg_d2048', 'ppl', 'meets']})
save('T9', t9)
ok = [n for n, r in t9.items() if all(r['meets'].values())]
choice = min(ok, key=lambda n: t9[n]['ppl']) if ok else None
save('T9_choice', choice)
report('T9 measured results (peak RSS of the llama-bench run; decode with a 2,048-token context)', md_table(
    ['candidate', 'predicted peak (MB)', 'measured peak RSS (MB)', 'prediction error', 'decode tok/s @ d2048 (2 threads)',
     'WikiText-2 PPL', 'meets memory', 'meets speed'],
    [[n, '{:.0f}'.format(r['pred_total_MB']), '{:.0f}'.format(r['peak_rss_MB'] * 1.048576),
      '{:+.0%}'.format(r['peak_rss_MB'] * 1.048576 / r['pred_total_MB'] - 1),
      '{:.2f} ± {:.2f}'.format(r['tg_d2048'], r['tg_d2048_sd']), '{:.4f} ± {:.4f}'.format(r['ppl'], r['ppl_pm']),
      r['meets']['memory_1GB'], r['meets']['decode_8tps']] for n, r in t9.items()])
    + '\n\n**Choice (lowest perplexity among candidates meeting every constraint): {}**'.format(choice))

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
