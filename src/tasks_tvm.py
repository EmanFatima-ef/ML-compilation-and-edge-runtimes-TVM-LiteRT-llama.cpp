# %% [markdown]
# ## Task 1: Model export and graph inspection
#
# The tutorial cells above already exported both models (`ep_resnet`, `ep_gpt2`), checked them
# against eager PyTorch (C3, C4) and saved them as `.pt2` files in `WORK/models` for Model Explorer.
#
# **Counting convention (used throughout):** operators are counted **after
# `run_decompositions()`** (the core ATen opset). This is the graph that TVM's importer and the
# LiteRT converter both start from, so the T2.1 and T3.1 comparisons are like for like. The
# as-exported counts are printed too, for reference only.

# %%
# ===================== T1.1 Export =====================
TEST_MODE = globals().get('TEST_MODE', False)

with torch.no_grad():
    ref_img = resnet(x_img).numpy()
    ref_ids = gpt2(x_ids).numpy()

# a) export (done above), save, reload, and compare with eager PyTorch
t1 = {}
for name, ep, model, x in [('resnet18', ep_resnet, resnet, x_img), ('gpt2', ep_gpt2, gpt2, x_ids)]:
    path = WORK / 'models' / '{}.pt2'.format(name)
    if not path.exists():
        torch.export.save(ep, str(path))
    ep_loaded = torch.export.load(str(path))
    with torch.no_grad():
        eager = model(x)
        d_export = (ep.module()(x) - eager).abs().max().item()
        d_loaded = (ep_loaded.module()(x) - eager).abs().max().item()
    core = ep.run_decompositions()
    h_core = aten_histogram(core)
    h_exp = aten_histogram(ep)
    n_params = sum(p.numel() for p in model.parameters())  # shared (tied) tensors counted once
    t1[name] = {'params': n_params, 'max_abs_diff_exported': d_export,
                'max_abs_diff_reloaded_pt2': d_loaded,
                'pt2_MB': path.stat().st_size / 1e6,
                'nodes_core_aten': sum(h_core.values()), 'nodes_as_exported': sum(h_exp.values()),
                'hist_core_aten': dict(h_core.most_common()),
                'hist_as_exported': dict(h_exp.most_common())}
    dump('ir/{}_exported_graph.txt'.format(name), str(ep.graph))
    dump('ir/{}_core_aten_graph.txt'.format(name), str(core.graph))
save('T1.1', t1)

rows = []
for name in ['resnet18', 'gpt2']:
    r = t1[name]
    rows.append([name, '{:,}'.format(r['params']), r['nodes_core_aten'], r['nodes_as_exported'],
                 '{:.2e}'.format(r['max_abs_diff_exported']), '{:.2e}'.format(r['max_abs_diff_reloaded_pt2'])])
report('T1.1 export summary', md_table(
    ['model', 'parameters', 'op nodes (core ATen)', 'op nodes (as exported)',
     'max abs diff export vs eager', 'max abs diff reloaded .pt2 vs eager'], rows))
for name in ['resnet18', 'gpt2']:
    top = list(t1[name]['hist_core_aten'].items())[:10]
    report('T1.1 {} top-10 core ATen operators'.format(name),
           md_table(['operator', 'count'], top))

# %%
# ===================== T1.1 Operators in one GPT-2 block =====================
# nn_module_stack metadata survives run_decompositions(), so each node can be traced back to
# the module that produced it.
def module_path(node):
    stack = node.meta.get('nn_module_stack') or {}
    return list(stack.values())[-1][0] if stack else ''


def nodes_in(ep, prefix):
    return [n for n in ep.graph.nodes if n.op == 'call_function'
            and (module_path(n) == prefix or module_path(n).startswith(prefix + '.'))]


gpt2_core = ep_gpt2.run_decompositions()
paths = sorted({module_path(n) for n in gpt2_core.graph.nodes if n.op == 'call_function'})
blk = next(p.rsplit('.h.0', 1)[0] + '.h.0' for p in paths if '.h.0' in p)  # e.g. 'm.transformer.h.0'
attn_nodes = nodes_in(gpt2_core, blk + '.attn')
block_nodes = nodes_in(gpt2_core, blk)
seq = ['{:3d}  {:38s} {:28s} {}'.format(i, str(n.target), module_path(n).replace(blk, 'h.0'),
                                       list(n.meta['val'].shape) if hasattr(n.meta.get('val'), 'shape') else '')
       for i, n in enumerate(attn_nodes)]
dump('ir/gpt2_block0_attention_core_aten.txt', '\n'.join(seq))
attn_hist = collections.Counter(str(n.target) for n in attn_nodes)
block_hist = collections.Counter(str(n.target) for n in block_nodes)
save('T1.1_gpt2_block', {'block_prefix': blk, 'attn_nodes': len(attn_nodes),
                         'attn_hist': dict(attn_hist.most_common()),
                         'block_nodes': len(block_nodes), 'block_hist': dict(block_hist.most_common()),
                         'attn_sequence': seq})
print('\n'.join(seq))
report('T1.1 core ATen operators in one GPT-2 attention module ({}.attn): {} nodes'.format(blk, len(attn_nodes)),
       md_table(['operator', 'count'], attn_hist.most_common()))
report('T1.1 core ATen operators in one whole GPT-2 block ({}): {} nodes'.format(blk, len(block_nodes)),
       md_table(['operator', 'count'], block_hist.most_common()))

# %% [markdown]
# **T1.2 (manual).** Download `WORK/models/resnet18.pt2` and `WORK/models/gpt2.pt2`, then on your own
# computer run the `pip install ai-edge-model-explorer==0.1.34 torch==<version>` and `model-explorer`
# commands printed by the Model Explorer cell above. Expand `layer1.0` (ResNet-18) and
# `m.transformer.h.0` (GPT-2) and take screenshots for `results.md`.

# %% [markdown]
# ## Task 2: Compiling with TVM
# ### T2.1 Import to Relax

# %%
# ===================== T2.1 Import =====================
mod_r, params_r = tvm_import(ep_resnet)
mod_g, params_g = tvm_import(ep_gpt2)
dump('ir/resnet18_relax_import.py', mod_r.script())
dump('ir/gpt2_relax_import.py', mod_g.script())
print(mod_r.script()[:3000])


def relax_histogram(mod):
    calls = collections.Counter(CALL_RE.findall(mod['main'].script()))
    return collections.Counter({k: v for k, v in calls.items()
                                if k not in STRUCTURAL and not k.split('.')[-1][:1].isupper()})


def body_lines(mod):
    lines = mod['main'].script().splitlines()
    start = next(i for i, l in enumerate(lines) if 'R.dataflow()' in l)
    return lines[start + 1:]


def block_excerpt(mod, this_block, next_block):
    # Lines from the first use of this block's parameters up to the first use of the next block's.
    body = body_lines(mod)
    a = next(i for i, l in enumerate(body) if this_block in l)
    b = next(i for i, l in enumerate(body) if next_block in l)
    return body[a:b]


ex_r = block_excerpt(mod_r, 'layer1_0_', 'layer1_1_')
ex_g = block_excerpt(mod_g, '_h_0_', '_h_1_')
dump('ir/resnet18_relax_block_layer1_0.py', '\n'.join(ex_r))
dump('ir/gpt2_relax_block_h0.py', '\n'.join(ex_g))
rh, gh = relax_histogram(mod_r), relax_histogram(mod_g)
blk_hist_g = collections.Counter(c for l in ex_g for c in CALL_RE.findall(l)
                                 if c not in STRUCTURAL and not c.split('.')[-1][:1].isupper())
blk_hist_r = collections.Counter(c for l in ex_r for c in CALL_RE.findall(l)
                                 if c not in STRUCTURAL and not c.split('.')[-1][:1].isupper())
save('T2.1', {'resnet18_relax_ops': sum(rh.values()), 'gpt2_relax_ops': sum(gh.values()),
              'resnet18_hist': dict(rh.most_common()), 'gpt2_hist': dict(gh.most_common()),
              'resnet18_block_ops': sum(blk_hist_r.values()), 'resnet18_block_hist': dict(blk_hist_r),
              'gpt2_block_ops': sum(blk_hist_g.values()), 'gpt2_block_hist': dict(blk_hist_g),
              'resnet18_num_params': len(params_r), 'gpt2_num_params': len(params_g)})
print('\n'.join(ex_r))
print('\n'.join(ex_g[:80]))
report('T2.1 Relax vs core-ATen operator counts', md_table(
    ['model', 'core ATen nodes (T1.1)', 'Relax ops in main', 'ops in one block (Relax)', 'ops in one block (core ATen)'],
    [['resnet18', t1['resnet18']['nodes_core_aten'], sum(rh.values()), sum(blk_hist_r.values()), '-'],
     ['gpt2', t1['gpt2']['nodes_core_aten'], sum(gh.values()), sum(blk_hist_g.values()),
      RES['T1.1_gpt2_block']['block_nodes']]]))
report('T2.1 Relax operator histogram, ResNet-18', md_table(['Relax op', 'count'], rh.most_common()))
report('T2.1 Relax operator histogram, GPT-2', md_table(['Relax op', 'count'], gh.most_common()))

# %% [markdown]
# ### T2.2 Pass-by-pass lowering and fusion
# `fix_bool_ops` is applied to GPT-2 before the passes (it adds a few `astype` operators to the
# attention-mask code). The five passes are run twice per model: exactly as required, and after
# `DecomposeOpsForInference`, which the built modules use (it turns ResNet-18's `batch_norm` into a
# multiply/add, so each convolution can absorb it; `batch_norm` returns a tuple and blocks fusion otherwise).

# %%
# ===================== T2.2 Passes =====================
def prep_for_inference(mod):
    # What tvm_build's tuning path does before fusion: integer versions of the boolean mask ops,
    # then DecomposeOpsForInference (batch_norm -> multiply/add with the running statistics).
    mod = fix_bool_ops(mod)
    return tvm.transform.Sequential([relax.transform.DecomposeOpsForInference(),
                                     relax.transform.CanonicalizeBindings()])(mod)


FUSED_CALL_RE = re.compile(r'=\s*(?:cls\.)?(\w+)\(')


def fused_calls_in_main(stage_mod):
    # Calls from main to fused Relax functions (printed as `= fused_xxx(...)`).
    relax_fns = {gv.name_hint for gv, f in stage_mod.functions.items()
                 if isinstance(f, relax.Function) and gv.name_hint != 'main'}
    return collections.Counter(n for n in FUSED_CALL_RE.findall(stage_mod['main'].script()) if n in relax_fns)


def pass_table(rows, stages):
    out = []
    for n, c in rows:
        out.append([n, c['relax_ops'], c['call_tir'], sum(fused_calls_in_main(stages[n]).values()), c['primfuncs'],
                    ', '.join('{} x{}'.format(k, v) for k, v in relax_histogram(stages[n]).items()) or '-'])
    return out


mod_g_fixed = fix_bool_ops(mod_g)
runs = {}
for name, mod in [('resnet18', mod_r), ('gpt2', mod_g_fixed)]:
    print('\n' + name + ' (the five passes, as required)')
    runs[name] = run_passes(mod, name)
for name, mod in [('resnet18', mod_r), ('gpt2', mod_g)]:
    print('\n' + name + ' (after DecomposeOpsForInference, as in the built modules)')
    runs[name + '_decomp'] = run_passes(prep_for_inference(mod), name + '_decomp')
fused_r, fused_g = runs['resnet18_decomp'][0], runs['gpt2_decomp'][0]   # the modules that are built in T2.4

CALLTIR_RE = re.compile(r'R\.call_tir\((?:cls\.)?(\w+)')


def fused_groups(stage_mod):
    # Fused Relax functions created by FuseOps -> the PrimFuncs (original operators) they call.
    calls = fused_calls_in_main(stage_mod)
    return {gv.name_hint: {'ops': CALLTIR_RE.findall(f.script()), 'calls_in_main': calls.get(gv.name_hint, 0)}
            for gv, f in stage_mod.functions.items()
            if isinstance(f, relax.Function) and gv.name_hint != 'main'}


def unfused_calls(final_mod, patterns):
    calls = collections.Counter(CALLTIR_RE.findall(final_mod['main'].script()))
    return {k: {'calls': v, 'pattern': patterns.get(k, '?')}
            for k, v in calls.items() if not k.startswith('fused_')}


t22 = {}
for name, (final, rows, stages) in runs.items():
    pats = op_patterns(stages['AnnotateTIROpPattern'])
    groups = fused_groups(stages['FuseOps'])
    t22[name] = {'counts': pass_table(rows, stages), 'op_patterns': pats, 'fused_groups': groups,
                 'unfused_calls': unfused_calls(final, pats), 'kernels_after_fusion': sorted(primfuncs(final))}
    dump('ir/{}_op_patterns.json'.format(name), json.dumps(pats, indent=1))
    dump('ir/{}_fused_groups.json'.format(name), json.dumps(groups, indent=1))
save('T2.2', t22)

for name in runs:
    report('T2.2 pass-by-pass counts, ' + name, md_table(
        ['stage', 'high-level Relax ops in main', 'R.call_tir sites', 'calls to fused functions', 'PrimFuncs in module',
         'high-level ops remaining'], t22[name]['counts']))
for name in ['gpt2', 'resnet18_decomp']:
    grp = sorted(t22[name]['fused_groups'].items(), key=lambda kv: (-kv[1]['calls_in_main'], -len(kv[1]['ops'])))
    report('T2.2 {} fused groups (FuseOps): constituent operators'.format(name), md_table(
        ['fused function', 'original PrimFuncs (op pattern)', 'calls in main'],
        [[k, ', '.join('{} ({})'.format(o, t22[name]['op_patterns'].get(o, '?')) for o in v['ops']), v['calls_in_main']]
         for k, v in grp]))
for name in runs:
    report('T2.2 {} operators left unfused after FuseTIR'.format(name), md_table(
        ['PrimFunc', 'call sites', 'op pattern'],
        [[k, v['calls'], v['pattern']] for k, v in sorted(t22[name]['unfused_calls'].items(), key=lambda kv: -kv[1]['calls'])]))
pat_hist = collections.Counter(t22['gpt2']['op_patterns'].values())
report('T2.2 GPT-2 operator patterns (AnnotateTIROpPattern)', md_table(['pattern', 'PrimFuncs'], pat_hist.most_common()))

# %% [markdown]
# ### T2.3 From TensorIR to generated code (part 1: TensorIR)
# One fused kernel per model: a ResNet-18 layer1 3x3 convolution (64 -> 64 channels, 56x56) fused with its
# decomposed batch norm, and GPT-2's MLP up-projection (128x768 @ 768x3072 matmul fused with its bias). The code comparison
# (unscheduled vs. MetaSchedule-tuned) follows after the tuned builds in T2.4.

# %%
# ===================== T2.3a TensorIR of the selected kernels =====================
# Kernels are picked from the module that is actually compiled (prep_for_inference + the 'zero' fusion
# pipeline, which also runs FoldConstant), so the same names exist in the unscheduled, DLight and tuned builds.
def kernel_shapes(f):
    return [list(map(int, b.shape)) for b in f.buffer_map.values()]


builds = {}
for name, mod in [('resnet18', mod_r), ('gpt2', mod_g)]:
    ex, _, built = tvm_build(prep_for_inference(mod), dlight=False)
    builds[(name, 'unscheduled')] = (ex, built)
built_r, built_g = builds[('resnet18', 'unscheduled')][1], builds[('gpt2', 'unscheduled')][1]
# ResNet-18: a layer1 3x3 conv (64 -> 64 channels, 56x56) with its folded batch norm and ReLU
conv_cands = [n for n in primfuncs(built_r) if 'conv2d' in n and [64, 64, 3, 3] in kernel_shapes(built_r[n])]
K_R = sorted(conv_cands, key=lambda n: ('relu' not in n, 'add3' in n, len(n)))[0]
# GPT-2: the MLP up-projection (c_fc, 768 -> 3072, with its bias). The GELU is NOT in the same kernel:
# Conv1D's `view` back to 3-D (an Injective reshape) separates the matmul from the GELU chain.
mm = [n for n in primfuncs(built_g) if 'matmul' in n and [768, 3072] in kernel_shapes(built_g[n])]
K_G = mm[0] if mm else max((n for n in primfuncs(built_g) if 'matmul' in n), key=len)
for tag, mod, k in [('resnet18', built_r, K_R), ('gpt2', built_g, K_G)]:
    txt = mod[k].script()
    dump('ir/{}_kernel_{}_tensorir.py'.format(tag, k), txt)
    print('=' * 20, tag, k, kernel_shapes(mod[k]))
    print(txt)
save('T2.3_kernels', {'resnet18': K_R, 'gpt2': K_G,
                      'resnet18_buffers': kernel_shapes(built_r[K_R]), 'gpt2_buffers': kernel_shapes(built_g[K_G])})

# %% [markdown]
# ### T2.4 Build, verify and profile
#
# Builds:
# 1. **fused + DLight**, the minimum schedule.
# 2. **unscheduled** (fused, `dlight=False`), used for the code comparison in T2.3.
#
# Builds 1 and 2 start from `prep_for_inference(mod)`, the same front end the MetaSchedule path uses,
# so all three builds contain the same fused kernels.
# 3. **MetaSchedule** with the fixed budget: conv2d/matmul tasks only, 32 trials per task
#    (ResNet-18: 512 trials, GPT-2: 224 trials), then DLight for the remaining kernels.
#    Tuning records go to `WORK/tuning/<model>`; a `DONE.json` marker records the tuning time,
#    and a later run rebuilds from the records in seconds (`tune_trials=0`).
#
# Timing rules: 10 warm-up + 20 timed runs, median. Exception: builds
# slower than 1 s per inference (GPT-2 without tuning) use 2 warm-up + 5 timed runs.

# %%
# ===================== T2.4 Correctness helpers and PyTorch baseline =====================
N_CHECK = 20
with torch.no_grad():
    torch_logits_img = resnet(torch.from_numpy(images[:N_CHECK].copy())).numpy()
    torch_logits_txt = gpt2(x_ids).numpy()[0]


def check_resnet(run1):
    outs = np.concatenate([run1(images[i:i + 1]) for i in range(N_CHECK)])
    return {'max_abs_logit_err': float(np.abs(outs - torch_logits_img).max()),
            'top1_agreement': '{}/{}'.format(int((outs.argmax(1) == torch_logits_img.argmax(1)).sum()), N_CHECK)}


def check_gpt2(run1):
    out = run1(windows[:1])[0]
    return {'max_abs_logit_err': float(np.abs(out - torch_logits_txt).max()),
            'argmax_agreement': '{}/{}'.format(int((out.argmax(-1) == torch_logits_txt.argmax(-1)).sum()), out.shape[0])}


def timed(fn, slow=False):
    return bench(fn, warmup=2, runs=5) if slow else bench(fn)


if 'T2.4_pytorch' not in RES:
    with torch.no_grad():
        pt = {'resnet18': timed(lambda: resnet(x_img)), 'gpt2': timed(lambda: gpt2(x_ids)),
              'torch_threads': torch.get_num_threads()}
    save('T2.4_pytorch', pt)
print('PyTorch eager:', RES['T2.4_pytorch'])


def tvm_runner(ex, params):
    vm, args = tvm_vm(ex, [x_img.numpy()], params)  # placeholder input replaced per call
    dev = tvm.cpu()

    def run1(x):
        args[0] = tvm_tensor(np.ascontiguousarray(x), dev)
        return to_numpy(vm['main'](*args))
    return vm, args, run1


# %%
# ===================== T2.4 Build 1: fused + DLight (untuned) =====================
for name, mod, params, slow in [('resnet18', mod_r, params_r, False), ('gpt2', mod_g, params_g, True)]:
    ex, t_c, built = tvm_build(prep_for_inference(mod))
    builds[(name, 'dlight')] = (ex, built)
    key = 'T2.4_{}_dlight'.format(name)
    if key not in RES:
        vm, args, run1 = tvm_runner(ex, params)
        if name == 'gpt2':
            args[0] = tvm_tensor(x_ids.numpy(), tvm.cpu())
            corr = check_gpt2(run1)
        else:
            args[0] = tvm_tensor(x_img.numpy(), tvm.cpu())
            corr = check_resnet(run1)
        lat = timed(lambda: vm['main'](*args), slow=slow)
        save(key, {'compile_s': t_c, 'latency': lat, 'correctness': corr,
                   'timing_rule': '2 warm-up + 5 runs' if slow else '10 warm-up + 20 runs',
                   'schedule': schedule_report(built)})
    print(name, 'fused + DLight:', {k: v for k, v in RES[key].items() if k != 'schedule'})

# %%
# ===================== T2.4 Build 3: MetaSchedule tuning =====================
TUNE = {'resnet18': dict(tune_trials=512, trials_per_task=32, tune_ops=['conv2d', 'matmul']),
        'gpt2': dict(tune_trials=224, trials_per_task=32, tune_ops=['matmul'])}
if TEST_MODE:  # offline smoke test only: tune two tasks with 2 trials each
    TUNE = {k: dict(v, tune_trials=4, trials_per_task=2) for k, v in TUNE.items()}


def tuned_build(name, mod):
    d = WORK / 'tuning' / name
    done = d / 'DONE.json'
    if not done.exists():
        shutil.rmtree(d, ignore_errors=True)
        print('Tuning {} with {} ...'.format(name, TUNE[name]))
        t0 = time.perf_counter()
        tvm_build(mod, tune_dir=d, **TUNE[name])
        tune_s = time.perf_counter() - t0
        done.write_text(json.dumps({'tune_plus_build_s': tune_s, **TUNE[name],
                                    'finished': time.strftime('%Y-%m-%d %H:%M:%S')}))
        print('  tuned in {:.0f} s; records in {}  <-- download WORK/tuning now'.format(tune_s, d))
    ex, t_build, built = tvm_build(mod, tune_dir=d, tune_trials=0)  # rebuild from the records
    return ex, built, json.loads(done.read_text()), t_build


for name, mod in [('gpt2', mod_g), ('resnet18', mod_r)]:  # GPT-2 first: it is shorter
    ex, built, info, t_build = tuned_build(name, mod)
    builds[(name, 'tuned')] = (ex, built)
    wl = WORK / 'tuning' / name / 'database_workload.json'  # one JSON line per tuned task
    n_tasks = len(wl.read_text().strip().splitlines()) if wl.exists() else None
    save('T2.4_{}_tuning'.format(name), {**info, 'rebuild_from_records_s': t_build, 'tuned_tasks_in_db': n_tasks,
                                          'schedule': schedule_report(built)})
    print(name, RES['T2.4_{}_tuning'.format(name)])

# %%
# ===================== T2.4 Correctness, latency and profile of the tuned builds =====================
def top_kernels(rows, n=5):
    kernels = [r for r in rows if not r[0].startswith('vm.builtin')]
    total = sum(r[1] for r in kernels)
    heavy = sum(r[1] for r in kernels if 'conv2d' in r[0] or 'matmul' in r[0])
    return kernels[:n], total, heavy / total


for name, params in [('resnet18', params_r), ('gpt2', params_g)]:
    ex, built = builds[(name, 'tuned')]
    key = 'T2.4_{}_tuned'.format(name)
    if key not in RES:
        vm, args, run1 = tvm_runner(ex, params)
        corr = check_gpt2(run1) if name == 'gpt2' else check_resnet(run1)
        args[0] = tvm_tensor((x_ids if name == 'gpt2' else x_img).numpy(), tvm.cpu())
        lat = timed(lambda: vm['main'](*args))
        prof = profile_vm(ex, [(x_ids if name == 'gpt2' else x_img).numpy()], params)
        dump('logs/tvm_profile_{}_tuned.txt'.format(name),
             '\n'.join('{}\t{:.4f} ms\t{} calls'.format(*r) for r in prof))
        top, total, frac = top_kernels(prof)
        save(key, {'latency': lat, 'correctness': corr, 'profile_top5': top,
                   'kernel_total_ms': total, 'conv_matmul_fraction': frac})
    r = RES[key]
    print(name, 'tuned:', r['latency'], r['correctness'])
    print_profile(json.loads(json.dumps([[a, b, c] for a, b, c in r['profile_top5']])))
    print('conv/matmul share of kernel time: {:.1%}'.format(r['conv_matmul_fraction']))

# Profile of the DLight build too (what the tuner was pointed at). GPT-2 DLight: 1 warm-up, 3 runs.
for name, params in [('resnet18', params_r), ('gpt2', params_g)]:
    key = 'T2.4_{}_dlight_profile'.format(name)
    if key not in RES:
        ex, _ = builds[(name, 'dlight')]
        slow = name == 'gpt2'
        prof = profile_vm(ex, [(x_ids if slow else x_img).numpy()], params,
                          runs=3 if slow else 20, warmup=1 if slow else 5)
        dump('logs/tvm_profile_{}_dlight.txt'.format(name),
             '\n'.join('{}\t{:.4f} ms\t{} calls'.format(*r) for r in prof))
        top, total, frac = top_kernels(prof)
        save(key, {'profile_top5': top, 'kernel_total_ms': total, 'conv_matmul_fraction': frac})

pt = RES['T2.4_pytorch']
lat_rows, corr_rows = [], []
for name in ['resnet18', 'gpt2']:
    d, tu = RES['T2.4_{}_dlight'.format(name)], RES['T2.4_{}_tuned'.format(name)]
    ti = RES['T2.4_{}_tuning'.format(name)]
    lat_rows.append([name, '{:.2f}'.format(pt[name]['median_ms']), '{:.2f}'.format(d['latency']['median_ms']),
                     '{:.2f}'.format(tu['latency']['median_ms']), '{:.1f}'.format(d['compile_s']),
                     '{:.0f}'.format(ti['tune_plus_build_s']), '{:.1f}'.format(ti['rebuild_from_records_s'])])
    for variant, rr in [('fused + DLight', d), ('MetaSchedule', tu)]:
        corr_rows.append([name, variant] + ['{:.2e}'.format(v) if isinstance(v, float) else v for v in rr['correctness'].values()])
report('T2.4 latency (2 threads, batch 1, median)', md_table(
    ['model', 'PyTorch eager (ms)', 'TVM fused+DLight (ms)', 'TVM MetaSchedule (ms)',
     'DLight compile (s)', 'tuning + build (s)', 'rebuild from records (s)'], lat_rows)
    + '\n\nGPT-2 fused+DLight was timed with 2 warm-up + 5 runs (> 1 s per inference); everything else 10 + 20.')
report('T2.4 correctness vs PyTorch', md_table(['model', 'build', 'max abs logit error', 'top-1 / argmax agreement'], corr_rows))
for name in ['resnet18', 'gpt2']:
    for variant in ['tuned', 'dlight_profile']:
        r = RES['T2.4_{}_{}'.format(name, variant)]
        report('T2.4 {} five most expensive kernels ({})'.format(name, variant), md_table(
            ['kernel', 'ms/run', 'calls/run', '% of kernel time'],
            [[k, '{:.3f}'.format(ms), c, '{:.1f}%'.format(100 * ms / r['kernel_total_ms'])] for k, ms, c in r['profile_top5']])
            + '\n\nconv2d/matmul kernels: {:.1%} of {:.2f} ms total kernel time'.format(r['conv_matmul_fraction'], r['kernel_total_ms']))

# %% [markdown]
# ### T2.3 (part 2): generated code, unscheduled vs. scheduled
# For each selected kernel, the cell extracts its assembly and LLVM IR from three builds and counts
# vector registers (`xmm` = 4 floats, `ymm` = 8, `zmm` = 16), FMA instructions, packed (`ps`) vs.
# scalar (`ss`) arithmetic, and `TVMBackendParallelLaunch` calls. It also times the kernel in each build.

# %%
# ===================== T2.3b Generated code =====================
ASM_FUNC_RE = r'(?ms)^({0}[\w.]*):\s*$.*?(?=^\.Lfunc_end\d+:)'
LL_FUNC_RE = r'(?ms)^define [^\n]*@"?({0}[\w.]*)"?\(.*?^\}}'
CODE_MARKERS = dict(MARKERS, **{'packed_ps': r'\bv?\w+ps\b', 'scalar_ss': r'\bv?\w+ss\b'})


def kernel_code(ex, kernel):
    src = dump_sources(ex)
    asm = ''.join(s for (i, k, f), s in src.items() if f == 'asm')
    ll = ''.join(s for (i, k, f), s in src.items() if f == 'll')
    a = '\n'.join(m.group(0) for m in re.finditer(ASM_FUNC_RE.format(re.escape(kernel)), asm))
    l = '\n'.join(m.group(0) for m in re.finditer(LL_FUNC_RE.format(re.escape(kernel)), ll))
    return a, l


def kernel_ms(ex, params, inp, kernel, slow):
    prof = profile_vm(ex, [inp], params, runs=3 if slow else 20, warmup=1 if slow else 5)
    return sum(ms for n, ms, c in prof if n == kernel), sum(c for n, ms, c in prof if n == kernel)


t23 = RES.get('T2.3_code', {})
for name, params, kernel in [('resnet18', params_r, K_R), ('gpt2', params_g, K_G)]:
    inp = (x_ids if name == 'gpt2' else x_img).numpy()
    for variant in ['unscheduled', 'dlight', 'tuned']:
        key = '{}/{}'.format(name, variant)
        ex, built = builds[(name, variant)]
        if kernel not in primfuncs(built):
            print('{}: kernel {} not in the {} build; skipped'.format(name, kernel, variant))
            continue
        asm, ll = kernel_code(ex, kernel)
        dump('ir/{}_{}_{}.s'.format(name, kernel, variant), asm)
        dump('ir/{}_{}_{}.ll'.format(name, kernel, variant), ll)
        dump('ir/{}_{}_{}_scheduled_tir.py'.format(name, kernel, variant), built[kernel].script())
        if key not in t23:
            ms, calls = kernel_ms(ex, params, inp, kernel, slow=(name == 'gpt2' and variant != 'tuned'))
            counts = {k: len(re.findall(p, asm)) for k, p in CODE_MARKERS.items()}
            vec_types = collections.Counter(re.findall(r'<(\d+) x float>', ll))
            t23[key] = {'kernel_ms_per_call': ms / max(calls, 1), 'calls': calls, 'asm_lines': asm.count('\n'),
                        'asm_counts': counts, 'llvm_vector_types': dict(vec_types),
                        'vector_insns': dict(collections.Counter(
                            re.findall(r'^\s+(v\w+ps|vfmadd\w+|vbroadcast\w+|vpermps|vmovup\w+)\b', asm, re.M)).most_common(8))}
            save('T2.3_code', t23)
        print(key, t23[key])
rows = []
for name, kernel in [('resnet18', K_R), ('gpt2', K_G)]:
    for variant in ['unscheduled', 'dlight', 'tuned']:
        r = t23.get('{}/{}'.format(name, variant))
        if r is None:
            continue
        c = r['asm_counts']
        rows.append([name + ' ' + kernel[:28], variant, '{:.3f}'.format(r['kernel_ms_per_call']), r['asm_lines'],
                     c['xmm'], c['ymm'], c['zmm'], c['vfmadd'], c['packed_ps'], c['scalar_ss'], c['ParallelLaunch']])
report('T2.3 selected kernels: generated code and latency (host target {})'.format(TARGET), md_table(
    ['kernel', 'build', 'ms/call', 'asm lines', 'xmm', 'ymm', 'zmm', 'vfmadd', 'packed *ps', 'scalar *ss', 'ParallelLaunch'], rows))
save('T2_target', str(TARGET))

# %%
# ===================== Package this session's outputs =====================
def make_zip():
    # Everything under WORK except files > 50 MB (size limit) and model binaries.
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
    print('Wrote {} ({:.1f} MB). Skipped (too large, rebuild with the README commands):'.format(
        out, out.stat().st_size / 1e6))
    print('\n'.join('  ' + s for s in skipped) or '  none')
    return out


make_zip()
