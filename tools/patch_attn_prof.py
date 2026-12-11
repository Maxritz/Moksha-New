import io

p = 'src/vm/engine.cpp'
s = io.open(p, encoding='utf-8', newline='').read()

prof = '''// Attention wall-clock probe: MOKSHA_ATTN_PROF=1 prints the total time spent in
// the attention dispatches when the process exits. Diagnostic only.
struct AttnProf {
    double t_pre = 0.0, t_dec = 0.0;
    unsigned long long n_pre = 0, n_dec = 0;
    ~AttnProf() {
        if (!std::getenv("MOKSHA_ATTN_PROF")) return;
        std::fprintf(stderr, "attn prof: prefill %.3f s in %llu calls, decode %.3f s in %llu calls\\n",
                     t_pre, n_pre, t_dec, n_dec);
    }
};
AttnProf g_attn_prof;

'''
anchor = 'struct BlockAttnCtx {'
assert s.count(anchor) == 1
s = s.replace(anchor, prof.replace('\n', '\r\n') + anchor, 1)

old = '''    const u32 nkv = cfg_.n_head_kv ? cfg_.n_head_kv : cfg_.n_head;\r
    // Long prompts take the blocked kernel'''
assert s.count(old) == 1
new = '''    const u32 nkv = cfg_.n_head_kv ? cfg_.n_head_kv : cfg_.n_head;\r
    const bool attn_prof = std::getenv("MOKSHA_ATTN_PROF") != nullptr;\r
    const double attn_t0 = attn_prof ? now_s() : 0.0;\r
    // Long prompts take the blocked kernel'''
s = s.replace(old, new, 1)

old2 = '''        pool_.run(attn_block_task, &bc, blocks * nkv);\r
        return;'''
assert s.count(old2) == 1
s = s.replace(old2, '''        pool_.run(attn_block_task, &bc, blocks * nkv);\r
        if (attn_prof) { g_attn_prof.t_pre += now_s() - attn_t0; ++g_attn_prof.n_pre; }\r
        return;''', 1)

old3 = '''    pool_.run(attn_batch_task, &c, nt * nkv);'''
assert s.count(old3) == 1
s = s.replace(old3, '''    pool_.run(attn_batch_task, &c, nt * nkv);\r
    if (attn_prof) { g_attn_prof.t_pre += now_s() - attn_t0; ++g_attn_prof.n_pre; }''', 1)

io.open(p, 'w', encoding='utf-8', newline='').write(s)
print('attn prof wired')
