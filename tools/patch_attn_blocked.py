import io, re

p = 'src/vm/engine.cpp'
s = io.open(p, encoding='utf-8', newline='').read()

kernel = r'''
// Blocked prefill attention with an online softmax. One task owns a block of
// query tokens for one KV head. attn_batch_task reads every K/V row once per
// query token; here a row is read once per block, so the KV bytes and (on a
// compressed cache) the dequant calls both fall by the block size. That
// re-read was the dominant cost of a long-prompt prefill.
struct BlockAttnCtx {
    const f32* bq = nullptr;
    f32* battn = nullptr;
    const KvCache* kv = nullptr;
    u32 kv_slot = 0, pos0 = 0, nt = 0, blk = 8, kc = 64;
    const f32* sinks = nullptr;
    u32 n_head = 0, n_head_kv = 0, hd = 0, n_ctx = 0, swa = 0, q_dim = 0;
    f32 scale = 1.0f;
};

void attn_block_task(void* raw, u32 idx, u32) {
    BlockAttnCtx* c = static_cast<BlockAttnCtx*>(raw);
    const u32 nkv = c->n_head_kv ? c->n_head_kv : c->n_head;
    const u32 rep = c->n_head / nkv;
    const u32 kvh = idx % nkv;
    const u32 tq0 = (idx / nkv) * c->blk;
    if (tq0 >= c->nt) return;
    const u32 tn = std::min(c->blk, c->nt - tq0);
    const u32 hd = c->hd, kc = c->kc;
    const u32 R = tn * rep;  // one row per (token, query head in this kv group)
    if (R == 0 || R > 64 || hd > 256) return;
    const u64 row_stride = static_cast<u64>(nkv) * hd;
    thread_local std::vector<f32> scratch;
    const u64 need = static_cast<u64>(R) * (hd + kc) + static_cast<u64>(kc) * hd;
    if (scratch.size() < need) scratch.resize(need);
    f32* acc = scratch.data();
    f32* sc = acc + static_cast<u64>(R) * hd;
    f32* kbuf = sc + static_cast<u64>(R) * kc;
    f32 mx[64], ls[64];
    for (u32 r = 0; r < R; ++r) {
        mx[r] = c->sinks ? c->sinks[kvh * rep + r % rep] : -INFINITY;
        ls[r] = c->sinks ? 1.0f : 0.0f;
        f32* a = acc + static_cast<u64>(r) * hd;
        for (u32 i = 0; i < hd; ++i) a[i] = 0.0f;
    }
    const u32 nlast = c->pos0 + tq0 + tn;  // keys 0 .. nlast-1 exist
    const u32 k0 = (c->swa && nlast > c->swa) ? (nlast - c->swa) : 0;
    for (u32 ks = k0; ks < nlast; ks += kc) {
        const u32 ke = std::min(nlast, ks + kc);
        const f32* kraw = c->kv->k(c->kv_slot, ks);
        const f32* vraw = c->kv->v(c->kv_slot, ks);
        if (!kraw) {
            for (u32 k = ks; k < ke; ++k)
                c->kv->load_k(c->kv_slot, k, kvh, kbuf + static_cast<u64>(k - ks) * hd);
        }
        // Scores: each K row serves every query row that can see it.
        for (u32 k = ks; k < ke; ++k) {
            const f32* kr = kraw ? kraw + static_cast<u64>(k - ks) * row_stride +
                                       static_cast<u64>(kvh) * hd
                                 : kbuf + static_cast<u64>(k - ks) * hd;
            for (u32 r = 0; r < R; ++r) {
                const u32 t = r / rep;
                if (k >= c->pos0 + tq0 + t + 1) continue;
                const u32 h = kvh * rep + r % rep;
                const f32* q = c->bq + static_cast<u64>(tq0 + t) * c->q_dim +
                               static_cast<u64>(h) * hd;
                sc[static_cast<u64>(r) * kc + (k - ks)] = kern::dot_f32(q, kr, hd) * c->scale;
            }
        }
        for (u32 r = 0; r < R; ++r) {
            const u32 t = r / rep;
            const u32 ke_r = std::min(ke, c->pos0 + tq0 + t + 1);
            if (ke_r <= ks) continue;
            f32* sr = sc + static_cast<u64>(r) * kc;
            f32 m = mx[r];
            for (u32 k = ks; k < ke_r; ++k) m = std::max(m, sr[k - ks]);
            const f32 corr = (mx[r] == -INFINITY) ? 0.0f : std::exp(mx[r] - m);
            f32* a = acc + static_cast<u64>(r) * hd;
            if (corr != 1.0f)
                for (u32 i = 0; i < hd; ++i) a[i] *= corr;
            f32 l = ls[r] * corr;
            for (u32 k = ks; k < ke_r; ++k) {
                const f32 p = std::exp(sr[k - ks] - m);
                l += p;
                const f32* vrow = vraw ? vraw + static_cast<u64>(k - ks) * row_stride +
                                             static_cast<u64>(kvh) * hd
                                       : nullptr;
                if (!vrow) {
                    c->kv->load_v(c->kv_slot, k, kvh, kbuf);
                    vrow = kbuf;
                }
                for (u32 i = 0; i < hd; ++i) a[i] += p * vrow[i];
            }
            mx[r] = m;
            ls[r] = l;
        }
    }
    for (u32 r = 0; r < R; ++r) {
        const u32 t = r / rep;
        const u32 h = kvh * rep + r % rep;
        f32* o = c->battn + static_cast<u64>(tq0 + t) * c->q_dim + static_cast<u64>(h) * hd;
        const f32 inv = ls[r] > 0.0f ? 1.0f / ls[r] : 0.0f;
        const f32* a = acc + static_cast<u64>(r) * hd;
        for (u32 i = 0; i < hd; ++i) o[i] = a[i] * inv;
    }
}

'''

lines = s.split('\n')
idx = next(i for i, ln in enumerate(lines) if ln.rstrip('\r') == '}  // namespace')
lines[idx:idx] = (kernel.replace('\r\n', '\n').strip('\n') + '\n').split('\n')
s = '\n'.join(lines)

old_run = '    const u32 nkv = cfg_.n_head_kv ? cfg_.n_head_kv : cfg_.n_head;\r\n    pool_.run(attn_batch_task, &c, nt * nkv);'
assert s.count(old_run) == 1, 'attention_batch tail'
new_run = '''    const u32 nkv = cfg_.n_head_kv ? cfg_.n_head_kv : cfg_.n_head;\r
    // Long prompts take the blocked kernel: one task per (query block, kv head)\r
    // keeps each K/V row in cache for the whole block instead of re-reading it\r
    // for every token.\r
    const u32 rep = nkv ? cfg_.n_head / nkv : 1;\r
    if (nt >= 32 && cfg_.n_head_dim <= 256 && rep >= 1) {\r
        BlockAttnCtx bc;\r
        bc.bq = bq_;\r
        bc.battn = battn_;\r
        bc.kv = &kv_;\r
        bc.kv_slot = kv_slot;\r
        bc.pos0 = pos0;\r
        bc.nt = nt;\r
        bc.blk = std::max(1u, 16u / (rep ? rep : 1));\r
        bc.kc = 64;\r
        bc.sinks = sinks;\r
        bc.n_head = cfg_.n_head;\r
        bc.n_head_kv = cfg_.n_head_kv;\r
        bc.hd = cfg_.n_head_dim;\r
        bc.n_ctx = n_ctx_;\r
        bc.swa = cfg_.n_swa;\r
        bc.q_dim = q_dim_;\r
        bc.scale = 1.0f / std::sqrt(static_cast<f32>(cfg_.n_head_dim));\r
        const u32 blocks = (nt + bc.blk - 1) / bc.blk;\r
        pool_.run(attn_block_task, &bc, blocks * nkv);\r
        return;\r
    }\r
    pool_.run(attn_batch_task, &c, nt * nkv);'''
s = s.replace(old_run, new_run, 1)
io.open(p, 'w', encoding='utf-8', newline='').write(s)
print('blocked attention wired')
