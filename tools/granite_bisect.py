"""Bisect the Granite graph: run the numpy reference once per candidate bug and
print the top-1 token for each, so the engine's own top-1 can be matched to a
specific wrong operation instead of guessed at.

usage: granite_bisect.py FILE --ids 1,2,3
"""
import argparse
import sys

import numpy as np

sys.path.insert(0, 'tools')
from granite_ref import Gguf, rmsnorm, rope  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('model')
    ap.add_argument('--ids', required=True)
    a = ap.parse_args()
    ids = [int(x) for x in a.ids.split(',') if x != '']

    g = Gguf(a.model)
    m = g.meta
    nl = int(m['granite.block_count'])
    ne = int(m['granite.embedding_length'])
    nh = int(m['granite.attention.head_count'])
    nkv = int(m['granite.attention.head_count_kv'])
    eps = float(m['granite.attention.layer_norm_rms_epsilon'])
    theta = float(m['granite.rope.freq_base'])
    attn_scale = float(m.get('granite.attention.scale', 0.0)) or 1.0 / np.sqrt(ne // nh)
    emb_scale = float(m.get('granite.embedding_scale', 1.0))
    resid_scale = float(m.get('granite.residual_scale', 1.0))
    logit_scale = float(m.get('granite.logit_scale', 1.0))
    hd = ne // nh
    rep = nh // nkv

    print('loading tensors...', flush=True)
    W = {}
    W['tok'] = g.tensor('token_embd.weight')
    W['out_norm'] = g.tensor('output_norm.weight')
    W['head'] = g.tensor('output.weight') if 'output.weight' in g.tensors else W['tok']
    for L in range(nl):
        p = 'blk.%d.' % L
        for k in ('attn_norm', 'attn_q', 'attn_k', 'attn_v', 'attn_output', 'ffn_norm',
                  'ffn_gate', 'ffn_up', 'ffn_down'):
            W['%d.%s' % (L, k)] = g.tensor(p + k + '.weight')
    print('loaded', flush=True)

    def run(name, emb_s=emb_scale, res_s=resid_scale, att_s=attn_scale, log_s=logit_scale,
            rope_mode='norm', kv_map='div', resid_whole=False, head_scale=1.0):
        t = len(ids)
        x = W['tok'][ids] * emb_s
        for L in range(nl):
            xn = np.stack([rmsnorm(x[i], W['%d.attn_norm' % L], eps) for i in range(t)])
            q = (xn @ W['%d.attn_q' % L].T).reshape(t, nh, hd)
            k = (xn @ W['%d.attn_k' % L].T).reshape(t, nkv, hd)
            v = (xn @ W['%d.attn_v' % L].T).reshape(t, nkv, hd)
            for i in range(t):
                q[i] = rope(q[i], i, theta, rope_mode)
                k[i] = rope(k[i], i, theta, rope_mode)
            att = np.zeros((t, nh, hd), dtype=np.float32)
            for i in range(t):
                for h in range(nh):
                    kv = h // rep if kv_map == 'div' else h % nkv
                    s = (k[:i + 1, kv] @ q[i, h]) * att_s
                    s = s - s.max()
                    p = np.exp(s)
                    p /= p.sum()
                    att[i, h] = p @ v[:i + 1, kv]
            o = att.reshape(t, ne) @ W['%d.attn_output' % L].T
            x = (x + o) * res_s if resid_whole else x + o * res_s
            xn = np.stack([rmsnorm(x[i], W['%d.ffn_norm' % L], eps) for i in range(t)])
            gu = xn @ W['%d.ffn_gate' % L].T
            uu = xn @ W['%d.ffn_up' % L].T
            act = (gu / (1.0 + np.exp(-gu))) * uu
            down = act @ W['%d.ffn_down' % L].T
            x = (x + down) * res_s if resid_whole else x + down * res_s
        xn = rmsnorm(x[-1], W['out_norm'], eps)
        logits = (W['head'] @ xn) * head_scale / log_s
        top = np.argsort(-logits)[:5]
        print('%-28s top5 %s  vals %s'
              % (name, [int(i) for i in top], ['%.2f' % logits[i] for i in top]), flush=True)

    run('base')
    run('emb_scale=1', emb_s=1.0)
    run('resid=1', res_s=1.0)
    run('resid on whole stream', resid_whole=True)
    run('attn scale squared', att_s=attn_scale * attn_scale)
    run('attn scale 1/sqrt(hd)', att_s=1.0 / np.sqrt(hd))
    run('logit scale 1', log_s=1.0)
    run('rope neox', rope_mode='neox')
    run('kv head = h % nkv', kv_map='mod')
    run('head scaled by emb', head_scale=emb_scale)


if __name__ == '__main__':
    main()
