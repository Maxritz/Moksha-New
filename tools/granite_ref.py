"""Numpy reference forward pass for a Granite GGUF file.

Reads only Q8_0 / F32 tensors (the file in use has no other type), runs the
Granite 4.1 dense block in float32 and prints a summary per stage so the C++
engine's own stage numbers can be compared against it.

usage: granite_ref.py FILE --ids 1,2,3 [--rope norm|neox] [--head tied|out]
"""
import argparse
import struct
import sys

import numpy as np

T_F32, T_F16, T_Q4_0, T_Q4_1, T_Q5_0, T_Q5_1, T_Q8_0 = 0, 1, 2, 3, 6, 7, 8


class Gguf:
    def __init__(self, path):
        self.f = open(path, 'rb')
        f = self.f
        assert f.read(4) == b'GGUF'
        (self.ver,) = struct.unpack('<I', f.read(4))
        (self.n_tensors,) = struct.unpack('<Q', f.read(8))
        (self.n_kv,) = struct.unpack('<Q', f.read(8))
        self.meta = {}
        self.alignment = 32
        for _ in range(self.n_kv):
            k = self._str()
            v = self._val()
            self.meta[k] = v
        if 'general.alignment' in self.meta:
            self.alignment = int(self.meta['general.alignment'])
        self.tensors = {}
        for _ in range(self.n_tensors):
            name = self._str()
            (nd,) = struct.unpack('<I', f.read(4))
            dims = struct.unpack('<%dQ' % nd, f.read(8 * nd))
            (tt,) = struct.unpack('<I', f.read(4))
            (off,) = struct.unpack('<Q', f.read(8))
            self.tensors[name] = (dims, tt, off)
        pos = f.tell()
        self.data0 = pos + ((-pos) % self.alignment)

    def _str(self):
        (n,) = struct.unpack('<Q', self.f.read(8))
        return self.f.read(n).decode('utf-8', 'replace')

    def _val(self, tt=None):
        if tt is None:
            (tt,) = struct.unpack('<I', self.f.read(4))
        simple = {0: '<B', 1: '<b', 2: '<H', 3: '<h', 4: '<I', 5: '<i', 6: '<f',
                  7: '<B', 10: '<Q', 11: '<q', 12: '<d'}
        if tt == 8:
            return self._str()
        if tt == 9:
            (it,) = struct.unpack('<I', self.f.read(4))
            (n,) = struct.unpack('<Q', self.f.read(8))
            return [self._val(it) for _ in range(n)]
        if tt in simple:
            fmt = simple[tt]
            return struct.unpack(fmt, self.f.read(struct.calcsize(fmt)))[0]
        raise ValueError('kv type %d' % tt)

    def tensor(self, name):
        dims, tt, off = self.tensors[name]
        n = 1
        for d in dims:
            n *= d
        self.f.seek(self.data0 + off)
        if tt == T_F32:
            a = np.frombuffer(self.f.read(4 * n), dtype=np.float32).copy()
        elif tt == T_F16:
            a = np.frombuffer(self.f.read(2 * n), dtype=np.float16).astype(np.float32)
        elif tt == T_Q8_0:
            nb = n // 32
            raw = np.frombuffer(self.f.read(34 * nb), dtype=np.uint8).reshape(nb, 34)
            d = raw[:, :2].copy().view(np.float16).astype(np.float32).reshape(nb, 1)
            q = raw[:, 2:].copy().view(np.int8).astype(np.float32)
            a = (q * d).reshape(-1)
        else:
            raise ValueError('tensor %s type %d not handled' % (name, tt))
        return a.reshape(tuple(reversed(dims)))


def rmsnorm(x, w, eps):
    s = np.mean(x * x, dtype=np.float64)
    return (x / np.sqrt(s + eps)).astype(np.float32) * w


def rope(v, pos, theta, pairing):
    # v: [heads, hd]
    hd = v.shape[1]
    half = hd // 2
    inv = theta ** (-np.arange(half, dtype=np.float64) / half)
    ang = pos * inv
    cos = np.cos(ang).astype(np.float32)
    sin = np.sin(ang).astype(np.float32)
    out = v.copy()
    if pairing == 'norm':
        a = v[:, 0::2].copy()
        b = v[:, 1::2].copy()
        out[:, 0::2] = a * cos - b * sin
        out[:, 1::2] = a * sin + b * cos
    else:
        a = v[:, :half].copy()
        b = v[:, half:].copy()
        out[:, :half] = a * cos - b * sin
        out[:, half:] = a * sin + b * cos
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('model')
    ap.add_argument('--ids', required=True)
    ap.add_argument('--rope', default='norm', choices=['norm', 'neox'])
    ap.add_argument('--atol', type=float, default=0.0)
    a = ap.parse_args()
    ids = [int(x) for x in a.ids.split(',') if x != '']

    g = Gguf(a.model)
    m = g.meta
    nl = int(m['granite.block_count'])
    ne = int(m['granite.embedding_length'])
    nh = int(m['granite.attention.head_count'])
    nkv = int(m['granite.attention.head_count_kv'])
    ff = int(m['granite.feed_forward_length'])
    eps = float(m['granite.attention.layer_norm_rms_epsilon'])
    theta = float(m['granite.rope.freq_base'])
    attn_scale = float(m.get('granite.attention.scale', 0.0)) or 1.0 / np.sqrt(ne // nh)
    emb_scale = float(m.get('granite.embedding_scale', 1.0))
    resid_scale = float(m.get('granite.residual_scale', 1.0))
    logit_scale = float(m.get('granite.logit_scale', 1.0))
    hd = ne // nh
    rep = nh // nkv
    print('meta: L=%d ne=%d nh=%d nkv=%d hd=%d ff=%d eps=%.3g theta=%.3g '
          'attn=%.6g emb=%.4g resid=%.4g logit=%.4g rope=%s'
          % (nl, ne, nh, nkv, hd, ff, eps, theta, attn_scale, emb_scale, resid_scale,
             logit_scale, a.rope))

    tok = g.tensor('token_embd.weight')
    out_norm = g.tensor('output_norm.weight')
    head = g.tensor('output.weight') if 'output.weight' in g.tensors else tok

    def stage(tag, x):
        print('  %-22s mean %+.6f std %.6f | %+.4f %+.4f %+.4f'
              % (tag, float(np.mean(x)), float(np.std(x)), x[0], x[1], x[2]))

    t = len(ids)
    x = tok[ids] * emb_scale  # [t, ne]
    stage('embd', x[-1])
    for L in range(nl):
        pre = 'blk.%d.' % L
        xn = np.stack([rmsnorm(x[i], g.tensor(pre + 'attn_norm.weight'), eps) for i in range(t)])
        wq = g.tensor(pre + 'attn_q.weight')
        wk = g.tensor(pre + 'attn_k.weight')
        wv = g.tensor(pre + 'attn_v.weight')
        wo = g.tensor(pre + 'attn_output.weight')
        q = (xn @ wq.T).reshape(t, nh, hd)
        k = (xn @ wk.T).reshape(t, nkv, hd)
        v = (xn @ wv.T).reshape(t, nkv, hd)
        for i in range(t):
            q[i] = rope(q[i], i, theta, a.rope)
            k[i] = rope(k[i], i, theta, a.rope)
        att = np.zeros((t, nh, hd), dtype=np.float32)
        for i in range(t):
            for h in range(nh):
                kv = h // rep
                s = (k[:i + 1, kv] @ q[i, h]) * attn_scale
                s = s - s.max()
                p = np.exp(s)
                p /= p.sum()
                att[i, h] = p @ v[:i + 1, kv]
        if L == 0:
            stage('L0 attn_norm', xn[-1])
            stage('L0 q', q[-1].reshape(-1))
            stage('L0 attn_out', att[-1].reshape(-1))
        o = att.reshape(t, ne) @ wo.T
        x = x + o * resid_scale
        if L == 0:
            stage('L0 after attn', x[-1])
        xn = np.stack([rmsnorm(x[i], g.tensor(pre + 'ffn_norm.weight'), eps) for i in range(t)])
        wg = g.tensor(pre + 'ffn_gate.weight')
        wu = g.tensor(pre + 'ffn_up.weight')
        wd = g.tensor(pre + 'ffn_down.weight')
        gu = xn @ wg.T
        uu = xn @ wu.T
        act = (gu / (1.0 + np.exp(-gu))) * uu
        down = act @ wd.T
        x = x + down * resid_scale
        if L == 0:
            stage('L0 ff', down[-1])
            stage('L0 out', x[-1])
    xn = rmsnorm(x[-1], out_norm, eps)
    stage('final_norm', xn)
    logits = (head @ xn) / logit_scale
    stage('logits', logits)
    order = np.argsort(-logits)[:10]
    print('top-10 ids:', [int(i) for i in order])
    print('top-10 val:', ['%.4f' % logits[i] for i in order])


if __name__ == '__main__':
    sys.exit(main())
