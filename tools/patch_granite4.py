"""Give granite its embedding and logit scales on the generic paths.

Granite 4.1 is a dense llama-style block, so it runs `Engine::forward` and the
batched prefill paths, not `forward_qwen35`. Only `forward_qwen35` applied the
embedding scale and only the deepseek/qwen35 heads applied the logit scale, so
granite ran with a 12x-small embedding and undivided logits.

Run from the project root.
"""
import io
import re

HP = 'src/vm/engine.h'
CP = 'src/vm/engine.cpp'

EMBED_DECL = '    void embed_row(u32 token, f32* dst);'
EMBED_DEF = '''// Token embedding into `dst`, with the granite embedding scale (12x) applied.
// A no-op for every other family, whose scale is 1.0.
void Engine::embed_row(u32 token, f32* dst) {
    const u8* row =
        static_cast<const u8*>(tok_embd_.p) + static_cast<u64>(token) * tok_embd_.row_bytes();
    kern::dequant_row(tok_embd_.t, row, dst, cfg_.n_embd);
    if (cfg_.granite_embed_scale != 1.0f) kern::vec_scale(dst, cfg_.granite_embed_scale, cfg_.n_embd);
}
'''


def main() -> None:
    with io.open(HP, encoding='utf-8', newline='') as f:
        h = f.read()
    nl = '\r\n' if '\r\n' in h else '\n'
    assert 'embed_row' not in h, 'header already patched'
    anchor = '    void logit_scale_apply();'
    assert h.count(anchor) == 1
    h = h.replace(anchor, anchor + nl + EMBED_DECL, 1)
    with io.open(HP, 'w', encoding='utf-8', newline='') as f:
        f.write(h)

    with io.open(CP, encoding='utf-8', newline='') as f:
        s = f.read()
    nl = '\r\n' if '\r\n' in s else '\n'

    anchor = 'void Engine::logit_scale_apply() {'
    assert s.count(anchor) == 1
    s = s.replace(anchor, EMBED_DEF.replace('\n', nl) + nl + anchor, 1)

    # Embedding sites: each dequant_row into an activation buffer becomes embed_row.
    sites = [
        ('kern::dequant_row(tok_embd_.t, row, x_, cfg_.n_embd);\n    if (cfg_.granite_embed_scale',
         None),
    ]
    # a) single-token forward and elsewhere: skip the one that already scales
    pat_a = re.compile(r'kern::dequant_row\(tok_embd_\.t, row, x_, cfg_\.n_embd\);'
                       r'(?!\r?\n\s*if \(cfg_\.granite_embed_scale)')
    s, n_a = pat_a.subn('embed_row(token, x_);', s)

    # b..e) the batched and layered paths loop over token ids
    pats = [
        (re.compile(r'kern::dequant_row\(tok_embd_\.t, row, x_ \+ static_cast<u64>\(t\) \* cfg_\.n_embd, cfg_\.n_embd\);'),
         'embed_row(ids[t], x_ + static_cast<u64>(t) * cfg_.n_embd);'),
        (re.compile(r'kern::dequant_row\(tok_embd_\.t, row, x_ \+ static_cast<u64>\(t\) \* eN, eN\);'),
         'embed_row(ids[t], x_ + static_cast<u64>(t) * eN);'),
        (re.compile(r'kern::dequant_row\(tok_embd_\.t, row, xt, cfg_\.n_embd\);'),
         'embed_row(ids[t], xt);'),
        (re.compile(r'kern::dequant_row\(tok_embd_\.t, row, lay_rows_\.data\(\) \+ static_cast<u64>\(t\) \* eN, eN\);'),
         'embed_row(ids[t], lay_rows_.data() + static_cast<u64>(t) * eN);'),
    ]
    counts = [n_a]
    for pat, rep in pats:
        s, n = pat.subn(rep, s)
        counts.append(n)

    # Logits: divide by the file's logit scale where the head is not already scaled.
    head_pat = re.compile(
        r'gemv\(out_w_\.t, out_w_\.p, xb_, logits_, cfg_\.n_vocab, cfg_\.n_embd\);(?!\r?\n\s*logit_scale_apply\(\);)')
    s, n_head = head_pat.subn('gemv(out_w_.t, out_w_.p, xb_, logits_, cfg_.n_vocab, cfg_.n_embd);'
                              + nl + '        logit_scale_apply();', s)
    counts.append(n_head)

    with io.open(CP, 'w', encoding='utf-8', newline='') as f:
        f.write(s)
    print('embed_row sites:', counts[:-1], 'logit heads:', n_head)


main()
