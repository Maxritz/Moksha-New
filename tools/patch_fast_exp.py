import io

p = 'src/kernels/kernels.h'
s = io.open(p, encoding='utf-8', newline='').read()
old = 'void softmax_inplace(f32* x, u32 n);\r\nvoid swiglu(f32* out, const f32* gate, const f32* up, u32 n);\r\n}  // namespace box'
assert s.count(old) == 1, 'box decl'
s = s.replace(old, 'void softmax_inplace(f32* x, u32 n);\r\nvoid exp_neg_inplace(f32* x, u32 n);\r\nvoid swiglu(f32* out, const f32* gate, const f32* up, u32 n);\r\n}  // namespace box', 1)
old = 'void softmax_inplace(f32* x, u32 n);\r\nvoid swiglu(f32* out, const f32* gate, const f32* up, u32 n);\r\nvoid swiglu_oai'
assert s.count(old) == 1, 'shared decl'
s = s.replace(old, 'void softmax_inplace(f32* x, u32 n);\r\nvoid exp_neg_inplace(f32* x, u32 n);\r\nvoid swiglu(f32* out, const f32* gate, const f32* up, u32 n);\r\nvoid swiglu_oai', 1)
io.open(p, 'w', encoding='utf-8', newline='').write(s)

p = 'src/kernels/zen3_box.cpp'
s = io.open(p, encoding='utf-8', newline='').read()
anchor = 'MOKSHA_BOX void softmax_inplace(f32* x, u32 n) {\r\n'
assert s.count(anchor) == 1, 'box softmax'
kernel = '''MOKSHA_BOX inline __m256 exp_neg8(__m256 x) {
    x = _mm256_max_ps(x, _mm256_set1_ps(-87.33654f));
    const __m256 n = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.4426950408889634f)),
                                     _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m256 f = _mm256_fnmadd_ps(n, _mm256_set1_ps(0.6931471805599453f), x);
    __m256 p = _mm256_set1_ps(1.0f / 720.0f);
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(1.0f / 120.0f));
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(1.0f / 24.0f));
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(1.0f / 6.0f));
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(0.5f));
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(1.0f));
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(1.0f));
    const __m256i e = _mm256_add_epi32(_mm256_slli_epi32(_mm256_cvtps_epi32(n), 23),
                                       _mm256_set1_epi32(127 << 23));
    return _mm256_mul_ps(p, _mm256_castsi256_ps(e));
}

MOKSHA_BOX void exp_neg_inplace(f32* x, u32 n) {
    if (scalar_math()) {
        for (u32 i = 0; i < n; ++i) x[i] = std::exp(x[i]);
        return;
    }
    u32 i = 0;
    for (; i + 8 <= n; i += 8) _mm256_storeu_ps(x + i, exp_neg8(_mm256_loadu_ps(x + i)));
    for (; i < n; ++i) x[i] = std::exp(x[i]);
}

'''
s = s.replace(anchor, kernel.replace('\n', '\r\n') + anchor, 1)
old_exp = '''    f32 mx = hmax256(vmax); for (; i < n; ++i) mx = x[i] > mx ? x[i] : mx;\r
    for (i = 0; i < n; ++i) x[i] = std::exp(x[i] - mx);\r
    __m256 acc = _mm256_setzero_ps();'''
assert s.count(old_exp) == 1, 'softmax exp loop'
new_exp = '''    f32 mx = hmax256(vmax); for (; i < n; ++i) mx = x[i] > mx ? x[i] : mx;\r
    const __m256 vmx = _mm256_set1_ps(mx);\r
    for (i = 0; i + 8 <= n; i += 8)\r
        _mm256_storeu_ps(x + i, exp_neg8(_mm256_sub_ps(_mm256_loadu_ps(x + i), vmx)));\r
    for (; i < n; ++i) x[i] = std::exp(x[i] - mx);\r
    __m256 acc = _mm256_setzero_ps();'''
s = s.replace(old_exp, new_exp, 1)
io.open(p, 'w', encoding='utf-8', newline='').write(s)

p = 'src/kernels/ref_scalar.cpp'
s = io.open(p, encoding='utf-8', newline='').read()
anchor = 'void softmax_inplace(f32* x, u32 n) {\r\n'
assert s.count(anchor) == 1, 'ref softmax'
wrapper = '''void exp_neg_inplace(f32* x, u32 n) {\r
#if defined(__x86_64__) || defined(_M_X64)\r
    box::exp_neg_inplace(x, n);\r
    return;\r
#endif\r
    for (u32 i = 0; i < n; ++i) x[i] = std::exp(x[i]);\r
}\r
\r
'''
s = s.replace(anchor, wrapper + anchor, 1)
io.open(p, 'w', encoding='utf-8', newline='').write(s)

p = 'src/vm/engine.cpp'
s = io.open(p, encoding='utf-8', newline='').read()
old = '''            f32 l = ls[r] * corr;\r
            for (u32 k = ks; k < ke_r; ++k) {\r
                const f32 p = std::exp(sr[k - ks] - m);\r
                l += p;'''
assert s.count(old) == 1, 'attn exp loop'
new = '''            f32 l = ls[r] * corr;\r
            kern::exp_neg_inplace(sr, ke_r - ks);\r
            for (u32 k = ks; k < ke_r; ++k) {\r
                const f32 p = sr[k - ks];\r
                l += p;'''
s = s.replace(old, new, 1)
io.open(p, 'w', encoding='utf-8', newline='').write(s)
print('fast exp wired')
