import io

def read(p):
    return io.open(p, encoding='utf-8', newline='').read()

def write(p, lines):
    io.open(p, 'w', encoding='utf-8', newline='').write('\n'.join(lines))

def split(s):
    return s.split('\n')

def bare(line):
    return line.rstrip('\r')

def crlf(s):
    return s.replace('\r\n', '\n').split('\n')

# --- kernels.h: declare exp_neg_inplace next to both softmax_inplace decls
p = 'src/kernels/kernels.h'
L = split(read(p))
out = []
hits = 0
for ln in L:
    out.append(ln)
    if bare(ln) == 'void softmax_inplace(f32* x, u32 n);':
        cr = '\r' if ln.endswith('\r') else ''
        out.append('void exp_neg_inplace(f32* x, u32 n);' + cr)
        hits += 1
assert hits == 2, ('kernels.h hits', hits)
write(p, out)

# --- zen3_box.cpp: kernel + softmax uses it
p = 'src/kernels/zen3_box.cpp'
L = split(read(p))
kernel = r'''MOKSHA_BOX inline __m256 exp_neg8(__m256 x) {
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
'''.split('\n')
idx = next(i for i, ln in enumerate(L) if bare(ln).startswith('MOKSHA_BOX void softmax_inplace('))
cr = '\r' if L[idx].endswith('\r') else ''
ins = [k + cr for k in kernel]
L[idx:idx] = ins

# the AVX2 exp loop inside box::softmax_inplace
j = next(i for i, ln in enumerate(L) if bare(ln).strip() == 'for (i = 0; i < n; ++i) x[i] = std::exp(x[i] - mx);')
L[j:j+1] = [
    '    const __m256 vmx = _mm256_set1_ps(mx);' + cr,
    '    for (i = 0; i + 8 <= n; i += 8)' + cr,
    '        _mm256_storeu_ps(x + i, exp_neg8(_mm256_sub_ps(_mm256_loadu_ps(x + i), vmx)));' + cr,
    '    for (; i < n; ++i) x[i] = std::exp(x[i] - mx);' + cr,
]
write(p, L)

# --- ref_scalar.cpp: shared wrapper forwards to the box on x86
p = 'src/kernels/ref_scalar.cpp'
L = split(read(p))
idx = next(i for i, ln in enumerate(L) if bare(ln).startswith('void softmax_inplace(f32* x, u32 n) {'))
cr = '\r' if L[idx].endswith('\r') else ''
wrapper = r'''void exp_neg_inplace(f32* x, u32 n) {
#if defined(__x86_64__) || defined(_M_X64)
    box::exp_neg_inplace(x, n);
    return;
#endif
    for (u32 i = 0; i < n; ++i) x[i] = std::exp(x[i]);
}
'''.split('\n')
L[idx:idx] = [w + cr for w in wrapper] + ['']
write(p, L)

# --- engine.cpp: exp the score chunk once, then read the values
p = 'src/vm/engine.cpp'
L = split(read(p))
base = next(i for i, ln in enumerate(L) if bare(ln).strip() == 'f32 l = ls[r] * corr;')
loop = next(i for i in range(base, base + 4)
            if bare(L[i]).strip().startswith('for (u32 k = ks; k < ke_r; ++k)'))
cr = '\r' if L[loop].endswith('\r') else ''
L[loop:loop] = ['            kern::exp_neg_inplace(sr, ke_r - ks);' + cr]
pj = next(i for i in range(loop, loop + 4)
          if bare(L[i]).strip().startswith('const f32 p = std::exp'))
L[pj] = bare(L[pj]).replace('std::exp(sr[k - ks] - m)', 'sr[k - ks]') + cr
write(p, L)
print('fast exp wired')
