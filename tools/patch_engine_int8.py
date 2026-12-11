"""Point the engine's int8 batched branch at all four legacy 4/5-bit types.

Run from the project root after tools/patch_wgemm.py. The edits are token
renames plus targeted regex inserts, so mixed line endings do not matter.
"""
import io
import re

P = 'src/vm/engine.cpp'


def main() -> None:
    with io.open(P, encoding='utf-8', newline='') as f:
        s = f.read()
    nl = '\r\n' if '\r\n' in s else '\n'

    # 1. rename the single-type names to the family names
    s = s.replace('kern::avx2::Q4_0Side', 'kern::avx2::Int8Side')
    s = s.replace('q4side', 'int8side')
    s = s.replace('q4_batch', 'int8_batch')
    s = s.replace('quantize_q4_0_side', 'quantize_int8_side')

    # 2. widen the batch flag from Q4_0 alone to the whole family
    pat = re.compile(r'const bool int8_batch = t == TensorType::Q4_0 && cols % QK == 0 && nt >= 2 &&\s*\n\s*std::getenv\("MOKSHA_NO_Q4_GEMM"\) == nullptr;')
    assert pat.search(s), 'batch flag'
    s = pat.sub('const bool int8_batch = int8_family(t) && cols % QK == 0 && nt >= 2 &&' + nl +
                '                             std::getenv("MOKSHA_NO_Q4_GEMM") == nullptr;', s, count=1)

    # 3. list gate and comment
    old = 'if (batch_has_worker(t) && (t != TensorType::Q4_0 || int8_batch)) {'
    assert s.count(old) == 1, 'list gate'
    s = s.replace(old, 'if (batch_has_worker(t) && (!int8_family(t) || int8_batch)) {', 1)
    s = s.replace('// MOKSHA_NO_Q4_GEMM=1 keeps Q4_0 on the per-token GEMV, so both paths can be',
                  '// MOKSHA_NO_Q4_GEMM=1 keeps the 4/5-bit family on the per-token GEMV, so both paths can be')

    # 4. worker table and family predicate
    old = nl.join(['        case TensorType::Q4_0:', '            return true;'])
    assert s.count(old) == 1, 'worker table'
    s = s.replace(old, nl.join(['        case TensorType::Q4_0:',
                                '        case TensorType::Q4_1:',
                                '        case TensorType::Q5_0:',
                                '        case TensorType::Q5_1:',
                                '            return true;']), 1)

    anchor = 'bool batch_has_worker(TensorType t) {'
    fam = nl.join(['// The legacy 4/5-bit blocks share the int8 batched kernel and the single',
                   '// activation quantise that feeds it.',
                   'bool int8_family(TensorType t) {',
                   '    return t == TensorType::Q4_0 || t == TensorType::Q4_1 || t == TensorType::Q5_0 ||',
                   '           t == TensorType::Q5_1;',
                   '}',
                   '',
                   ''])
    s = s.replace(anchor, fam + anchor, 1)

    # 5. serial worker: add the three kinds after the Q4_0 one
    old = nl.join(['            else if (t == TensorType::Q4_0)',
                   '                kern::avx2::gemm_q4_0(w, x, y, rows, cols, nt, 0, rows, &int8side);'])
    assert s.count(old) == 1, 'serial worker'
    s = s.replace(old, nl.join(['            else if (t == TensorType::Q4_0)',
                                '                kern::avx2::gemm_q4_0(w, x, y, rows, cols, nt, 0, rows, &int8side);',
                                '            else if (t == TensorType::Q4_1)',
                                '                kern::avx2::gemm_q4_1(w, x, y, rows, cols, nt, 0, rows, &int8side);',
                                '            else if (t == TensorType::Q5_0)',
                                '                kern::avx2::gemm_q5_0(w, x, y, rows, cols, nt, 0, rows, &int8side);',
                                '            else if (t == TensorType::Q5_1)',
                                '                kern::avx2::gemm_q5_1(w, x, y, rows, cols, nt, 0, rows, &int8side);']), 1)

    # 6. worker task: same three additions
    old = nl.join(['    else if (j->t == TensorType::Q4_0)',
                   '        kern::avx2::gemm_q4_0(j->w + static_cast<u64>(r0) * j->row_bytes, j->x, j->y,',
                   '                              nr, j->cols, j->nt, r0, j->rows, j->side);'])
    assert s.count(old) == 1, 'task worker'
    s = s.replace(old, nl.join(['    else if (j->t == TensorType::Q4_0)',
                                '        kern::avx2::gemm_q4_0(j->w + static_cast<u64>(r0) * j->row_bytes, j->x, j->y,',
                                '                              nr, j->cols, j->nt, r0, j->rows, j->side);',
                                '    else if (j->t == TensorType::Q4_1)',
                                '        kern::avx2::gemm_q4_1(j->w + static_cast<u64>(r0) * j->row_bytes, j->x, j->y,',
                                '                              nr, j->cols, j->nt, r0, j->rows, j->side);',
                                '    else if (j->t == TensorType::Q5_0)',
                                '        kern::avx2::gemm_q5_0(j->w + static_cast<u64>(r0) * j->row_bytes, j->x, j->y,',
                                '                              nr, j->cols, j->nt, r0, j->rows, j->side);',
                                '    else if (j->t == TensorType::Q5_1)',
                                '        kern::avx2::gemm_q5_1(j->w + static_cast<u64>(r0) * j->row_bytes, j->x, j->y,',
                                '                              nr, j->cols, j->nt, r0, j->rows, j->side);']), 1)

    assert 'q4side' not in s and 'q4_batch' not in s, 'leftover old names'
    with io.open(P, 'w', encoding='utf-8', newline='') as f:
        f.write(s)
    print('engine wired for Q4_0/Q4_1/Q5_0/Q5_1')


main()
