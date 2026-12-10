"""Move phi3, starcoder2 and granite from the refusal table to the binding table."""
import sys

p = "src/gguf/arch_registry.cpp"
s = open(p, encoding="utf-8", newline="").read()
nl = "\r\n" if "\r\n" in s else "\n"

old = '                           "inkling2_loop"};'
if old not in s:
    sys.exit("binding table marker not found")
s = s.replace(old, '                           "inkling2_loop", "phi3", "starcoder2", "granite"};')

for arch in ("phi3", "starcoder2", "granite"):
    start = s.find('    {"%s", ' % arch)
    if start < 0:
        sys.exit("refusal row for %s not found" % arch)
    end = s.find(nl, start)
    s = s[:start] + s[end + len(nl):]

open(p, "w", encoding="utf-8", newline="").write(s)
print("moved phi3, starcoder2, granite")
