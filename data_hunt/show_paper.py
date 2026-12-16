"""Print table/caption chunks of a cached PMC paper that mention given variants. python -X utf8 data_hunt/show_paper.py PMCID [maxchars] [filter_regex]"""
import sys, re
sys.path.insert(0, "datacheck/verify_v3")
import vlib
sys.stdout.reconfigure(encoding="utf-8")
pm = sys.argv[1]; mx = int(sys.argv[2]) if len(sys.argv) > 2 else 1800; flt = re.compile(sys.argv[3]) if len(sys.argv) > 3 else None
t, a, ch, src = vlib.load_chunks(pm)
print("TITLE:", t, "| src", src, "| chunks", len(ch)); print("ABSTRACT:", a[:900])
for i, c in enumerate(ch):
    if flt and not flt.search(c): continue
    print(f"\n--- chunk {i} ({len(c)} chars)\n{c[:mx]}")
