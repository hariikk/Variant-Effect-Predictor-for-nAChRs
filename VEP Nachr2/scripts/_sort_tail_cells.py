import re, nbformat
nb = nbformat.read("results.ipynb", as_version=4)
head = [c for c in nb.cells if not re.match(r"## Run (5[3-9]|6\d) ", ''.join(c.source))]
tail = sorted([c for c in nb.cells if re.match(r"## Run (5[3-9]|6\d) ", ''.join(c.source))], key=lambda c: int(re.match(r"## Run (\d+) ", ''.join(c.source)).group(1)))
# keep the tail at the end, in numeric order
nb.cells = head + tail; nbformat.write(nb, "results.ipynb")
print(len(nb.cells), [''.join(c.source)[7:14] for c in tail])
