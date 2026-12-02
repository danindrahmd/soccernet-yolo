import sys, zipfile, zlib
z = zipfile.ZipFile(sys.argv[1])
bad, n = [], 0
for info in z.infolist():
    if info.is_dir():
        continue
    n += 1
    try:
        with z.open(info) as f:
            while f.read(1 << 20):
                pass
    except Exception as e:
        bad.append((info.filename, info.header_offset, info.compress_size, type(e).__name__))
print(f"{n} files checked, {len(bad)} bad")
for b in bad[:50]:
    print(*b)
