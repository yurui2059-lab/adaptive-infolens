#!/usr/bin/env python3
"""Check expected raw OneStop files without exposing their contents."""
from pathlib import Path
import hashlib
root=Path(__file__).resolve().parents[1]
files={
 "ia_Paragraph.csv.zip":(397501066,"4a4f20f5e469476eb955045084024fc97c623b2dbd2732516a68a649518e3808"),
 "session_summary.csv":(31396,"4cb5b66067bd55bd7d297a5092fc47a579e2058b30cb92f891accb2810b33dda")
}
missing=[]
for name,(size,expected) in files.items():
 p=root/"data/raw/onestop"/name
 if not p.is_file():missing.append(name);print("MISSING",name);continue
 h=hashlib.sha256()
 with p.open("rb") as f:
  for part in iter(lambda:f.read(1024*1024),b""):h.update(part)
 if p.stat().st_size!=size or h.hexdigest()!=expected:raise SystemExit("HASH OR SIZE MISMATCH: "+name)
 print("PASS",name,h.hexdigest())
if missing:raise SystemExit("Raw data not bundled; use docs/data_sources.md to obtain official copies.")
