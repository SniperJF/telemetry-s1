#!/usr/bin/env bash
# Public downloads, no credentials: ESA-ADB (Zenodo 15237121, v2, CC BY 3.0 IGO) and OPSSAT-AD (Zenodo 12588359, CC BY 4.0).
# ESA-Mission1.zip + ESA-Mission2.zip are about 7.9 GB; ranged parallel download because single streams can be slow.
set -euo pipefail
cd "$(dirname "$0")/.."
D=data/downloads; mkdir -p $D/parts data/esa_adb data/opssat_ad
N=${DL_CHUNKS:-12}
getf() { local f=$1 size=$2 url="https://zenodo.org/records/15237121/files/$1?download=1"
  local cs=$(( (size + N - 1) / N )) pids=""
  for i in $(seq 0 $((N-1))); do
    local a=$((i*cs)) b=$(( (i+1)*cs - 1 )); [ $b -ge $size ] && b=$((size-1))
    ( for t in 1 2 3 4 5; do
        have=0; [ -f $D/parts/$f.$i ] && have=$(stat -c %s $D/parts/$f.$i)
        [ $have -ge $((b-a+1)) ] && exit 0
        curl -sSfL --retry 5 -r $((a+have))-$b "$url" >> $D/parts/$f.$i && exit 0; sleep 10
      done; exit 1 ) & pids="$pids $!"
  done
  for p in $pids; do wait $p; done
  cat $(for i in $(seq 0 $((N-1))); do echo $D/parts/$f.$i; done) > $D/$f
}
[ -f $D/ESA-Mission1.zip ] || getf ESA-Mission1.zip 3776246073
[ -f $D/ESA-Mission2.zip ] || getf ESA-Mission2.zip 4098539932
for f in segments.csv dataset.csv; do [ -f $D/$f ] || curl -sSfL -o $D/$f "https://zenodo.org/records/12588359/files/$f?download=1"; done
md5sum -c checksums/data.md5
sha256sum $D/ESA-Mission1.zip $D/ESA-Mission2.zip $D/segments.csv $D/dataset.csv > data/SHA256SUMS
# Each ESA zip has one Deflate64 member, which Python's zipfile cannot read: use zipfile-deflate64 in a small side venv.
[ -x .venv-tools/bin/python ] || { python3 -m venv .venv-tools && .venv-tools/bin/pip install -q zipfile-deflate64; }
.venv-tools/bin/python -c "import zipfile_deflate64 as zipfile,os
for m in ['ESA-Mission1','ESA-Mission2']:
    os.path.isdir('data/esa_adb/'+m) or zipfile.ZipFile('$D/'+m+'.zip').extractall('data/esa_adb/')"
cp $D/segments.csv $D/dataset.csv data/opssat_ad/
echo DATA_READY
