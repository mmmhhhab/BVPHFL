#!/usr/bin/env bash
set -euo pipefail

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY

BASE="${REPO_ROOT}/datasets"
NINFEA_DIR="$BASE/NInFEA_raw"
PAAWS_DIR="$BASE/PAAWS_raw"
WESAD_DIR="$BASE/WESAD_raw"
PPG_DIR="$BASE/PPG_DaLiA_raw"

mkdir -p "$NINFEA_DIR" "$PAAWS_DIR" "$WESAD_DIR" "$PPG_DIR"

fetch_file() {
  local url="$1"
  local out="$2"
  if [[ -s "$out" ]]; then
    return 0
  fi
  echo "download -> $out"
  if command -v curl >/dev/null 2>&1; then
    curl --fail --location --retry 5 --connect-timeout 20 -o "$out" "$url"
  else
    wget --no-proxy -c -O "$out" "$url"
  fi
}

echo "[1/4] NInFEA -> $NINFEA_DIR"
cd "$NINFEA_DIR"
if [[ ! -f RECORDS ]]; then
  fetch_file "https://physionet.org/files/nifeadb/1.0.0/RECORDS" "$NINFEA_DIR/RECORDS"
fi
if [[ ! -f HEADER.shtml ]]; then
  fetch_file "https://physionet.org/files/nifeadb/1.0.0/HEADER.shtml" "$NINFEA_DIR/HEADER.shtml"
fi
while read -r rec; do
  [[ -z "$rec" ]] && continue
  fetch_file "https://physionet.org/files/nifeadb/1.0.0/${rec}.dat" "$NINFEA_DIR/${rec}.dat"
  fetch_file "https://physionet.org/files/nifeadb/1.0.0/${rec}.hea" "$NINFEA_DIR/${rec}.hea"
done < RECORDS

echo "[2/4] PAAWS -> $PAAWS_DIR"
echo "PAAWS 命令行直连通常会 403；已为你打开官方页面，请在浏览器下载后放到: $PAAWS_DIR"
( xdg-open "https://hdl.handle.net/2047/D20806901" >/dev/null 2>&1 || true )
( xdg-open "https://www.paawsstudy.org/data.html" >/dev/null 2>&1 || true )
echo "下载完成后，如为 zip，可执行: unzip -o \"$PAAWS_DIR/*.zip\" -d \"$PAAWS_DIR/extracted\""

echo "[3/4] WESAD"
if [[ -d "$WESAD_DIR/WESAD" || -f "$WESAD_DIR/wesad.zip" ]]; then
  echo "WESAD 已存在: $WESAD_DIR"
else
  echo "WESAD 当前未检测到现成文件，请把 wesad.zip 放到: $WESAD_DIR"
fi

echo "[4/4] PPG-DaLiA"
if [[ -d "$PPG_DIR/PPG_FieldStudy" || -f "$PPG_DIR/ppg_dalia.zip" ]]; then
  echo "PPG-DaLiA 已存在: $PPG_DIR"
else
  echo "PPG-DaLiA 当前未检测到现成文件，请把 ppg_dalia.zip 放到: $PPG_DIR"
fi

echo
echo "完成。目标绝对路径："
echo "  NInFEA   : $NINFEA_DIR"
echo "  PAAWS    : $PAAWS_DIR"
echo "  WESAD    : $WESAD_DIR"
echo "  PPG-DaLiA: $PPG_DIR"
