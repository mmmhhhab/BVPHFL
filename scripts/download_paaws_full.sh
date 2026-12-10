#!/usr/bin/env bash
set -euo pipefail

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY

TARGET_DIR="${REPO_ROOT}/datasets/PAAWS_raw"
EXTRACT_DIR="$TARGET_DIR/extracted"
DOWNLOAD_CANDIDATES=(
  "$TARGET_DIR"
  "$HOME/下载"
  "$HOME/Downloads"
  "$PWD"
)

mkdir -p "$TARGET_DIR" "$EXTRACT_DIR"

echo "========================================"
echo "PAAWS download helper"
echo "TARGET_DIR=$TARGET_DIR"
echo "EXTRACT_DIR=$EXTRACT_DIR"
echo "========================================"

echo
echo "[1/4] 打开官方页面（请在浏览器手动下载）..."
( xdg-open "https://www.paawsstudy.org/data.html" >/dev/null 2>&1 || true )
sleep 2
( xdg-open "https://hdl.handle.net/2047/D20806901" >/dev/null 2>&1 || true )

echo
echo "[2/4] 请在浏览器里完成下载。"
echo "下载完成后，把压缩包放在以下任一目录即可："
for d in "${DOWNLOAD_CANDIDATES[@]}"; do
  echo "  - $d"
done
echo
echo "支持格式: zip / tar.gz / tgz / tar / gz / rar / 7z"
echo

find_archive() {
  for d in "${DOWNLOAD_CANDIDATES[@]}"; do
    [[ -d "$d" ]] || continue
    find "$d" -maxdepth 1 -type f \
      \( -iname "*paaws*.zip" -o -iname "*paaws*.tar.gz" -o -iname "*paaws*.tgz" -o -iname "*paaws*.tar" -o -iname "*paaws*.gz" -o -iname "*paaws*.rar" -o -iname "*paaws*.7z" \
         -o -iname "*.zip" -o -iname "*.tar.gz" -o -iname "*.tgz" -o -iname "*.tar" -o -iname "*.gz" -o -iname "*.rar" -o -iname "*.7z" \) \
      | head -n 1
  done
}

ARCHIVE=""
for i in $(seq 1 600); do
  ARCHIVE="$(find_archive || true)"
  if [[ -n "${ARCHIVE:-}" && -f "$ARCHIVE" ]]; then
    break
  fi
  if (( i == 1 )); then
    echo "[3/4] 等待压缩包出现（最长 10 分钟）..."
  fi
  sleep 1
done

if [[ -z "${ARCHIVE:-}" || ! -f "$ARCHIVE" ]]; then
  echo
  echo "未检测到下载文件。"
  echo "你可以手动把压缩包放到：$TARGET_DIR"
  exit 1
fi

BASENAME="$(basename "$ARCHIVE")"
DEST_ARCHIVE="$TARGET_DIR/$BASENAME"

if [[ "$ARCHIVE" != "$DEST_ARCHIVE" ]]; then
  echo "发现压缩包: $ARCHIVE"
  echo "移动到: $DEST_ARCHIVE"
  mv -f "$ARCHIVE" "$DEST_ARCHIVE"
else
  echo "压缩包已在目标目录: $DEST_ARCHIVE"
fi

echo
echo "[4/4] 开始解压..."
case "$DEST_ARCHIVE" in
  *.zip)
    unzip -o "$DEST_ARCHIVE" -d "$EXTRACT_DIR"
    ;;
  *.tar.gz|*.tgz)
    tar -xzf "$DEST_ARCHIVE" -C "$EXTRACT_DIR"
    ;;
  *.tar)
    tar -xf "$DEST_ARCHIVE" -C "$EXTRACT_DIR"
    ;;
  *.gz)
    gunzip -kf "$DEST_ARCHIVE"
    ;;
  *.rar)
    if command -v unrar >/dev/null 2>&1; then
      unrar x -o+ "$DEST_ARCHIVE" "$EXTRACT_DIR/"
    else
      echo "检测到 rar，但系统未安装 unrar。"
      echo "可执行: sudo apt install -y unrar"
      exit 2
    fi
    ;;
  *.7z)
    if command -v 7z >/dev/null 2>&1; then
      7z x "$DEST_ARCHIVE" -o"$EXTRACT_DIR" -y
    else
      echo "检测到 7z，但系统未安装 7z。"
      echo "可执行: sudo apt install -y p7zip-full"
      exit 2
    fi
    ;;
  *)
    echo "无法识别压缩格式: $DEST_ARCHIVE"
    exit 2
    ;;
esac

echo
echo "========================================"
echo "PAAWS 下载/解压完成"
echo "压缩包: $DEST_ARCHIVE"
echo "解压目录: $EXTRACT_DIR"
echo "========================================"

echo
echo "解压结果预览："
find "$EXTRACT_DIR" -maxdepth 2 | sed -n '1,80p'
