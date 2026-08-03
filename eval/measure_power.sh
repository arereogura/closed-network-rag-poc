#!/bin/sh
# GPUの消費電力を実測する。GPUサーバー上で実行すること。
#
#   sh measure_power.sh idle 30   # アイドル: vLLMは起動したまま、リクエストを投げない
#   sh measure_power.sh busy 60   # 推論中: 実行中に別マシンから負荷を流すこと
#
# 出力: idle_power.txt / busy_power.txt（1行1サンプル）と、標準出力に平均値。

set -eu

MODE="${1:-idle}"
COUNT="${2:-30}"
OUT="${MODE}_power.txt"

# nvidia-smi の場所。Git Bash など PATH に無い環境向けに既知のパスも探す。
NVSMI=""
for c in nvidia-smi \
         "/c/Windows/System32/nvidia-smi.exe" \
         "/c/Program Files/NVIDIA Corporation/NVSMI/nvidia-smi.exe" \
         "/usr/lib/wsl/lib/nvidia-smi"; do
    if command -v "$c" >/dev/null 2>&1; then NVSMI="$c"; break; fi
    if [ -x "$c" ]; then NVSMI="$c"; break; fi
done

if [ -z "$NVSMI" ]; then
    echo "エラー: nvidia-smi が見つかりません。" >&2
    echo "  PATH を通すか、このスクリプトの NVSMI 探索リストに実際のパスを追加してください。" >&2
    exit 1
fi

# power.draw が取れるドライバかを先に判定する。
# WSL2 や一部の仮想化環境では [N/A] / [Not Supported] を返し、電力計測ができない。
PROBE=$("$NVSMI" --query-gpu=power.draw --format=csv,noheader,nounits 2>&1 || true)
case "$PROBE" in
    *N/A*|*Supported*|"")
        echo "エラー: この環境では power.draw を取得できません（返り値: ${PROBE}）" >&2
        echo "  WSL2 経由の場合は Windows 側の PowerShell から実行してください。" >&2
        echo "  それでも取得できない場合、電力の実測は諦めて記事から該当章を落とします。" >&2
        exit 2
        ;;
esac

case "$MODE" in
    idle) QUERY="power.draw" ;;
    busy) QUERY="power.draw,utilization.gpu" ;;
    *) echo "エラー: モードは idle か busy を指定してください" >&2; exit 1 ;;
esac

echo "${MODE} モードで ${COUNT}秒サンプリングします（nvidia-smi: ${NVSMI}）"
if [ "$MODE" = "busy" ]; then
    echo "*** 今すぐ別マシンから負荷を流してください。無負荷で測るとアイドル値になります ***"
fi

: > "$OUT"
i=0
while [ "$i" -lt "$COUNT" ]; do
    "$NVSMI" --query-gpu="$QUERY" --format=csv,noheader,nounits >> "$OUT"
    i=$((i + 1))
    [ "$i" -lt "$COUNT" ] && sleep 1
done

N=$(wc -l < "$OUT" | tr -d ' ')
echo "採取: ${N}件 -> $OUT"

# awk が無い環境でも生データは残るので、平均の計算は任意。
if command -v awk >/dev/null 2>&1; then
    if [ "$MODE" = "busy" ]; then
        awk -F, '{p+=$1; u+=$2; n++} END {if(n) printf "busy avg %.1fW  GPU使用率 avg %.0f%%  n=%d\n", p/n, u/n, n}' "$OUT"
    else
        awk '{p+=$1; n++} END {if(n) printf "idle avg %.1fW  n=%d\n", p/n, n}' "$OUT"
    fi
else
    echo "awk が無いため平均は未計算です。$OUT の中身をそのまま共有してください。"
fi
