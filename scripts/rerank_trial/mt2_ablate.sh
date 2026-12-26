# Hai tiến trình LightGBM cùng lúc. Chạy từ thư mục gốc của repo: bash mt2_ablate.sh [no|only] [danh sách nhóm]
export PYTHONIOENCODING=utf-8
P="py -3.14 scripts/rerank_trial/mt2_ablate.py"; O=outputs/rerank_trial/mt2_ablate; mkdir -p $O
K=${1:-no}; for g in ${2:-bm25 e5 minilm pool prior}; do m=${K}_$g; for f in 0 1 2 3 4; do
  $P fit $m $f 27 > $O/${m}_27_$f.log 2>&1 & a=$!; $P fit $m $f 32 > $O/${m}_32_$f.log 2>&1 & b=$!
  wait $a || { echo "LỖI $m 27 $f"; tail -8 $O/${m}_27_$f.log; exit 1; }; wait $b || { echo "LỖI $m 32 $f"; tail -8 $O/${m}_32_$f.log; exit 1; }
done; done
[ $K = only ] && R=report_only || R=report; $P $R 2>&1 | tee $O/$R.log
