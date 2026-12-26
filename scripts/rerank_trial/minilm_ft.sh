# Chờ phần GPU của bge_mt2 xong, tinh chỉnh MiniLM, học ranker, áp quy tắc. Chạy từ thư mục gốc của repo.
export PYTHONIOENCODING=utf-8
P="py -3.14 scripts/rerank_trial/minilm_ft.py"; O=outputs/rerank_trial/minilm_ft${FT_SEED:+_s$FT_SEED}${FT_VIEW:+_$FT_VIEW}; G=outputs/rerank_trial/bge_mt2; mkdir -p $O
die(){ echo "LỖI: $1"; tail -8 "$2"; exit 1; }
for i in $(seq 1 1080); do [ -s $G/score_f4.npz ] && break; sleep 10; done; [ -s $G/score_f4.npz ] || { echo "LỖI: chờ bge_mt2 quá 3 giờ"; exit 1; }
for f in 0 1 2 3 4; do $P gpu $f > $O/gpu_$f.log 2>&1 || die "gpu $f" $O/gpu_$f.log; tail -n1 $O/gpu_$f.log; done
echo "GPU XONG"
for i in $(seq 1 360); do grep -q ">>> (2)" $G/report.log 2>/dev/null && break; sleep 10; done   # không chạy quá hai LightGBM cùng lúc
for f in 0 1 2 3 4; do
  $P fit $f 27 > $O/fit_27_$f.log 2>&1 & a=$!; $P fit $f 32 > $O/fit_32_$f.log 2>&1 & b=$!
  wait $a || die "fit 27 $f" $O/fit_27_$f.log; wait $b || die "fit 32 $f" $O/fit_32_$f.log
done
$P report 2>&1 | tee $O/report.log
