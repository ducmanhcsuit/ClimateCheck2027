# Chờ phần GPU của đối chứng minilm_ft_nllb xong, tinh chỉnh ModernBERT, học ranker, áp quy tắc. Chạy từ thư mục gốc của repo.
export PYTHONIOENCODING=utf-8
P="py -3.14 scripts/rerank_trial/mbert_ft.py"; O=outputs/rerank_trial/mbert_ft${FT_SEED:+_s$FT_SEED}; G=outputs/rerank_trial/minilm_ft_nllb; mkdir -p $O
die(){ echo "LỖI: $1"; tail -8 "$2"; exit 1; }
for i in $(seq 1 1080); do [ -s $G/score_f4.npz ] && break; sleep 10; done; [ -s $G/score_f4.npz ] || { echo "LỖI: chờ đối chứng NLLB quá 3 giờ"; exit 1; }
sleep 15
for f in 0 1 2 3 4; do [ -s $O/score_f$f.npz ] || $P gpu $f > $O/gpu_$f.log 2>&1 || die "gpu $f" $O/gpu_$f.log; tail -n1 $O/gpu_$f.log; done
echo "GPU XONG"
for i in $(seq 1 360); do grep -q ">>> QUY" $G/report.log 2>/dev/null && break; sleep 10; done   # không chạy quá hai LightGBM cùng lúc
for f in 0 1 2 3 4; do
  $P fit $f 27 > $O/fit_27_$f.log 2>&1 & a=$!; $P fit $f 32 > $O/fit_32_$f.log 2>&1 & b=$!
  wait $a || die "fit 27 $f" $O/fit_27_$f.log; wait $b || die "fit 32 $f" $O/fit_32_$f.log
done
$P report 2>&1 | tee $O/report.log
