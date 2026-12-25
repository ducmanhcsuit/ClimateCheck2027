# Chuỗi bge_mt2: chờ GPU trống, học 5 fold, chấm, học ranker, áp quy tắc. Chạy từ thư mục gốc của repo.
export PYTHONIOENCODING=utf-8
P="py -3.14 scripts/rerank_trial/bge_mt2.py"; O=outputs/rerank_trial/bge_mt2; mkdir -p $O
die(){ echo "LỖI: $1"; tail -8 "$2"; exit 1; }
wait_gpu(){ n=0; for i in $(seq 1 720); do u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits); [ "$u" -lt 1700 ] && n=$((n+1)) || n=0; [ $n -ge 4 ] && return 0; sleep 10; done; return 1; }
for f in 0 1 2 3 4; do                                   # nhường GPU giữa hai fold
  [ -s $O/bge_mt2_fold$f.pt ] || { wait_gpu || { echo "LỖI: chờ GPU quá 2 giờ"; exit 1; }; $P train $f > $O/train_$f.log 2>&1 || die "train $f" $O/train_$f.log; }
  [ -s $O/score_f$f.npz ] || { $P score $f > $O/score_$f.log 2>&1 || die "score $f" $O/score_$f.log; }
  tail -qn1 $O/train_$f.log $O/score_$f.log
done
echo "GPU XONG"
for f in 0 1 2 3 4; do
  $P fit $f 27 > $O/fit_27_$f.log 2>&1 & a=$!; $P fit $f 32 > $O/fit_32_$f.log 2>&1 & b=$!
  wait $a || die "fit 27 $f" $O/fit_27_$f.log; wait $b || die "fit 32 $f" $O/fit_32_$f.log
done
$P report 2>&1 | tee $O/report.log
