# Chuỗi mt_open: chờ GPU trống, dịch, dựng feature, học, áp quy tắc. Chạy từ thư mục gốc của repo: bash scripts/rerank_trial/mt_open.sh
export PYTHONIOENCODING=utf-8
P="py -3.14 $PWD/scripts/rerank_trial/mt_open.py"; O=$PWD/outputs/ceiling/${MT_OPEN:-retrans_q35}; L=$PWD/outputs/llm_gate/local
die(){ echo "LỖI: $1"; [ -n "$2" ] && tail -8 "$2"; [ -n "$SRV" ] && kill $SRV 2>/dev/null; exit 1; }
wait_gpu(){ n=0; for i in $(seq 1 720); do u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits); [ "$u" -lt 1700 ] && n=$((n+1)) || n=0; [ $n -ge 4 ] && return 0; sleep 10; done; return 1; }

if [ ! -s $O/ar/train_q35.json ] || [ ! -s $O/ar/test_q35.json ] || [ ! -s $O/de/train_q35.json ] || [ ! -s $O/de/test_q35.json ]; then
  wait_gpu || die "chờ GPU quá 2 giờ"
  SV=$(find $L/bin -name llama-server.exe | head -1)
  "$SV" -m $L/model/Qwen3.5-9B-Q4_K_M.gguf --host 127.0.0.1 --port 8127 -ngl 99 -c 8192 -np 4 --jinja > $O/server.log 2>&1 & SRV=$!
  for i in $(seq 1 90); do curl -s -m 2 http://127.0.0.1:8127/health | grep -q ok && break; sleep 2; done
  $P translate > $O/translate.log 2>&1 || die dịch $O/translate.log
  kill $SRV; wait $SRV 2>/dev/null; SRV=
fi
cat $O/translate.log
wait_gpu || die "chờ GPU quá 2 giờ"
for l in ar de; do
  cd $O/$l
  py -3.14 d2_branches.py bm25 > d2_bm25.log 2>&1 & a=$!; py -3.14 d2_branches.py dense > d2_dense.log 2>&1 & b=$!
  wait $a || die "bm25 $l" d2_bm25.log; wait $b || die "dense $l" d2_dense.log
  py -3.14 d3_score.py q35 minilm > d3_ml.log 2>&1 || die "minilm $l" d3_ml.log
  py -3.14 d4_feats.py q35 rẻ > d4.log 2>&1 || die "feature $l" d4.log
  tail -qn 1 d2_bm25.log d2_dense.log d3_ml.log d4.log
done
echo "GPU XONG"
# không chạy quá hai tiến trình LightGBM cùng lúc: chờ mt2_br xong
for i in $(seq 1 360); do grep -q "QUY TẮC" $O/../../rerank_trial/mt2_br/report.log 2>/dev/null && break; sleep 10; done
cd $O
for f in 0 1 2 3 4; do for s in 27 32; do
  $P fit q35 $f $s > fit_q35_${s}_$f.log 2>&1 & a=$!; $P fit add3 $f $s > fit_add3_${s}_$f.log 2>&1 & b=$!
  wait $a || die "q35 $s $f" fit_q35_${s}_$f.log; wait $b || die "add3 $s $f" fit_add3_${s}_$f.log
done; done
$P report 2>&1 | tee report.log
