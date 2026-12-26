# Chấm các thứ tự đáp án còn thiếu cho các mô hình rồi tính O1, O2. Chạy từ thư mục gốc của repo. Điểm ghi dần nên chạy lại thì chấm tiếp. ONLY=L: chỉ chạy một mô hình.
export PYTHONIOENCODING=utf-8
L=outputs/llm_gate/local; O=outputs/llm_gate/t2; P="py -3.14 scripts/llm_gate/opt_order.py"
trap stop EXIT
stop(){ [ -n "$S" ] && kill $S 2>/dev/null && wait $S 2>/dev/null; S=; }
curl -s http://127.0.0.1:8127/health | grep -q ok && { echo "LỖI: cổng 8127 đang có server khác"; exit 1; }
serve(){ stop; sleep 5; $L/bin/llama-server.exe -m $L/model/$1.gguf --port 8127 --host 127.0.0.1 -ngl 99 -c 2560 -np 2 --cache-ram 0 --ctx-checkpoints 0 --jinja > $O/server_order_$(date +%H%M%S).log 2>&1 & S=$!
  for i in $(seq 1 90); do curl -s http://127.0.0.1:8127/health | grep -q ok && return; kill -0 $S 2>/dev/null || break; sleep 2; done; echo "LỖI: server không lên"; exit 1; }
one(){ [ -n "$ONLY" ] && [ "$ONLY" != "$1" ] && return; serve $2; $P run $1 40 > $O/order_check_$1.log 2>&1 || { tail -n5 $O/order_check_$1.log; exit 1; }
  for n in 1 2 3 4 5; do $P run $1 2> $O/order_$1.err && return; echo "$1 dừng lần $n: $(tail -n1 $O/order_$1.err)"; serve $2; done; echo "LỖI: $1 hỏng 5 lần"; exit 1; }
one 4 Qwen3-4B-Instruct-2507-Q8_0
one 9 Qwen3.5-9B-Q4_K_M
[ -s $L/model/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf ] && one L Meta-Llama-3.1-8B-Instruct-Q4_K_M
stop
$P score 2>&1 | tee $O/report_order.log
