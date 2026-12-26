# Chấm q9p rồi chạy ba phép so của t2_dec.py. Chạy từ thư mục gốc của repo. Điểm ghi dần nên chạy lại thì chấm tiếp.
export PYTHONIOENCODING=utf-8
L=outputs/llm_gate/local; O=outputs/llm_gate/t2; P="py -3.14 scripts/llm_gate/t2_dec.py"
trap stop EXIT
stop(){ [ -n "$S" ] && kill $S 2>/dev/null && wait $S 2>/dev/null; S=; }
curl -s http://127.0.0.1:8127/health | grep -q ok && { echo "LỖI: cổng 8127 đang có server khác"; exit 1; }
serve(){ stop; sleep 5; $L/bin/llama-server.exe -m $L/model/Qwen3.5-9B-Q4_K_M.gguf --port 8127 --host 127.0.0.1 -ngl 99 -c 2560 -np 2 --cache-ram 0 --ctx-checkpoints 0 --jinja > $O/server_q9p_$(date +%H%M%S).log 2>&1 & S=$!
  for i in $(seq 1 90); do curl -s http://127.0.0.1:8127/health | grep -q ok && return; kill -0 $S 2>/dev/null || break; sleep 2; done; echo "LỖI: server không lên"; exit 1; }
serve
$P run 40 || exit 1
for n in 1 2 3 4 5; do $P run 2> $O/q9p.err && ok=1 && break; echo "q9p dừng lần $n: $(tail -n1 $O/q9p.err)"; serve; done
[ -n "$ok" ] || exit 1
stop
$P score 2>&1 | tee $O/report_dec.log
