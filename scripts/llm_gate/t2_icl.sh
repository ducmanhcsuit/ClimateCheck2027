# V50, bước thử tại máy: chấm 1.335 cặp có 6 ví dụ bằng Qwen3.5-9B. Chạy từ thư mục gốc của repo; điểm ghi dần nên chạy lại thì chấm tiếp.
export PYTHONIOENCODING=utf-8 PYTHONUTF8=1
L=outputs/llm_gate/local; O=outputs/llm_gate/t2; P="${PY:-py -3.14} scripts/llm_gate/t2_icl.py"
trap stop EXIT
stop(){ [ -n "$S" ] && kill $S 2>/dev/null && wait $S 2>/dev/null; S=; }
curl -s -m 3 http://127.0.0.1:8127/health | grep -q ok && { echo "LỖI: cổng 8127 đang có server khác"; exit 1; }
serve(){ stop; sleep 3; $L/bin/llama-server.exe -m $L/model/Qwen3.5-9B-Q4_K_M.gguf --port 8127 --host 127.0.0.1 -ngl 99 -c 5632 -np 2 --cache-ram 0 --ctx-checkpoints 0 --jinja > $O/server_icl_$(date +%H%M%S).log 2>&1 & S=$!
  for i in $(seq 1 90); do curl -s http://127.0.0.1:8127/health | grep -q ok && return; kill -0 $S 2>/dev/null || break; sleep 2; done; echo "LỖI: server không lên"; exit 1; }
serve
for n in 1 2 3; do $P run $1 2> $O/icl.err && ok=1 && break; echo "dừng lần $n: $(tail -n1 $O/icl.err)"; serve; done
stop
[ "$ok" = 1 ] || exit 1
[ -n "$1" ] || $P score 2>&1 | tee $O/report_icl.log
