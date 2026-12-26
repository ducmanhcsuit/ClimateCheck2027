# Các lượt chấm Task 2 trên máy, rồi các phép so đã đăng ký. Chạy từ thư mục gốc của repo. Điểm ghi dần nên chạy lại thì chấm tiếp.
export PYTHONIOENCODING=utf-8
L=outputs/llm_gate/local; O=outputs/llm_gate/t2; P="py -3.14 scripts/llm_gate/t2_local.py"; mkdir -p $O
trap 'stop' EXIT
stop(){ [ -n "$S" ] && kill $S 2>/dev/null && wait $S 2>/dev/null; S=; }
serve(){ stop; sleep 5; $L/bin/llama-server.exe -m $L/model/$1.gguf --port 8127 --host 127.0.0.1 -ngl 99 -c 2560 -np 2 --cache-ram 0 --ctx-checkpoints 0 --jinja > $O/server_$2_$(date +%H%M%S).log 2>&1 & S=$!
  for i in $(seq 1 90); do curl -s http://127.0.0.1:8127/health | grep -q ok && return; kill -0 $S 2>/dev/null || break; sleep 2; done; echo "LỖI: server không lên"; exit 1; }
pass(){ for n in 1 2 3 4 5; do serve $2 $1; $P run $1 2> $O/$1.err && return; echo "$1 dừng lần $n: $(tail -n1 $O/$1.err)"; grep -hm1 "out of memory" $O/server_$1_*.log | tail -n1; done; echo "LỖI: $1 hỏng 5 lần"; exit 1; }
pass q4 Qwen3-4B-Instruct-2507-Q8_0
$P gate || exit 1
pass q4c Qwen3-4B-Instruct-2507-Q8_0
pass q9 Qwen3.5-9B-Q4_K_M
pass q9c Qwen3.5-9B-Q4_K_M
pass q9v Qwen3.5-9B-Q4_K_M
pass q9c_test Qwen3.5-9B-Q4_K_M   # chỉ suy luận trên cặp test, không đo gì
stop
$P score 2>&1 | tee $O/report.log
