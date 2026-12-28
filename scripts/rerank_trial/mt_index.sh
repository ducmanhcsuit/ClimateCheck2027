# open_mt, bước 1: chờ GPU trống, dịch 1.912 claim bằng Index-Translate-9B, làm sạch và đóng gói. Chạy từ thư mục gốc của repo; chạy lại thì dịch tiếp.
export PYTHONIOENCODING=utf-8
L=outputs/llm_gate/local; O=outputs/ceiling/retrans_index; P="py -3.14 scripts/rerank_trial/mt_index.py"; mkdir -p $O
trap '[ -n "$S" ] && kill $S 2>/dev/null' EXIT
n=0; for i in $(seq 1 360); do curl -s -m 3 http://127.0.0.1:8127/health | grep -q ok && n=0 || n=$((n+1)); [ $n -ge 3 ] && break; sleep 5; done
[ $n -ge 3 ] || { echo "LỖI: cổng 8127 bận quá 30 phút"; exit 1; }
$L/bin/llama-server.exe -m $L/model/Index-Translate-9B.Q4_K_M.gguf --port 8127 --host 127.0.0.1 -ngl 99 -c 4096 -np 4 --cache-ram 0 --jinja > $O/server.log 2>&1 & S=$!
for i in $(seq 1 90); do curl -s -m 2 http://127.0.0.1:8127/health | grep -q ok && break; kill -0 $S 2>/dev/null || { echo "LỖI: server không lên"; exit 1; }; sleep 2; done
$P translate && kill $S && S= && $P pack
