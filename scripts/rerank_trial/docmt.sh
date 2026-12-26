# Toàn bộ docmt sau bước dịch thử, chạy từ thư mục gốc của repo: bash scripts/rerank_trial/docmt.sh
# Chờ các tiến trình GPU khác trong scripts/ xong rồi mới chạy. Dừng giữa chừng thì gọi lại, phần đã xong được giữ.
export PYTHONIOENCODING=utf-8 HF_HUB_OFFLINE=1
P="py -3.14 scripts/rerank_trial/docmt.py"; O=outputs/rerank_trial/docmt; mkdir -p $O
others() { powershell.exe -NoProfile -Command "@(Get-CimInstance Win32_Process | Where-Object { \$_.Name -match '^(python|py|llama-server)' -and \$_.CommandLine -match 'rerank_trial|llm_gate|retrans' -and \$_.CommandLine -notmatch 'docmt|fpt_llm' }).Count" | tr -d '\r'; }
wait_gpu() { local n=0; while [ $n -lt 4 ]; do u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits); if [ "$u" -lt 3000 ] && [ "$(others)" = 0 ]; then n=$((n+1)); else n=0; fi; sleep 15; done; echo "GPU trống lúc $(date +%H:%M)"; }
fits() { [ $(ls $O/t1_$1_*_f?.npz 2>/dev/null | wc -l) = 10 ] && { echo "$1: đã fit đủ 10 lượt"; return 0; }; for f in 0 1 2 3 4; do
  $P fit $1 $f 27 > $O/fit_$1_27_$f.log 2>&1 & a=$!; $P fit $1 $f 32 > $O/fit_$1_32_$f.log 2>&1 & b=$!
  wait $a || { echo "LỖI $1 27 $f"; return 1; }; wait $b || { echo "LỖI $1 32 $f"; return 1; }; done; }
wait_gpu
$P score ctl check > $O/check.log 2>&1 || { tail -5 $O/check.log; exit 1; }; tail -2 $O/check.log
[ -f $O/score_ctl.npz ] || $P score ctl > $O/score_ctl.log 2>&1 || { tail -5 $O/score_ctl.log; exit 1; }
fits ctl & c=$!                                                   # CPU, chạy song song với dịch
translate() { for i in 1 2 3; do $P translate >> $O/translate.log 2>&1 && return 0; echo "dịch hỏng lần $i lúc $(date +%H:%M)"; sleep 30; done; return 1; }   # tiếp tục từ lô đã lưu
translate || { tail -5 $O/translate.log; wait $c; exit 1; }
wait $c || exit 1
wait_gpu; $P score docmt > $O/score_docmt.log 2>&1 || { tail -5 $O/score_docmt.log; exit 1; }; grep -E 'cặp|abstract' $O/score_docmt.log
fits docmt || exit 1
$P report 2>&1 | tee $O/report.log
