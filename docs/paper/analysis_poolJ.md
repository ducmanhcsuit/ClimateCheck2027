# Phân tích OOF: ablation prior, Task 2 và lỗi

> Sinh tự động bởi `scripts/paper/analyze_errors.py`. Nguồn: v4.4, pool jina, RUN_ID cc27-v4.4.0-20261219T051838683230Z. Không sửa tay.

Số trên train theo OOF 5 fold. CI 95%, bootstrap theo claim, 10,000 mẫu, chưa hiệu chỉnh so sánh nhiều lần. `*` = CI không chứa 0.

## P1. Điểm từng cấu hình

| Cấu hình | T1 AR | T1 DE | T1 TB | T2 e2e AR | T2 e2e DE |
|---|---:|---:|---:|---:|---:|
| `rrf_v2_qwen` | 0.3163 | 0.3223 | 0.3193 | 0.3874 | 0.3894 |
| `ltr_ft_nliFT` | 0.3813 | 0.4126 | 0.3970 | 0.4763 | 0.5073 |
| `ltr_v4` | 0.3869 | 0.4246 | 0.4058 | 0.4764 | 0.5151 |
| `logreg_v4` | 0.3957 | 0.4254 | 0.4106 | 0.4902 | 0.5183 |
| `v4_ens` | 0.3979 | 0.4307 | 0.4143 | 0.5062 | 0.5306 |
| `v4_ens_nliFT` | 0.3979 | 0.4307 | 0.4143 | 0.4865 | 0.5235 |

## P2. Task 1: so sánh ghép cặp

| So sánh | Mới − mốc | Δ AR | Δ DE | Δ TB |
|---|---:|---:|---:|---:|
| Ensemble so với LightGBM, có prior | `v4_ens` − `ltr_v4` | +0.0109 [+0.0046, +0.0176] * | +0.0061 [-0.0011, +0.0135] | +0.0085 [+0.0033, +0.0139] * |
| Cả tầng v4 | `v4_ens` − `ltr_ft_nliFT` | +0.0165 [+0.0069, +0.0264] * | +0.0181 [+0.0083, +0.0279] * | +0.0173 [+0.0095, +0.0252] * |

## P4. Task 2 e2e: so sánh ghép cặp

| So sánh | Δ AR | Δ DE | Δ TB |
|---|---:|---:|---:|
| `stack` so với `nliFT` (hiệu chỉnh trên train) | +0.0196 [+0.0070, +0.0328] * | +0.0071 [-0.0058, +0.0207] | +0.0134 [+0.0024, +0.0248] * |

## P5. Cặp gold bị mất ở đâu (`v4_ens`)

| Nhóm | Số cặp | Top 10 | Hạng 11–30 | Hạng > 30 | Ngoài pool |
|---|---:|---:|---:|---:|---:|
| AR S | 1399 | 48.1% | 18.0% | 14.7% | 19.2% |
| AR R | 451 | 41.0% | 20.0% | 13.3% | 25.7% |
| AR NEI | 1173 | 24.4% | 19.2% | 18.3% | 38.1% |
| DE S | 1399 | 51.3% | 20.6% | 12.4% | 15.8% |
| DE R | 451 | 47.7% | 18.2% | 14.9% | 19.3% |
| DE NEI | 1173 | 25.7% | 21.4% | 18.8% | 34.1% |

## P6. Task 2: lỗi theo nhãn (`v4_ens`, chỉ các cặp gold đã vào top 10)

| Nhóm | Số cặp | Đoán S | Đoán R | Đoán NEI |
|---|---:|---:|---:|---:|
| AR gold S | 673 | 84.2% | 9.1% | 6.7% |
| AR gold R | 185 | 13.5% | 77.3% | 9.2% |
| AR gold NEI | 286 | 50.0% | 28.0% | 22.0% |
| DE gold S | 717 | 83.7% | 9.3% | 7.0% |
| DE gold R | 215 | 15.8% | 76.3% | 7.9% |
| DE gold NEI | 301 | 44.9% | 28.9% | 26.2% |

| F1 e2e theo lớp | S | R | NEI |
|---|---:|---:|---:|
| AR | 0.531 | 0.389 | 0.598 |
| DE | 0.554 | 0.427 | 0.612 |

Trần của bộ gán nhãn: macro-F1 e2e nếu mọi cặp trong top 10 được gán đúng nhãn.

| Ngôn ngữ | Trần |
|---|---:|
| AR | 0.645 |
| DE | 0.681 |

## P7. AR so với DE trên cùng claim (`v4_ens`)

Δ T1 (AR − DE): -0.0328 [-0.0500, -0.0156] *

Số cặp S/R theo tầng mất, hàng = AR, cột = DE:

| AR \ DE | Top 10 | Hạng 11–30 | Hạng > 30 | Ngoài pool |
|---|---:|---:|---:|---:|
| Top 10 | 737 | 88 | 14 | 19 |
| Hạng 11–30 | 108 | 167 | 50 | 17 |
| Hạng > 30 | 36 | 78 | 132 | 19 |
| Ngoài pool | 51 | 37 | 44 | 253 |

Tỷ lệ claim có T1 = 0: AR 26.3%, DE 23.4%; cả hai cùng bằng 0: 18.8%.
