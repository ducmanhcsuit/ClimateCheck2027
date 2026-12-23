# Phân tích OOF: ablation prior, Task 2 và lỗi

> Sinh tự động bởi `scripts/paper/analyze_errors.py`. Nguồn: v5.0.0, pool E4, RUN_ID cc27-v5.0.0-E4-20261220T193601532899Z. Không sửa tay.

Số trên train theo OOF 5 fold. CI 95%, bootstrap theo claim, 10,000 mẫu, chưa hiệu chỉnh so sánh nhiều lần. `*` = CI không chứa 0.

## P1. Điểm từng cấu hình

| Cấu hình | T1 AR | T1 DE | T1 TB | T2 e2e AR | T2 e2e DE |
|---|---:|---:|---:|---:|---:|
| `rrf_v2_qwen` | 0.3192 | 0.3227 | 0.3209 | 0.3868 | 0.3897 |
| `ltr_ft_nliFT` | 0.3815 | 0.4134 | 0.3974 | 0.4805 | 0.5125 |
| `ltr_v4` | 0.3902 | 0.4245 | 0.4073 | 0.4852 | 0.5141 |
| `logreg_v4` | 0.3962 | 0.4237 | 0.4099 | 0.4967 | 0.5163 |
| `v4_ens` | 0.3966 | 0.4275 | 0.4121 | 0.5085 | 0.5275 |
| `v4_ens_nliFT` | 0.3966 | 0.4275 | 0.4121 | 0.4912 | 0.5169 |
| `v4_ens_llm` | 0.3966 | 0.4275 | 0.4121 | 0.5241 | 0.5433 |

## P2. Task 1: so sánh ghép cặp

| So sánh | Mới − mốc | Δ AR | Δ DE | Δ TB |
|---|---:|---:|---:|---:|
| Ensemble so với LightGBM, có prior | `v4_ens` − `ltr_v4` | +0.0064 [-0.0002, +0.0133] | +0.0031 [-0.0038, +0.0102] | +0.0047 [-0.0005, +0.0102] |
| Cả tầng v4 | `v4_ens` − `ltr_ft_nliFT` | +0.0151 [+0.0052, +0.0249] * | +0.0141 [+0.0041, +0.0239] * | +0.0146 [+0.0067, +0.0224] * |

## P4. Task 2 e2e: so sánh ghép cặp

| So sánh | Δ AR | Δ DE | Δ TB |
|---|---:|---:|---:|
| `stack` so với `nliFT` (hiệu chỉnh trên train) | +0.0173 [+0.0050, +0.0302] * | +0.0107 [-0.0025, +0.0247] | +0.0140 [+0.0031, +0.0252] * |
| Thêm LLM vào `stack` | +0.0156 [+0.0042, +0.0270] * | +0.0158 [+0.0049, +0.0269] * | +0.0157 [+0.0063, +0.0255] * |

## P5. Cặp gold bị mất ở đâu (`v4_ens`)

| Nhóm | Số cặp | Top 10 | Hạng 11–30 | Hạng > 30 | Ngoài pool |
|---|---:|---:|---:|---:|---:|
| AR S | 1399 | 48.5% | 19.4% | 16.8% | 15.3% |
| AR R | 451 | 41.0% | 21.1% | 18.2% | 19.7% |
| AR NEI | 1173 | 24.3% | 21.2% | 23.4% | 31.0% |
| DE S | 1399 | 51.2% | 22.8% | 14.7% | 11.3% |
| DE R | 451 | 46.8% | 20.0% | 17.5% | 15.7% |
| DE NEI | 1173 | 27.1% | 24.0% | 22.7% | 26.3% |

## P6. Task 2: lỗi theo nhãn (`v4_ens`, chỉ các cặp gold đã vào top 10)

| Nhóm | Số cặp | Đoán S | Đoán R | Đoán NEI |
|---|---:|---:|---:|---:|
| AR gold S | 679 | 84.2% | 9.6% | 6.2% |
| AR gold R | 185 | 14.1% | 77.3% | 8.6% |
| AR gold NEI | 285 | 49.1% | 27.4% | 23.5% |
| DE gold S | 716 | 83.9% | 9.2% | 6.8% |
| DE gold R | 211 | 14.7% | 77.3% | 8.1% |
| DE gold NEI | 318 | 46.2% | 27.4% | 26.4% |

| F1 e2e theo lớp | S | R | NEI |
|---|---:|---:|---:|
| AR | 0.535 | 0.388 | 0.602 |
| DE | 0.552 | 0.425 | 0.606 |

Trần của bộ gán nhãn: macro-F1 e2e nếu mọi cặp trong top 10 được gán đúng nhãn.

| Ngôn ngữ | Trần |
|---|---:|
| AR | 0.646 |
| DE | 0.677 |

## P7. AR so với DE trên cùng claim (`v4_ens`)

Δ T1 (AR − DE): -0.0309 [-0.0486, -0.0134] *

Số cặp S/R theo tầng mất, hàng = AR, cột = DE:

| AR \ DE | Top 10 | Hạng 11–30 | Hạng > 30 | Ngoài pool |
|---|---:|---:|---:|---:|
| Top 10 | 729 | 98 | 18 | 19 |
| Hạng 11–30 | 108 | 186 | 53 | 19 |
| Hạng > 30 | 45 | 86 | 162 | 24 |
| Ngoài pool | 45 | 39 | 52 | 167 |

Tỷ lệ claim có T1 = 0: AR 26.1%, DE 22.6%; cả hai cùng bằng 0: 18.2%.
