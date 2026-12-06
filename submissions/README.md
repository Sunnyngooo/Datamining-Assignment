# Bài nộp Kaggle

| Thư mục / file | Nội dung |
|---|---|
| [`final/`](final/) | Hai bản được chọn làm final và [`manifest.json`](final/manifest.json) (SHA-256, cấu hình, ID submission) |
| [`history/`](history/) | Mọi CSV khác của nhóm còn giữ được: đã nộp và chưa nộp |
| [`registry.csv`](registry.csv) | Sổ đăng ký: 24 lần nộp lên Kaggle (tác giả, thời gian, Public, ID submission, SHA-256) và các file chưa nộp |

## Hai bản final

| Vai trò | File | Public | Vì sao chọn |
|---|---|---:|---|
| **Chính** | [`final/submission_title_e4_8seed_top358.csv`](final/submission_title_e4_8seed_top358.csv) | 0.66049 | OOF tốt nhất trong các phương án đạt tiêu chí định trước (+0.0026 / +0.0028 so với mốc, thắng 3/5 fold); tái lập hoàn toàn từ [`notebooks/02_train_specter2_e4_8seed_kaggle.ipynb`](../notebooks/02_train_specter2_e4_8seed_kaggle.ipynb) |
| Phụ | [`final/aligned_specter_upper_tail_rerank_top358_trial.csv`](final/aligned_specter_upper_tail_rerank_top358_trial.csv) | 0.66879 | Public cao nhất của nhóm; khác bản chính 13/358 bài, dùng để chia rủi ro trên Private |

Hai bản chênh 0.008 Public, nằm trong mức nhiễu của một nửa 298 bài. Phân tích: [`docs/handoffs/2026-12-06_handoff.md`](../docs/handoffs/2026-12-06_handoff.md), mục 4.

## Ghi chú về `registry.csv`

- `file` để trống: CSV đó không còn trong repo (chỉ có tên và điểm trên Kaggle).
- `status = chưa nộp`: CSV có trong repo nhưng chưa từng được nộp.
- `two_head_meta_stack_top333.csv` được nộp hai lần với cùng một file.
- `private_score` được điền sau khi cuộc thi kết thúc.
