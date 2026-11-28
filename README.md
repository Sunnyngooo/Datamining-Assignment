# CO3029 — Paper Reading Priority

Repo hiện giữ **SPECTER2 fine-tuning** làm bản tốt nhất đã quan sát trong ba submission. Điểm Public là **0.65576**; điểm Private chưa biết. Đây là mốc để bàn giao, không phải bằng chứng mô hình tổng quát hóa tốt nhất trên Private.

## Submission được giữ

- CSV duy nhất của các lần chạy: [`submissions/final/specter2_priority.csv`](submissions/final/specter2_priority.csv).
- Đủ **596 ID**, chọn **333 bài**, threshold **0.25**.
- [`submissions/final/manifest.json`](submissions/final/manifest.json) lưu SHA-256 của CSV, mã train, dữ liệu và ZIP nguồn.
- [`submissions/registry.csv`](submissions/registry.csv) ghi kết quả đã biết; Kaggle submission ID và Private score chưa có.

| Lần chạy | Public score từ ảnh Kaggle | Trạng thái |
|---|---:|---|
| SPECTER2 fine-tuned | **0.65576** | Giữ CSV, pipeline và OOF |
| BGE + lexical ensemble | 0.63258 | Đã xóa pipeline/submission thử khỏi repo |
| Stacked Ridge | 0.61972 | Đã xóa submission và script xuất stacking |

Điểm Public chỉ là lịch sử do người dùng cung cấp, không được dùng để dò ngưỡng hay trọng số cho lần thử tiếp theo. Lịch sử và giao thức validation được ghi trong tài liệu bàn giao; repo không giữ bảng kết quả riêng của các phương án đã loại.

## Cách chạy và kiểm tra

Chạy tại thư mục gốc repo. Các kiểm tra CSV và đánh giá OOF không cần GPU:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts/validate_submission.py --submission submissions/final/specter2_priority.csv --test data/Test.csv
.\.venv\Scripts\python.exe scripts/evaluate.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

`evaluate.py` đọc OOF đã lưu và threshold của lần chạy tốt nhất, không train hoặc tìm threshold mới. Kết quả nằm trong [`reports/evaluation/`](reports/evaluation/): điểm từng fold, trung bình/độ lệch chuẩn, phân tích venue, nhãn và ví dụ lỗi.

Để chạy lại phương pháp trên Colab, mở [`notebooks/train_specter2_priority_colab.ipynb`](notebooks/train_specter2_priority_colab.ipynb), chọn T4 GPU, rồi Run all. Bản này kèm mã nguồn và dữ liệu. Dùng notebook trong repo sau cleanup để có bundle mới đã loại bỏ các pipeline cũ.

Để chạy từ checkout với kernel/môi trường CUDA có PyTorch phù hợp:

```powershell
python -m pip install "transformers>=4.41,<5"
python scripts/train_specter2.py --threshold 0.25 --output submissions/candidates/specter2_priority.csv
```

[`notebooks/train_specter2_priority.ipynb`](notebooks/train_specter2_priority.ipynb) là notebook chạy từ checkout. Cài PyTorch CUDA theo môi trường máy; `requirements.txt` không tự cài PyTorch. CPU được hỗ trợ nhưng fine-tuning sẽ chậm. Lệnh train ghi candidate mới và có thể ghi đè OOF trong `results/`; nên dùng checkout riêng khi phát triển. CSV trong `submissions/final/` không bị lệnh trên ghi đè.

**Giới hạn tái lập:** ZIP gốc chưa lưu checkpoint đã train, raw test scores trước threshold, commit model Hugging Face hoặc danh sách phiên bản package Colab. Có thể chạy lại phương pháp, nhưng không bảo đảm tạo CSV giống từng byte. Dùng CSV đã giữ nếu cần đúng artifact đã nộp.

## Phương pháp đang giữ

- Encoder `allenai/specter2_base` + regression head trên CLS; fine-tune bằng MSE với target `(Label - 1) / 4`.
- Input gồm title, venue, year và authors được cung cấp; không có abstract bổ sung. DOI chưa dùng trong model này.
- 5 fold `StratifiedGroupKFold`, seed 42, group theo title đã chuẩn hóa. Các title rỗng có group riêng theo ID.
- Batch size 2, gradient accumulation 8, max length 128, learning rate 2e-5, tối đa 3 epoch, mixed precision và gradient checkpointing.
- Best epoch từng fold: `[3, 1, 3, 3, 3]`; final model train toàn bộ dữ liệu 3 epoch. Score được clip về `[0,1]`; dưới 0.25 gán priority 0.
- Regression là phương pháp thực chất thuộc nội dung môn học.

## Metric và bằng chứng hiện có

Theo phần Evaluation được cung cấp: gain = `(Label - 1) / 4`, trọng số vị trí = `1 / log2(rank + 1)`. Relevance là gain trung bình có trọng số; coverage là recall của bài có `Label > 1`; điểm là harmonic mean của hai thành phần. Priority 0 loại bài, priority dương chọn bài; tie-break bằng ID dạng chuỗi. Không chuyển priority thành nhãn 1–5, không thêm title-diversity penalty. Câu về title similarity ở Overview mâu thuẫn với định nghĩa Evaluation chi tiết.

| Phạm vi OOF SPECTER2 | Score trung bình | Relevance | Coverage |
|---|---:|---:|---:|
| Toàn bộ validation | 0.64469 | 0.52998 | 0.82792 |
| Chỉ venue xuất hiện trong test | 0.62014 | 0.51103 | 0.79529 |

Độ lệch chuẩn score giữa 5 fold tương ứng là 0.01483 và 0.01677. **Đây là OOF thăm dò**: nhãn validation đã tham gia chọn epoch và threshold. Không coi đó là ước lượng không thiên lệch, cũng không so ngang với nested validation của BGE (0.61273).

Train có ICLP nhưng test không có. CAV và LICS chiếm 408/596 bài test. Việc chỉ lọc venue không tái tạo chính xác tỷ lệ venue hoặc cách chia Public/Private. Train/test có 3 DOI chuẩn hóa giao nhau: cần kiểm tra group theo cả DOI và title trước thí nghiệm mới; không tự sao chép nhãn. Loader sửa cấu trúc 485 dòng CSV test bằng venue/year anchor; không sửa nhãn.

## Các tệp chính và bàn giao

- `scripts/train_specter2.py`: pipeline SPECTER2 duy nhất. Sau cleanup chỉ đổi import hàm chuẩn hóa title sang `src/data/text.py`; thân hàm và logic train giữ nguyên. Manifest lưu riêng hash mã gốc và mã hiện tại.
- `scripts/evaluate.py`: phân tích lại bằng chứng OOF đã giữ.
- `scripts/validate_submission.py`, `src/metrics.py`, `src/data/data.py`: kiểm tra định dạng, metric và loader.
- `results/metrics/specter2_run.json`, `results/predictions/specter2_oof.csv`, `results/tables/specter2_cv_threshold_sweep.csv`: artifact gốc được giữ và cho phép Git theo dõi.
- `src/data/text.py`: hàm chuẩn hóa title để tạo group, đã tách khỏi script train baseline cũ.
- Đã xóa notebook EDA cũ, code train Ridge/Logistic/stacking/BGE, scaffold train/model/config không dùng và kết quả cũ. Hai notebook train còn lại đều phục vụ SPECTER2; bundle Colab chỉ chứa SPECTER2 và dependency cần thiết.

Đọc [`reports/HANDOFF.md`](reports/HANDOFF.md) trước khi phát triển tiếp: tài liệu đối chiếu report nhóm trước, chỉ ra điểm yếu hiện tại và có đoạn yêu cầu có thể chuyển nguyên văn cho người tiếp tục. Việc dọn dẹp áp dụng cho repo; các ZIP nguồn trong Downloads và notebook từng tải lên Drive vẫn là bản lưu độc lập.
