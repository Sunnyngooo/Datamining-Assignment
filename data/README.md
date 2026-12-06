# Dữ liệu

| Đường dẫn | Nội dung | Dùng bởi |
|---|---|---|
| `raw/` | File gốc tải từ Kaggle (`train.csv`, `Test.csv`, `Submission.csv`), dòng kết thúc CRLF. **Không sửa.** | Lưu làm bản gốc |
| `train.csv`, `Test.csv`, `Submission.csv` | Cùng nội dung với `raw/`, chỉ đổi kết thúc dòng sang LF | Toàn bộ code (`src/data/data.py`) |
| `folds/bge_oof_folds.csv` | **5 fold chính** (cột `id`, `fold` = 1–5) | Pipeline chính và mọi thử nghiệm "aligned" |
| `folds/folds.csv` | Fold cũ (0–4, chia khác) từ notebook chuẩn bị dữ liệu đầu tiên | Một số notebook thử nghiệm cũ |
| `cleaned/` | Dữ liệu đã làm sạch kèm abstract lấy từ Semantic Scholar (`abstracts_cache.jsonl`). Giữ ở `data/` vì notebook của `lexical_and_stacking`, `specter2_first_runs` và script của `specter2_aligned` cùng đọc. | Các thử nghiệm abstract (không dùng trong pipeline chính) |

## Đọc dữ liệu

Luôn đọc bằng `src.data.data.load_input`. `Test.csv` có **485 dòng** mà danh sách tác giả không nằm trong ngoặc kép, nên bị tách thành nhiều cột. Hàm này ghép lại các dòng đó: tìm đúng một cặp venue/năm làm mốc và kiểm tra cột cuối là DOI hoặc URL. File không khớp định dạng sẽ báo lỗi thay vì đọc sai im lặng.

## Fold

`folds/bge_oof_folds.csv` = `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`, phân tầng theo `Label` và nhóm theo tiêu đề đã chuẩn hóa (tiêu đề trống thì mỗi bài một nhóm). Nhờ vậy các bài trùng tiêu đề không bao giờ nằm ở cả phần học lẫn phần chấm thử. Tạo lại hoặc kiểm tra:

```bash
python scripts/make_folds.py           # kiểm tra file đang có
python scripts/make_folds.py --write   # ghi lại file
```

Cần đúng `scikit-learn==1.6.1`; với phiên bản này file được tái tạo giống hệt từng byte.

## Dữ liệu bên ngoài

- Mô hình ngôn ngữ huấn luyện sẵn `allenai/specter2_base` (Hugging Face, revision `3447645e1def9117997203454fa4495937bfbd83`), tải khi chạy notebook.
- Abstract trong `cleaned/` (Semantic Scholar API) và dữ liệu OpenAlex chỉ dùng trong các thử nghiệm đã loại; pipeline chính không dùng.
- Phân tích KMeans fit TF-IDF trên tiêu đề của cả train và test (không dùng nhãn). Rules của môn yêu cầu khai báo việc dùng metadata của test như vậy.
