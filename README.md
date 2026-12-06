# CO3029 — Gợi ý thứ tự đọc bài báo (Paper Reading Priority)

Bài tập lớn môn Khai phá dữ liệu (CO3029). Hệ thống gán một **priority** cho từng bài trong 596 bài test, quyết định bài nào được gợi ý và đọc theo thứ tự nào. Điểm của cuộc thi là trung bình điều hòa giữa **relevance** (bài tốt đứng đầu) và **coverage** (không bỏ sót bài đáng đọc).

**Hệ thống cuối cùng:** fine-tune `allenai/specter2_base` trên tiêu đề và metadata, với hai đầu ra: **hồi quy** điểm hữu ích `(Label − 1)/4` và **phân loại** phụ `Label > 1`. Mô hình được train 4 epoch × 8 seed × 5 fold, lấy trung bình theo seed, rồi gợi ý **358/596 bài** có điểm dự đoán cao nhất.

## Nhóm

| Thông tin | Giá trị |
|---|---|
| Tên nhóm trên Kaggle | TODO |
| Thành viên (họ tên – MSSV – đóng góp) | TODO |
| Commit cuối dùng cho report | TODO |

## Kết quả

| Bản nộp | OOF (seed lấy mẫu 42 / 137) | Public | ID submission |
|---|---:|---:|---|
| **Final chính:** [`submission_title_e4_8seed_top358.csv`](submissions/final/submission_title_e4_8seed_top358.csv) | **0.62762 / 0.62639** | 0.66049 | TODO |
| Final phụ: [`aligned_specter_upper_tail_rerank_top358_trial.csv`](submissions/final/aligned_specter_upper_tail_rerank_top358_trial.csv) | mốc so sánh | 0.66879 | 59290828 |
| Baseline: luật kết hợp (Apriori) | 0.5606 / 0.5582 | không nộp | — |
| Baseline: KMeans (tỷ lệ đáng đọc của cụm) | 0.5332 / 0.5307 | không nộp | — |
| Baseline: chỉ tỷ lệ đáng đọc theo venue | 0.5008 / 0.4979 | không nộp | — |

Bản chính được chọn theo OOF chứ không theo Public. Lý do: Public chỉ chấm trên 298 bài; hai bản final chỉ khác nhau 13/358 bài; và tương quan giữa chênh lệch trên Public và trên Private đo được chỉ **+0.06**. Xem [bàn giao 06/12](docs/handoffs/2026-12-06_handoff.md) và [`submissions/README.md`](submissions/README.md).

## Phương pháp

```
train.csv / Test.csv (title, venue, year, authors)
        │  src/data/data.py: đọc và sửa 485 dòng Test.csv bị lệch cột
        ▼
"Title: … [SEP] Venue: …; Year: …; Authors: …"   (tối đa 128 token)
        │
        ▼
SPECTER2 fine-tune, 2 đầu ra
  • hồi quy gain = (Label−1)/4          (MSE)          ← dùng để xếp hạng
  • phân loại Label > 1                 (BCE × 0.2)    ← mục tiêu phụ khi train
4 epoch × 8 seed × 5 fold (data/folds/bge_oof_folds.csv)
        │
        ▼
Trung bình gain theo 8 seed (mỗi seed = trung bình 5 mô hình fold)
        │
        ▼
Chọn 358/596 bài có gain cao nhất → priority = gain − min + 1; các bài còn lại priority = 0
```

| Phương pháp của môn | Vai trò |
|---|---|
| **Hồi quy** | Đầu ra chính của SPECTER2; trực tiếp tạo ra priority |
| **Phân loại** | Đầu ra phụ (`Label > 1`), huấn luyện cùng để encoder học ranh giới "đáng đọc" |
| **Luật kết hợp (Apriori)** | Phân tích sở thích theo cụm từ tiêu đề; baseline gợi ý dựa trên luật ([`insight_rules_clusters.py`](scripts/insight_rules_clusters.py)) |
| **Phân cụm (KMeans)** | Bản đồ chủ đề và phân tích lỗi theo cụm; baseline gợi ý theo cụm |

Các nhánh trong thiết kế ban đầu (TF-IDF Ridge, embedding đông lạnh + metadata, kNN-gain, ensemble nhiều nhánh, phạt độ bất đồng giữa seed) đều đã được thử và bị loại vì không vượt tiêu chí. Kết quả từng nhánh: [bàn giao 06/12](docs/handoffs/2026-12-06_handoff.md) và [nhật ký thử nghiệm](docs/experiment_log.md).

## Cấu trúc repo

```
├── data/                    Dữ liệu Kaggle, fold, và data/cleaned/ — xem data/README.md
├── notebooks/
│   ├── 01_eda.ipynb                              Phân tích dữ liệu
│   └── 02_train_specter2_e4_8seed_kaggle.ipynb   Pipeline chính (train trên Kaggle)
├── scripts/                 make_folds, phân tích OOF, insight, validate (đường chạy chính)
├── experiments/             Thử nghiệm đã loại, mỗi chủ đề một thư mục — xem experiments/README.md
├── src/                     Đọc dữ liệu (data/), chuẩn hóa tiêu đề, metric của cuộc thi (metrics.py)
├── results/
│   ├── model/               Output notebook 02 (runs/, OOF, summary, manifest)
│   ├── analysis/            So sánh cấu hình, Public vs Private, ca lỗi
│   └── insights/            Bảng luật kết hợp, bảng cụm, điểm baseline
├── submissions/             final/, history/, registry.csv — xem submissions/README.md
├── docs/                    Nhật ký thử nghiệm và các bản bàn giao
├── reports/                 Report cuối kỳ
└── tests/                   Unit test của đường chạy chính (metric, file nộp)
```

## Tái lập

### 1. Môi trường

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

- Phần phân tích chạy trên CPU, đã kiểm tra với Python 3.13 và đúng các phiên bản trong `requirements.txt`. **`scikit-learn==1.6.1` là bắt buộc** để tạo lại fold giống hệt.
- Phần train chạy trên Kaggle với thư viện có sẵn. Lần chạy của bản final dùng torch 2.11.0+cu130 và transformers 5.20.2 (ghi trong `results/model/manifest.json`).
- Seed: train dùng 42, 123, 456, 7, 2024, 31337, 777, 1001 (seed thực của mỗi mô hình = seed + 1000 × fold); fold dùng `random_state=42`; đánh giá OOF dùng seed lấy mẫu 42 và 137; KMeans dùng `random_state=42`.

### 2. Fold

```bash
python scripts/make_folds.py        # kỳ vọng: "Khớp với data/folds/bge_oof_folds.csv: 100.0%"
```

### 3. Train (Kaggle, GPU)

1. Tạo một Kaggle Dataset ở chế độ **Private**, gồm `data/train.csv`, `data/Test.csv` và `data/folds/bge_oof_folds.csv`.
2. Import [`notebooks/02_train_specter2_e4_8seed_kaggle.ipynb`](notebooks/02_train_specter2_e4_8seed_kaggle.ipynb), Add Input là dataset vừa tạo.
3. Settings: Accelerator **GPU T4 x1**, **Internet On** (để tải SPECTER2 từ Hugging Face).
4. **Save Version → Save & Run All**. Lần chạy ngày 06/12 mất **1.84 giờ** cho 120 lượt train (3 cấu hình epoch × 8 seed × 5 fold). Muốn chỉ tái tạo bản final thì đặt `EPOCH_CONFIGS = [4]` để giảm còn 40 lượt.
5. Tải `co3029_epochs_seeds_results.zip` từ tab Output và giải nén: thư mục `runs/` → `results/model/runs/`, các file trong `results/` → `results/model/`, file `submission_title_e4_8seed_top358.csv` → `submissions/final/`.

### 4. Đánh giá, phân tích và kiểm tra (CPU, dưới 1 phút)

```bash
python scripts/analyze_epochs_seeds.py
python scripts/simulate_public_noise.py
python scripts/insight_rules_clusters.py
python scripts/export_taught_baselines.py
python scripts/validate_submission.py --submission submissions/final/submission_title_e4_8seed_top358.csv --test data/Test.csv
pytest -q               # 12 passed nếu chưa cài torch; 22 passed nếu có torch và transformers
```

Kết quả kỳ vọng (từ các file `.npz` có sẵn trong repo):

| Đại lượng | Giá trị | Ở đâu |
|---|---|---|
| OOF e4_8seed (seed lấy mẫu 42 / 137) | 0.62762 / 0.62639 | `results/analysis/configs.csv` |
| Δ e4_8seed so với mốc e3_3seed | +0.00259 / +0.00275, thắng 3/5 fold | như trên |
| Tương quan chênh lệch Public–Private | 0.056 | `analysis/public_private.json` |
| Độ lệch chuẩn điểm Public (298 bài) | 0.0215 | output `simulate_public_noise.py` |
| Apriori / KMeans (OOF, seed 42) | Apriori 0.5606 (giống nhau trên mọi nền tảng); KMeans ≈ 0.533 trên Linux, 0.528 trên Windows | `results/insights/rule_recommender_scores.csv`, output `export_taught_baselines.py` |
| Bản final chính khác bản phụ | 13 bài vào / 13 bài ra | `analysis/test_differences.csv` |

Bảng trong `results/insights/` được tạo trên Linux (Python 3.13, đúng phiên bản trong `requirements.txt`). Phần KMeans/SVD có thể lệch nhẹ giữa các nền tảng: vài bài ở ranh giới đổi cụm, silhouette lệch khoảng ±0.01; kết luận theo cụm không đổi. Chạy lại script sẽ ghi đè bảng đã commit; khôi phục bằng `git checkout -- results/insights`.

### 5. Kiểm tra file nộp

Dùng `scripts/validate_submission.py` như trên (kỳ vọng `VALID: 596 unique test IDs`). SHA-256 của hai bản final nằm trong [`submissions/final/manifest.json`](submissions/final/manifest.json).

## Đánh giá cục bộ

- **OOF theo tỷ lệ venue của test:** từ dự đoán OOF của các bài thuộc 4 venue có trong test, rút 500 danh sách × 596 bài theo đúng số bài mỗi venue của test (seed 42 và 137), chọn top 358, chấm bằng metric chính thức trên hai nửa 298 bài (giống Public/Private) rồi lấy trung bình. Mọi phương án được so sánh trên **cùng** các danh sách này.
- **Outer fold:** điểm riêng của từng fold, dùng để đếm số fold thắng.
- **Tiêu chí nhận một phương án (đặt trước khi chạy):** Δ ≥ +0.001 ở **cả hai** seed lấy mẫu **và** thắng ≥ 3/5 fold so với phương án đang dùng.
- Metric được cài trong [`src/metrics.py`](src/metrics.py) và được kiểm tra bằng `tests/test_metrics.py`.

## Phần cứng, thời gian và giới hạn

- Train: Kaggle GPU T4, khoảng 1.8 giờ. Phân tích: CPU, dưới 1 phút.
- Train lại trên GPU có thể làm điểm lệch nhỏ, do tính toán trên CUDA không hoàn toàn tất định. Muốn khớp đúng từng byte thì dùng các file `.npz` và CSV đã lưu.
- Notebook cần Internet để tải SPECTER2.
- **Bản final phụ (0.66879) không tái lập hoàn toàn được từ repo:** nó dùng kết quả OOF của các lần chạy trước, lưu ngoài repo. Quy trình tạo ra nó được ghi trong [nhật ký thử nghiệm](docs/experiment_log.md).
- **Dùng metadata của test không kèm nhãn:** phân tích KMeans fit TF-IDF trên tiêu đề của cả train và test. Pipeline chính không dùng thông tin này.

## Tài liệu

- [Bàn giao 06/12/2026](docs/handoffs/2026-12-06_handoff.md): thử nghiệm epoch/seed, phân tích nhiễu Public, Apriori, KMeans, các quyết định đã chốt.
- [Bàn giao 05/12/2026](docs/handoffs/2026-12-05_handoff.md) và [nhật ký thử nghiệm](docs/experiment_log.md): toàn bộ các hướng đã thử trước đó.
- [`data/README.md`](data/README.md): nguồn dữ liệu, cách đọc, fold, dữ liệu bên ngoài.
