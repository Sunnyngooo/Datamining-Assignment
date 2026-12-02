# CO3029 — Paper Reading Priority

Người dùng báo bản rank blend mới nhất đạt Public **0.65898**; điểm Private chưa biết. CSV đó đang được giữ ở `submissions/candidates/`, còn `submissions/final/` vẫn là artifact SPECTER2 cũ (0.65576). Điểm Public không chứng minh kết quả Private.

The **target architecture** for future iterations is documented below (English). The latest reported rank blend is the best observed Public submission; the locally preserved final artifact is still the older SPECTER2 CSV. Neither Public results nor the exploratory meta-stack below establish Private performance.

## Final architecture

End-to-end pipeline from one paper to a submission priority.

### Goal

Assign a numeric `priority` to each of the 596 test papers so that relevant papers appear early (relevance) while worthwhile papers (`Label > 1`) are not missed (coverage). The official score is the harmonic mean of these two components. We submit `id,priority`; we do not submit predicted 1–5 labels.

External public data (e.g. abstracts), pretrained models, and third-party code may be used under the assignment Rules when identified, cited, and explained.

### Pipeline overview

```
Paper (title, venue, year, authors, doi [+ abstract if retrieved])
        │
        ▼
Feature / score branches (all target gain = (Label − 1) / 4)
  • SPECTER2 fine-tuned regressor (multiple seeds)
  • TF-IDF Ridge (± venue sample weights matching test venue mix)
  • Frozen embedding + metadata model (Ridge / LightGBM)
  • kNN-gain on embeddings (clustering-style signal)
        │
        ▼
Ensemble on out-of-fold predictions
  → s_ens, disagreement (e.g. seed / branch spread)
        │
        ├─ Selection: score_sel = s_ens − λ · disagreement
        │             keep top-k* or threshold τ* (tuned on OOF metric)
        │
        └─ Ordering:  within the shortlist only, blend normalized scores
                      (weights tuned on OOF)
        │
        ▼
priority = order_score if selected, else 0
```

### Branch roles

| Branch | Role |
|---|---|
| SPECTER2 fine-tune | Primary scientific relevance model (regression; satisfies the taught-approach requirement). |
| TF-IDF Ridge | Lexical signal; optional venue reweighting for train–test venue shift. |
| Frozen emb + metadata | Stable tabular/neural hybrid without full fine-tuning cost. |
| kNN-gain | Local preference from nearest training papers (clustering-style). |

### Selection vs ordering

Selection and reading order are **separate**:

1. **Selection** decides shortlist membership (who gets `priority > 0`).
2. **Ordering** ranks only inside the shortlist.

`k*`, `λ`, and blend weights are chosen by nested / grouped OOF validation on the competition metric—not fixed percentages copied from another team.

### Data flow in the repo

1. `data/raw/` — original Kaggle files (read-only).
2. [`notebooks/prepare.ipynb`](notebooks/prepare.ipynb) — clean → `data/cleaned/`, folds → `data/folds/folds.csv`.
3. Train all branches on the same grouped folds (connected components over normalized title / DOI).
4. Build ensemble + selection/ordering policy from OOF evidence.
5. Emit `id,priority` and validate with `scripts/validate_submission.py`.

### What we deliberately do not do

- Treat Public leaderboard tuning as proof of generalization.
- Use MMR / diversity reranking as the coverage mechanism (coverage is recall of worthwhile papers under the Evaluation metric).
- Submit discrete 1–5 labels instead of continuous priorities.

## HISTORY

### Submission được giữ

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

### Three-model rank-blend candidate

The current exploratory blend combines the retained SPECTER2, BGE/lexical,
and stacked Ridge prediction CSVs. Since their raw priority scales differ, the
script converts each model's scores to percentile ranks, blends them with
weights `0.75 / 0.20 / 0.05`, and keeps the top 333 papers (the same shortlist
size as the retained SPECTER2 submission):

```powershell
.\.venv\Scripts\python.exe scripts\ensemble_submission.py
```

The result is written to
`submissions/candidates/rank_blend_specter2_75_bge20_stack5_top333.csv`.
This is a candidate, not the held/final submission. OOF predictions for the
BGE and stacked Ridge branches are not retained, so these weights and shortlist
size are a cautious experiment rather than a validation-optimized choice.

The latest conservative trial preserves 90% of the reported best rank blend
and adds 10% of the BGE/lexical rank:

```powershell
.\.venv\Scripts\python.exe scripts\ensemble_submission.py `
  --inputs submissions\candidates\rank_blend_top_candidate_80_abstract20_top333.csv submissions\submitted\bge_lexical_nested_v2.csv `
  --weights 0.9 0.1 --top-k 333 `
  --output submissions\candidates\rank_blend_best90_bge10_top333.csv
```

The new candidate is a leaderboard trial only; it has not been scored yet.

An additional blend can use any two or more available prediction files, with
one weight per file. For example, combine the latest higher-scoring candidate
with the available abstract candidate:

```powershell
.\.venv\Scripts\python.exe scripts\ensemble_submission.py `
  --inputs submissions\candidates\rank_blend_specter2_75_bge20_stack5_top333.csv C:\Users\ASUS\Downloads\submission_abstract_multiseed_v3.csv `
  --weights 0.8 0.2 --top-k 333 `
  --output submissions\candidates\rank_blend_top_candidate_80_abstract20_top333.csv
```

### Leakage-controlled two-head meta-stack experiment

Run the grouped OOF meta-stack using the archived BGE predictions in Downloads:

```powershell
.\.venv\Scripts\python.exe scripts\train_oof_meta_stack.py
```

This fits a worthwhile-paper classifier and a conditional-gain regressor on
BGE/lexical OOF features, then evaluates the meta-model using grouped splits
inside each BGE outer fold. It writes
`submissions/candidates/two_head_meta_stack_top333.csv` and OOF diagnostics to
`results/experiments/two_head_meta_stack/`. The command also reads the archived
abstract run when available to report its coverage/fold alignment.

On the current 500 paired resamples of 298 test-venue OOF papers, the two-head
stack averaged **0.61718**, versus **0.61883** for a fixed-fraction BGE rank
baseline and **0.61625** for BGE's nested policy. The paired difference versus
the BGE rank baseline was **−0.00165** (5th–95th percentiles: −0.01234 to
0.00824), so this experiment does **not** show a robust improvement and its
candidate should not replace the reported 0.65898 submission based on this
evidence alone.

SPECTER2 was excluded from this strict meta-validation: its saved OOF epoch and
threshold were selected using the corresponding validation labels. The
abstract model was also excluded because its OOF folds differ from BGE's and
aligned nested base predictions were not retained. The archived abstract file
contains abstracts of at least 100 characters for 2,064/3,090 papers (66.8%).
These limitations are recorded in the experiment manifest.

### Chuẩn bị OOF SPECTER2/abstract cùng folds BGE

Pipeline mới tạo raw OOF riêng cho hai nhánh `title_multiseed` và
`abstract_multiseed`. Cả hai dùng cùng 5 folds `StratifiedGroupKFold` của BGE,
cùng ba seed và ba epoch cố định; không early-stop hay chọn threshold bằng
nhãn validation. Tái tạo folds được khóa ở `scikit-learn==1.6.1` vì phiên bản
mới hơn chia khác các fold BGE; script kiểm tra fold-by-fold trước khi train.
Mô hình có hai head: dự đoán gain `(Label - 1) / 4` và xác suất `Label > 1`.
Điểm gain được giữ raw, chưa clipping và chưa chuyển thành submission.
Abstract chỉ được dùng khi `status=matched` và có ít nhất 100 ký tự; độ phủ
và title-similarity được ghi vào manifest để kiểm tra.

Tạo input bundle từ các archive kết quả hiện có:

```powershell
.\.venv\Scripts\python.exe scripts\package_aligned_oof_inputs.py
```

Sau đó mở
[`notebooks/train_aligned_oof_specter_colab.ipynb`](notebooks/train_aligned_oof_specter_colab.ipynb)
trên Colab có GPU, tải lên `results/experiments/aligned_specter_gpu_input.zip`,
chạy notebook và tải về `aligned_specter_oof_results.zip`. Notebook xác thực
fold IDs và abstract IDs trước khi tải model/huấn luyện. Có thể chạy
`scripts\train_aligned_oof_specter.py --validate-only` khi đã giải nén bundle
và truyền `--abstract-matches` cùng `--bge-folds` tới các file trong bundle.

Các bản đã chuẩn bị sẵn để chạy GPU:

- [Colab ready](notebooks/train_aligned_oof_specter_colab_ready.ipynb), đã nhúng nguyên ZIP và kiểm tra SHA-256: [mở trên Colab](https://colab.research.google.com/drive/1Zx41-Z4iqLjLZvyPzEBO9DrKnPcWRGTQ).
- [Kaggle notebook](notebooks/train_aligned_oof_specter_kaggle.ipynb): [phiên Kaggle riêng tư](https://www.kaggle.com/code/lancheese1906/co3029-aligned-specter-oof), dùng [input dataset riêng tư](https://www.kaggle.com/datasets/lancheese1906/co3029-aligned-specter-gpu-input). Kaggle được cấu hình GPU T4 và Internet; code hiện dùng một CUDA GPU.
- [Input ZIP chính xác](results/experiments/aligned_specter_gpu_input.zip), SHA-256 `481ecb5ca0131afea386173eee2a773259826c0713db9ce64b0c9529f0cd124a`. File `.bundle` trong dataset Kaggle có cùng byte với ZIP, chỉ đổi đuôi để tránh tự giải nén khi upload.

Dataset và notebook Kaggle cần quyền của tài khoản sở hữu. Nếu chạy ở tài khoản
khác, tạo dataset riêng từ ZIP trong repo và đổi dataset source tương ứng.
Gói chạy 30 model fit; tải `aligned_specter_oof_results.zip` sau khi hoàn tất để
làm bước meta-stack/ensemble. Gói kết quả raw OOF này không phải submission CSV.

Kết quả gồm `folds.csv`, `oof_*.csv`, `test_raw_*.csv` (trung bình 5 folds),
`test_fold_raw_*.csv` (giữ score từng fold), `training_history.csv` và
`manifest.json`. Chưa có kết quả huấn luyện nào được tạo hoặc được chứng minh
tốt hơn mốc Public 0.65898; cần chạy notebook và làm meta-validation lồng trên
các folds chung trước khi cân nhắc candidate.

**Giới hạn tái lập:** ZIP gốc chưa lưu checkpoint đã train, raw test scores trước threshold, commit model Hugging Face hoặc danh sách phiên bản package Colab. Có thể chạy lại phương pháp, nhưng không bảo đảm tạo CSV giống từng byte. Dùng CSV đã giữ nếu cần đúng artifact đã nộp.

### Phương pháp đang giữ

- Encoder `allenai/specter2_base` + regression head trên CLS; fine-tune bằng MSE với target `(Label - 1) / 4`.
- Input gồm title, venue, year và authors được cung cấp; không có abstract bổ sung. DOI chưa dùng trong model này.
- 5 fold `StratifiedGroupKFold`, seed 42, group theo title đã chuẩn hóa. Các title rỗng có group riêng theo ID.
- Batch size 2, gradient accumulation 8, max length 128, learning rate 2e-5, tối đa 3 epoch, mixed precision và gradient checkpointing.
- Best epoch từng fold: `[3, 1, 3, 3, 3]`; final model train toàn bộ dữ liệu 3 epoch. Score được clip về `[0,1]`; dưới 0.25 gán priority 0.
- Regression là phương pháp thực chất thuộc nội dung môn học.

### Metric và bằng chứng hiện có

Theo phần Evaluation được cung cấp: gain = `(Label - 1) / 4`, trọng số vị trí = `1 / log2(rank + 1)`. Relevance là gain trung bình có trọng số; coverage là recall của bài có `Label > 1`; điểm là harmonic mean của hai thành phần. Priority 0 loại bài, priority dương chọn bài; tie-break bằng ID dạng chuỗi. Không chuyển priority thành nhãn 1–5, không thêm title-diversity penalty. Câu về title similarity ở Overview mâu thuẫn với định nghĩa Evaluation chi tiết.

| Phạm vi OOF SPECTER2 | Score trung bình | Relevance | Coverage |
|---|---:|---:|---:|
| Toàn bộ validation | 0.64469 | 0.52998 | 0.82792 |
| Chỉ venue xuất hiện trong test | 0.62014 | 0.51103 | 0.79529 |

Độ lệch chuẩn score giữa 5 fold tương ứng là 0.01483 và 0.01677. **Đây là OOF thăm dò**: nhãn validation đã tham gia chọn epoch và threshold. Không coi đó là ước lượng không thiên lệch, cũng không so ngang với nested validation của BGE (0.61273).

Train có ICLP nhưng test không có. CAV và LICS chiếm 408/596 bài test. Việc chỉ lọc venue không tái tạo chính xác tỷ lệ venue hoặc cách chia Public/Private. Train/test có 3 DOI chuẩn hóa giao nhau: cần kiểm tra group theo cả DOI và title trước thí nghiệm mới; không tự sao chép nhãn. Loader sửa cấu trúc 485 dòng CSV test bằng venue/year anchor; không sửa nhãn.

### Các tệp chính và bàn giao

- `scripts/train_specter2.py`: pipeline SPECTER2 duy nhất. Sau cleanup chỉ đổi import hàm chuẩn hóa title sang `src/data/text.py`; thân hàm và logic train giữ nguyên. Manifest lưu riêng hash mã gốc và mã hiện tại.
- `scripts/evaluate.py`: phân tích lại bằng chứng OOF đã giữ.
- `scripts/validate_submission.py`, `src/metrics.py`, `src/data/data.py`: kiểm tra định dạng, metric và loader.
- `results/metrics/specter2_run.json`, `results/predictions/specter2_oof.csv`, `results/tables/specter2_cv_threshold_sweep.csv`: artifact gốc được giữ và cho phép Git theo dõi.
- `src/data/text.py`: hàm chuẩn hóa title để tạo group, đã tách khỏi script train baseline cũ.
- Đã xóa notebook EDA cũ, code train Ridge/Logistic/stacking/BGE, scaffold train/model/config không dùng và kết quả cũ. Hai notebook train còn lại đều phục vụ SPECTER2; bundle Colab chỉ chứa SPECTER2 và dependency cần thiết.

Đọc [`reports/HANDOFF.md`](reports/HANDOFF.md) trước khi phát triển tiếp: tài liệu đối chiếu report nhóm trước, chỉ ra điểm yếu hiện tại và có đoạn yêu cầu có thể chuyển nguyên văn cho người tiếp tục. Việc dọn dẹp áp dụng cho repo; các ZIP nguồn trong Downloads và notebook từng tải lên Drive vẫn là bản lưu độc lập.
