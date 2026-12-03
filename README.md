# CO3029 — Paper Reading Priority

Bản có điểm Public cao nhất đã ghi nhận là [`aligned_specter_upper_tail_rerank_top358_trial.csv`](submissions/candidates/aligned_specter_upper_tail_rerank_top358_trial.csv), đạt **0.66879** theo ảnh kết quả của nhóm ngày 03/12/2026. Bản này xếp lại cùng 358 bài từ [bản title gốc 0.66859](submissions/candidates/aligned_specter_title_gain_60_top358.csv). Bản title dùng `raw_gain` của SPECTER2 title + metadata, trung bình 5 fold × 3 seed. Điểm Private chưa có.

Xem [nhật ký thử nghiệm](#nhật-ký-thử-nghiệm) để biết mô hình nào đã thử, đạt bao nhiêu và vì sao giữ hoặc dừng. Artifact lịch sử được theo dõi trong `submissions/final/` là bản SPECTER2 0.65576.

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
2. `src/data/data.py` reads and repairs malformed input rows in memory. `scripts/package_aligned_oof_inputs.py` packages the aligned training workflow.
3. Train aligned branches on the five reference folds grouped by normalized title. Newer rankers also exclude training records with a DOI shared by their held-out rows.
4. Build ensemble + selection/ordering policy from OOF evidence.
5. Emit `id,priority` and validate with `scripts/validate_submission.py`.

### What we deliberately do not do

- Treat Public leaderboard tuning as proof of generalization.
- Use MMR / diversity reranking as the coverage mechanism (coverage is recall of worthwhile papers under the Evaluation metric).
- Submit discrete 1–5 labels instead of continuous priorities.

## Nhật ký thử nghiệm

### Kết quả Kaggle đã ghi nhận

Các điểm Public dưới đây đến từ ảnh hoặc ghi nhận của nhóm. Điểm Private của các lần chạy đều chưa có. Các lần thử mới dùng OOF để đánh giá cách chọn và xếp bài. Điểm Public được ghi riêng để theo dõi kết quả đã nộp.

| Submission hoặc phương pháp | Public | Ghi chú |
|---|---:|---|
| [`aligned_specter_upper_tail_rerank_top358_trial.csv`](submissions/candidates/aligned_specter_upper_tail_rerank_top358_trial.csv) | **0.66879** | Public cao nhất đã ghi nhận. Giữ cùng 358 bài của bản title, đổi thứ tự theo model dự đoán nhãn 4–5. |
| [`aligned_specter_title_gain_60_top358.csv`](submissions/candidates/aligned_specter_title_gain_60_top358.csv) | 0.66859 | Mốc title gốc. 358/596 bài, 15 lượt train title + metadata. |
| Rank blend được ghi trong README phiên trước | 0.65898 | Chưa xác nhận tên CSV tương ứng. |
| `specter2_cleaned.csv` | 0.65862 | Mốc Public trước bản title đa seed. |
| `03_adjusted_specter2_75_25.csv` | 0.65849 | Bản ghép đã nộp. |
| `submission_abstract_multiseed_v3.csv` | 0.65662 | SPECTER2 có abstract, lần chạy trước khi đồng bộ fold. |
| `blend_s2_knn_a0.9_k360.csv` | 0.65660 | SPECTER2 + kNN, chọn 360 bài. |
| `blend_s2_tfidf_a0.9_k380.csv` | 0.65636 | SPECTER2 + TF-IDF, chọn 380 bài. |
| [`specter2_priority.csv`](submissions/final/specter2_priority.csv) | 0.65576 | Artifact lịch sử, threshold 0.25, chọn 333 bài. Có [manifest](submissions/final/manifest.json) và [registry](submissions/registry.csv). |
| `specter2_seeds_lam0.25_k380.csv` | 0.65502 | Bản đa seed trước lần chạy đồng bộ, chọn 380 bài. |
| [`bge_lexical_nested_v2.csv`](submissions/submitted/bge_lexical_nested_v2.csv) | 0.63258 | BGE + lexical. |
| [`stacked_ridge_alpha5_threshold025.csv`](submissions/submitted/stacked_ridge_alpha5_threshold025.csv) | 0.61972 | Stacked Ridge, alpha 5, threshold 0.25. |
| [`aligned_specter80_ordinal20_top358_trial.csv`](submissions/candidates/aligned_specter80_ordinal20_top358_trial.csv) | Chưa ghi nhận | CSV thử đã kiểm tra đủ 596 ID. Chọn 358 bài, trùng 355 bài với bản chính. |
| `rank_blend_specter2_75_bge20_stack5_top333.csv`, `rank_blend_top_candidate_80_abstract20_top333.csv`, `rank_blend_best90_bge10_top333.csv` | Chưa đối chiếu từng file | Ba CSV rank blend local. Giữ nguyên ghi nhận 0.65898 ở hàng riêng cho tới khi xác nhận tên file. |

SHA-256 của CSV xếp lại 0.66879 là `560727dff08506f98c961ca992744b74da508a39224a6edd83bddc5cc397d426`.
SHA-256 của CSV title gốc 0.66859 là `08542d6c6fd0906ef2ceeee671ac5784219f72fedb27c9e7f20dfe8c7e4ab99b`. Bảy CSV đã kiểm tra được lưu trong [`submissions/candidates/`](submissions/candidates/) và ghi trong [registry](submissions/registry.csv). Git bỏ qua candidate mới theo mặc định. Các ZIP kết quả và phần lớn output OOF trong `results/experiments/` được giữ local để chạy lại.

### OOF theo tỷ lệ venue của test

Cùng 500 mẫu ghép cặp, mỗi mẫu 298 bài OOF, lấy theo tỷ lệ CAV, KR, LICS và LPNMR của test. Mặc định chọn 60% bài theo score, tương ứng 358/596 trên test. Cột Δ so với SPECTER2 title ở cùng tỷ lệ chọn. Các mẫu có thể trùng bài và dùng để kiểm tra độ ổn định. Điểm này dùng một giao thức khác điểm Kaggle Public hoặc Private.

| Thử nghiệm | OOF trung bình | Δ | Kết luận |
|---|---:|---:|---|
| SPECTER2 title đa seed, top 358 | **0.62559** | 0 | Mốc so sánh và nguồn CSV chính. |
| Cùng model, top 333 | 0.62381 | −0.00178 | Top 358 thắng 61,6% mẫu. |
| Cùng model, top 387 | 0.62469 | −0.00090 | So độ nhạy với số lượng bài. |
| SPECTER2 ordinal, 5 fold × 1 seed | 0.62107 | −0.00452 | Train bốn ngưỡng nhãn. Dừng bản độc lập. [Kaggle](https://www.kaggle.com/code/lancheese1906/co3029-specter-ordinal-oof) |
| 80% title + 20% ordinal | 0.62631 | +0.00072 | Thắng 4/5 fold và 60,6% mẫu. Xuất riêng CSV thử, vẫn ưu tiên bản chính. |
| Hiệu chỉnh residual từ venue, năm và cấu trúc title | 0.62545 | −0.00014 | Ridge fit trong từng fold gốc, hiệu chỉnh co nhỏ. Dừng. |
| Hiệu chỉnh residual thêm kernel và abstract đủ tin cậy | 0.62540 | −0.00019 | Dừng. |
| MiniLM + TF-IDF ordinal độc lập | 0.60500 | −0.02059 | Bốn logistic head trên embedding cố định và lexical features. Dừng. |
| 80% title + 20% MiniLM ordinal | 0.62484 | −0.00075 | Dừng. |
| Lịch sử tác giả độc lập | 0.52038 | −0.10521 | Ridge trên tên chuẩn hóa, dùng nhãn từ các fold khác. |
| Title + hiệu chỉnh theo lịch sử tác giả | 0.62488 | −0.00071 | Có tín hiệu lịch sử cho 49,1% bài OOF. Dừng. |
| 80% title + 20% model lịch sử tác giả | 0.62510 | −0.00049 | Dừng. |
| LambdaRank trên score title, ordinal và metadata | 0.57158 | −0.05401 | LightGBM học xếp hạng trong từng fold gốc. Dừng. |
| 75% rank title + 25% LambdaRank | 0.62567 | +0.00008 | Thấp hơn mốc rank title thuần 0.62587. Dừng. |
| Pairwise MLP trên BGE + MiniLM cố định | 0.59910 | −0.02649 | 5 fold × 3 seed. Dừng bản độc lập. |
| 75% title + 25% pairwise MLP | 0.62548 | −0.00011 | Dừng. |
| DeBERTa-v3-small pairwise độc lập | 0.57457 | −0.05102 | Title, venue, year. Fine-tune hai lớp cuối, 5 fold × 3 epoch. Dừng cấu hình này. [Kaggle](https://www.kaggle.com/code/lancheese1906/co3029-deberta-pairwise) |
| 75% title + 25% DeBERTa pairwise | 0.62465 | −0.00094 | Thắng 2/5 fold. Notebook không xuất CSV. |

### OOF các thử nghiệm trước khi cố định tỷ lệ venue

Các phép thử này cũng dùng 500 mẫu ghép cặp, mỗi mẫu 298 bài từ những venue xuất hiện trong test, lấy ngẫu nhiên theo phân bố OOF. So từng hàng với đúng mốc và tỷ lệ chọn ghi trong bảng.

| Thử nghiệm | Mốc cùng giao thức | OOF | Δ | Kết luận |
|---|---:|---:|---:|---|
| BGE two-head meta-stack | 0.61883 (BGE rank) | 0.61718 | −0.00165 | BGE nested native đạt 0.61625, one-head Ridge đạt 0.61688. |
| Title + abstract, chọn 60% theo raw gain | 0.63335 (title) | 0.62953 | −0.00383 | Abstract không cho mức tăng ổn định. |
| Rank blend 80% title + 20% abstract, tỷ lệ 333/596 | 0.63119 (title raw) | 0.63236 | +0.00117 | Thắng 3/5 fold. |
| Rank blend 85% title + 15% BGE, tỷ lệ 333/596 | 0.63119 (title raw) | 0.63246 | +0.00126 | Thắng 3/5 fold. |
| Ridge stack title, abstract và BGE, tỷ lệ 333/596 | 0.63119 (title raw) | 0.63176 | +0.00056 | Thắng 3/5 fold. |
| Chỉ ghép 20% abstract khi khớp title ≥ 0.95, tỷ lệ 333/596 | 0.63119 (title raw) | 0.63192 | +0.00072 | Thắng 3/5 fold. Test có 405/596 bài đạt mức khớp này. |
| Chọn bài theo `P(Label > 1)`, xếp theo gain, tỷ lệ 60% | 0.63336 (rank title) | 0.63126 | −0.00211 | Dừng cách chọn bằng xác suất thuần. |
| Chọn theo 75% rank gain + 25% rank xác suất, tỷ lệ 60% | 0.63336 (rank title) | 0.63387 | +0.00051 | Thắng 3/5 fold. |
| Ghép 20% kernel BGE + TF-IDF + metadata, tỷ lệ 60% | 0.63336 (rank title) | 0.63394 | +0.00058 | Thắng 3/5 fold. |
| Ghép kernel và dùng cả gain lẫn xác suất để chọn, tỷ lệ 60% | 0.63336 (rank title) | 0.63483 | +0.00146 | Thắng 4/5 fold, 63% mẫu. Mức tăng nhỏ nên giữ bản title thuần. |

Ở nhóm 1.364 bài OOF có abstract dài ít nhất 100 ký tự và title similarity ≥ 0.95, điểm tính trên cả nhóm là **0.60074** cho title và **0.60012** cho title + abstract. Khi chỉ lọc venue và tính trên cả 2.038 bài OOF, hai điểm tương ứng là **0.61681** và **0.61349** ở tỷ lệ chọn 333/596.

### 03/12/2026 — Chọn số bài theo relevance và coverage ước tính

Giữ thứ tự `raw_gain` từ SPECTER2 title. Fit hồi quy tuyến tính để hiệu chỉnh gain và logistic để hiệu chỉnh `P(Label > 1)`. Mỗi fold gốc có bốn nhóm calibration, mỗi bài nhận dự đoán từ model hiệu chỉnh đã giữ nhóm title của bài đó ngoài tập fit. Tìm cutoff trong khoảng 55–70% bằng harmonic mean của relevance và coverage ước tính. Thử thêm cách lấy trung điểm giữa cutoff ước tính và mốc 358.

Giao thức mới lấy 500 danh sách OOF, mỗi danh sách 596 bài theo tỷ lệ venue của test. Chọn và xếp bài trên cả danh sách, sau đó tính metric riêng trên hai nửa 298 bài và lấy trung bình. Chạy thêm 500 danh sách lấy ngẫu nhiên từ các venue có trong test. Cả hai cách lấy mẫu đều dùng cùng danh sách và cách chia cho mọi phương án. Giao thức này khác các bảng ở trên, nơi bước chọn bài diễn ra trên từng mẫu 298 bài.

| Phương án | Số bài nếu áp dụng lên test | OOF hai nửa, cùng tỷ lệ venue | Δ so với top 358 | OOF hai nửa, lấy ngẫu nhiên |
|---|---:|---:|---:|---:|
| Top 358 hiện tại | 358 | **0.62612** | 0 | 0.63259 |
| Top 333 | 333 | 0.62433 | −0.00178 | 0.63020 |
| Top 387 | 387 | 0.62541 | −0.00070 | 0.63367 |
| Cutoff thích ứng | 371 | 0.62513 | −0.00099 | 0.63223 |
| Trung điểm giữa cutoff thích ứng và top 358 | 364 | 0.62560 | −0.00052 | 0.63250 |

Cutoff thích ứng thắng **4/5 fold** khi chấm trong từng nhóm giữ riêng, nhưng chỉ thắng **32,4%** danh sách theo tỷ lệ venue của test. Khi tăng số bài từ 358 lên 387, coverage tăng từ **0.78607** lên **0.82779**, còn relevance giảm từ **0.52084** xuống **0.50304**. Giữ bản 358 bài. Thử nghiệm chưa nộp Kaggle và không xuất CSV mới.

Chạy lại bằng [`scripts/evaluate_adaptive_cutoff.py`](scripts/evaluate_adaptive_cutoff.py). Báo cáo local được lưu ở `results/experiments/adaptive_cutoff/` gồm `summary.csv`, `paired_halves.csv`, `test_expected_curve.csv` và `decision.json`.

### 03/12/2026 — Kiểm tra shortlist và xếp lại theo xác suất nhãn 4–5

Giữ tỷ lệ 358/596. Train các model logistic trong từng fold gốc, dùng điểm SPECTER2 title, SPECTER2 ordinal, kernel BGE + TF-IDF và metadata. Mỗi bài OOF được chấm bởi model giữ nhóm title của bài đó ngoài tập fit. Bản xếp lại giữ nguyên danh sách đã chọn và cộng vào `raw_gain` một phần chênh giữa xác suất nhãn ≥ 4 từ model đầy đủ và model đối chiếu chỉ dùng `raw_gain`.

| Phương án | OOF hai nửa, cùng tỷ lệ venue | Δ so với bản chính | OOF hai nửa, lấy ngẫu nhiên | Thắng fold giữ riêng |
|---|---:|---:|---:|---:|
| SPECTER2 title hiện tại | 0.62612 | 0 | 0.63259 | — |
| Lọc frontmatter rất chắc | 0.62612 | 0 | 0.63259 | 0/5 |
| Hạ điểm chọn bài khi `P(Label > 1) < 0.55` | 0.62671 | +0.00059 | 0.63255 | 4/5 |
| 80% title + 10% ordinal + 10% kernel | 0.62629 | +0.00017 | 0.63324 | 2/5 |
| 80% title + 20% ordinal, bản thử trước | 0.62703 | +0.00092 | 0.63315 | 2/5 |
| Xếp lại 358 bài theo tín hiệu nhãn 4–5 | 0.62621 | +0.00010 | 0.63271 | 3/5 |

Lọc frontmatter bắt đúng 19 bài nhãn 1 trong train. Cả 4 mục bị nhận diện trong test đều đã nằm ngoài top 358, nên cách lọc này tạo cùng kết quả với bản title gốc. Bản xếp lại thắng 64,0% danh sách theo tỷ lệ venue của test và 67,4% danh sách ngẫu nhiên, với mức tăng trung bình nhỏ. CSV thử sau đó đạt **Public 0.66879**, cao hơn bản title gốc **0.00020**. Bản ordinal có trung bình cao hơn trong phép thử mẫu ghép cặp và thắng 2/5 fold giữ riêng.

Chạy lại bằng [`shortlist_verifier.py`](results/experiments/aligned_specter_ensemble/shortlist_verifier.py) với ZIP SPECTER2, ZIP BGE và output của [notebook ordinal](https://www.kaggle.com/code/lancheese1906/co3029-specter-ordinal-oof). Kết quả local nằm trong `results/experiments/aligned_specter_ensemble/shortlist_verifier/`.

### 03/12/2026 — Ghép cách chọn ordinal với cách xếp nhãn 4–5

So sánh ba cách ghép với bản title, title + ordinal 80/20 và bản xếp lại 0.66879. Cả ba giữ 358/596. Dùng hai seed lấy mẫu, mỗi seed có 500 danh sách cùng tỷ lệ venue của test và 500 danh sách ngẫu nhiên. Mỗi danh sách được chọn trước rồi chấm hai nửa 298 bài. Phép kiểm tra riêng theo fold dùng các nhóm giữ ngoài bước fit model xếp lại.

| Chọn bài → xếp thứ tự | OOF cùng tỷ lệ venue, seed 42 / 137 | Δ so với xếp lại 0.66879, seed 42 / 137 | Thắng fold giữ riêng so với xếp lại |
|---|---:|---:|---:|
| Title → title + hiệu chỉnh nhãn 4–5 | 0.62621 / 0.62711 | 0 / 0 | Mốc |
| Ordinal 80/20 → ordinal 80/20 | 0.62703 / 0.62759 | +0.00082 / +0.00048 | Đối chiếu |
| Ordinal 80/20 → title + hiệu chỉnh nhãn 4–5 | 0.62708 / 0.62761 | +0.00086 / +0.00051 | 2/5 ở cả hai seed |
| Title → ordinal 80/20 + hiệu chỉnh nhãn 4–5 | 0.62618 / 0.62706 | −0.00003 / −0.00004 | 3/5 ở cả hai seed |
| Ordinal 80/20 → ordinal 80/20 + hiệu chỉnh nhãn 4–5 | 0.62704 / 0.62757 | +0.00083 / +0.00046 | 3/5 rồi 2/5 |

Bản ghép dùng ordinal để chọn và title đã hiệu chỉnh để xếp đạt trung bình cao nhất ở hai bộ mẫu cùng tỷ lệ venue. Phần tăng so với ordinal độc lập chỉ khoảng 0.00003–0.00004 và bản ghép thắng 2/5 fold giữ riêng trước bản xếp lại. Chưa đủ ổn định để xuất CSV mới. Chạy lại bằng [`ensemble_best_components.py`](results/experiments/aligned_specter_ensemble/ensemble_best_components.py), báo cáo local trong `results/experiments/aligned_specter_ensemble/ensemble_best_components/`.

### Artifact và cách cập nhật nhật ký

- `aligned_specter_oof_results.zip` là kết quả GPU T4 của 30 lượt train, gồm 15 lượt title và 15 lượt có abstract. Có dự đoán trên 2.494 bài OOF, 596 bài test và test score riêng cho từng fold. Để tái tạo CSV 0.66859, lấy trung bình `raw_gain` theo ID từ `test_fold_raw_title_multiseed.csv`, xếp giảm dần theo gain, xử lý hòa bằng ID dạng chuỗi, gán priority từ 358 xuống 1 cho 358 bài đầu và 0 cho các bài còn lại. Đọc điểm từng fold để tránh sai thứ tự do làm tròn trong CSV trung bình.
- Biến thể [Kaggle TPU](https://www.kaggle.com/code/lancheese1906/co3029-aligned-specter-tpu) đã được tạo nhưng không chạy thành công theo ghi nhận của nhóm. Không có điểm TPU.
- Báo cáo local nằm dưới `results/experiments/aligned_specter_ensemble/`. Các file chính là `summary.csv`, `submission_policy_summary.csv`, `submission_venue_matched_samples.csv`, `abstract_subset_scores.csv`, `abstract_gated_comparison.csv`, `<tên-thử-nghiệm>/summary.csv` và log của [ordinal](https://www.kaggle.com/code/lancheese1906/co3029-specter-ordinal-oof) hay [DeBERTa](https://www.kaggle.com/code/lancheese1906/co3029-deberta-pairwise).
- Khi thử thêm, ghi ngày, model và input, fold/seed/epoch, cách chọn và xếp bài, điểm OOF cùng mốc đối chiếu, Public/Private nếu đã có, tên CSV hoặc notebook và quyết định sau thử nghiệm. Ghi cả lần chạy lỗi, lần điểm giảm và lần chưa nộp. Dùng `chưa ghi nhận` cho điểm chưa có.

## Cách chạy và kiểm tra

Chạy tại thư mục gốc repo. Các kiểm tra CSV và đánh giá OOF không cần GPU:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts/validate_submission.py --submission submissions/final/specter2_priority.csv --test data/Test.csv
.\.venv\Scripts\python.exe scripts/evaluate.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

`evaluate.py` đọc OOF đã lưu và threshold của lần chạy tốt nhất, không train hoặc tìm threshold mới. Kết quả nằm trong [`reports/evaluation/`](reports/evaluation/): điểm từng fold, trung bình/độ lệch chuẩn, phân tích venue, nhãn và ví dụ lỗi.

Để chạy lại bản SPECTER2 lịch sử 0.65576 trên Colab, mở [`notebooks/test/train_specter2_priority_colab.ipynb`](notebooks/test/train_specter2_priority_colab.ipynb), chọn T4 GPU và chạy toàn bộ notebook. Bản này kèm mã nguồn và dữ liệu. Xem mục đồng bộ fold bên dưới để chạy lại phương pháp của bản 0.66859.

Để chạy từ checkout với kernel/môi trường CUDA có PyTorch phù hợp:

```powershell
python -m pip install "transformers>=4.41,<5"
python scripts/train_specter2.py --threshold 0.25 --output submissions/candidates/specter2_priority.csv
```

[`notebooks/test/train_specter2_priority.ipynb`](notebooks/test/train_specter2_priority.ipynb) là notebook chạy từ checkout. Cài PyTorch CUDA theo môi trường máy; `requirements.txt` không tự cài PyTorch. CPU được hỗ trợ nhưng fine-tuning sẽ chậm. Lệnh train ghi candidate mới và có thể ghi đè OOF trong `results/`; nên dùng checkout riêng khi phát triển. CSV trong `submissions/final/` không bị lệnh trên ghi đè.

### Three-model rank-blend candidate

This earlier exploratory blend combines the retained SPECTER2, BGE/lexical,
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

An earlier trial combines 90% of the preceding rank blend with 10% of the BGE/lexical rank:

```powershell
.\.venv\Scripts\python.exe scripts\ensemble_submission.py `
  --inputs submissions\candidates\rank_blend_top_candidate_80_abstract20_top333.csv submissions\submitted\bge_lexical_nested_v2.csv `
  --weights 0.9 0.1 --top-k 333 `
  --output submissions\candidates\rank_blend_best90_bge10_top333.csv
```

The Public score for this specific CSV has yet to be confirmed in the experiment log.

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
candidate remains an archived experiment. The current main submission and its Public score are listed above.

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
`manifest.json`. Nhánh title của lần chạy GPU đã tạo ra bản Public 0.66859.
Các thử nghiệm trên cùng fold, gồm abstract, ordinal và DeBERTa pairwise,
được ghi ở nhật ký phía trên.

**Giới hạn tái lập:** ZIP gốc chưa lưu checkpoint đã train, raw test scores trước threshold, commit model Hugging Face hoặc danh sách phiên bản package Colab. Có thể chạy lại phương pháp, nhưng không bảo đảm tạo CSV giống từng byte. Dùng CSV đã giữ nếu cần đúng artifact đã nộp.

### Phương pháp SPECTER2 lịch sử (Public 0.65576)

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

- `scripts/train_specter2.py`: pipeline SPECTER2 lịch sử. Sau cleanup chỉ đổi import hàm chuẩn hóa title sang `src/data/text.py`; thân hàm và logic train giữ nguyên. Manifest lưu riêng hash mã gốc và mã hiện tại.
- `scripts/train_aligned_oof_specter.py`: pipeline tạo OOF và test score cho bản title đa seed đã đạt 0.66859 và nhánh abstract chạy cùng fold.
- `scripts/evaluate.py`: phân tích lại bằng chứng OOF đã giữ.
- `scripts/validate_submission.py`, `src/metrics.py`, `src/data/data.py`: kiểm tra định dạng, metric và loader.
- `results/metrics/specter2_run.json`, `results/predictions/specter2_oof.csv`, `results/tables/specter2_cv_threshold_sweep.csv`: artifact gốc được giữ và cho phép Git theo dõi.
- `src/data/text.py`: hàm chuẩn hóa title để tạo group, đã tách khỏi script train baseline cũ.
- Bundle Colab của lần cleanup chứa pipeline SPECTER2 lịch sử và các dependency cần thiết. Các notebook mới hơn nằm trong `notebooks/` và đường dẫn Kaggle của từng lần chạy có trong nhật ký.

Đọc [`reports/HANDOFF.md`](reports/HANDOFF.md) trước khi phát triển tiếp: tài liệu đối chiếu report nhóm trước, chỉ ra điểm yếu hiện tại và có đoạn yêu cầu có thể chuyển nguyên văn cho người tiếp tục. Việc dọn dẹp áp dụng cho repo; các ZIP nguồn trong Downloads và notebook từng tải lên Drive vẫn là bản lưu độc lập.
