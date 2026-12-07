# CO3029 — Paper Reading Priority

## Bản nên dùng hiện tại

- **Bản chính hiện tại đạt Public 0.67191, hạng 8** tại lần kiểm tra ngày 07/12/2026. Bản này dùng compact abstract và thêm tín hiệu từ một mô hình title học biểu diễn abstract trong lúc train. Lượt Kaggle `59477223` khớp SHA-256 với CSV local. Mốc hạng nhất tại thời điểm đó là 0.68281. [CSV 0.67191](submissions/candidates/aligned_specter_with_abstract_teacher_abstract_top358_trial.csv) · [Bảng xếp hạng](https://www.kaggle.com/competitions/assignment-data-mining-261/leaderboard)
- [Ensemble hiệu chỉnh sai số từ bốn encoder](submissions/candidates/aligned_specter_encoder_residual_abstract_top358_trial.csv) đạt **Public 0.66430**, thấp hơn mốc 0.66879 **0.00449** dù tăng 0.00229–0.00278 OOF trong sáu lượt lấy mẫu theo venue. Private chưa ghi nhận. Xem [kết quả thử nghiệm 05/12](#05122026--đồng-thuận-ensemble-và-hiệu-chỉnh-sai-số-từ-bốn-encoder).
- Bản xếp lại nhãn 4–5 đạt **Public 0.66879** và làm mốc đối chiếu cho các lần thử trước ngày 07/12. Bản này giữ 358 bài của bản title 0.66859 và xếp lại theo tín hiệu nhãn 4–5. Bản title dùng `raw_gain` của SPECTER2 title + metadata, trung bình 5 fold × 3 seed. [CSV xếp lại](submissions/candidates/aligned_specter_upper_tail_rerank_top358_trial.csv) · [CSV title](submissions/candidates/aligned_specter_title_gain_60_top358.csv)
- [Bản hiệu chỉnh phân phối nhãn theo venue và năm](submissions/candidates/aligned_specter_grade_prior_grade_prior_ensemble_top358_trial.csv) đạt **Public 0.66640**, thấp hơn mốc 0.66879 **0.00239**. Bản này từng tăng **0.00227–0.00255 OOF** trên ba lượt lấy mẫu theo venue. Xem [bảng đối chiếu](#04122026--hiệu-chỉnh-phân-phối-năm-nhãn-theo-venue-và-năm).

Ba lượt lấy mẫu dùng lại cùng dữ liệu OOF. Điểm Private chưa có. Các thử nghiệm Hybrid RankNet và Qwen QLoRA sau đó chưa cho thấy mức tăng đủ để đổi bản chính.

[`Bản compact abstract`](submissions/candidates/aligned_specter_compact_abstract_abstract_utility_reliable_year_top358_trial.csv) đạt **Public 0.66851**. Hai lượt lấy mẫu OOF theo tỷ lệ venue tăng **0.00234 / 0.00209** so với mốc 0.66879 và bản thử thắng **3/5 rồi 4/5 fold giữ riêng**. Bản này là nền của CSV 0.67191.

Xem [nhật ký thử nghiệm](#nhật-ký-thử-nghiệm) để biết mô hình nào đã thử, đạt bao nhiêu và vì sao giữ hoặc dừng. Artifact lịch sử được theo dõi trong `submissions/final/` là bản SPECTER2 0.65576.

### Cách chọn bản nộp tiếp

Cố định cách chọn bài, số bài và trọng số từ dữ liệu train trước khi kiểm tra trên test. Dùng fold theo nhóm tiêu đề và DOI để so sánh mô hình, rồi dùng các cụm năm hoặc kỳ hội nghị giữ riêng để kiểm tra độ nhạy với thay đổi phân phối. Các phép lấy mẫu theo venue hoặc năm của test là kiểm tra bổ sung. Những seed lấy mẫu khác nhau vẫn dùng lại cùng dự đoán OOF. Điểm Public dùng để ghi nhận kết quả đã nộp, không dùng để dò cutoff, trọng số hay lựa chọn theo từng bài test.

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
| [Compact abstract + học biểu diễn abstract](submissions/candidates/aligned_specter_with_abstract_teacher_abstract_top358_trial.csv) | **0.67191** | Hạng 8 ngày 07/12, lượt `59477223`. |
| [`aligned_specter_upper_tail_rerank_top358_trial.csv`](submissions/candidates/aligned_specter_upper_tail_rerank_top358_trial.csv) | 0.66879 | Giữ cùng 358 bài của bản title và đổi thứ tự theo model dự đoán nhãn 4–5. |
| [`aligned_specter_title_gain_60_top358.csv`](submissions/candidates/aligned_specter_title_gain_60_top358.csv) | 0.66859 | Mốc title gốc. 358/596 bài, 15 lượt train title + metadata. |
| [Ensemble abstract rút gọn](submissions/candidates/aligned_specter_compact_abstract_abstract_utility_reliable_year_top358_trial.csv) | 0.66851 | Nền của bản 0.67191. |
| [Ensemble hiệu chỉnh phân phối nhãn theo venue và năm](submissions/candidates/aligned_specter_grade_prior_grade_prior_ensemble_top358_trial.csv) | 0.66640 | Lượt nộp `59344759`. Thấp hơn 0.66879 là 0.00239. |
| [`specter2_hybrid_worthwhile_top358.csv`](submissions/submitted/specter2_hybrid_worthwhile_top358.csv) | 0.66476 | Chọn 358 bài, thay 10 bài so với bản 0.66879. |
| [Ensemble hiệu chỉnh sai số từ bốn encoder](submissions/candidates/aligned_specter_encoder_residual_abstract_top358_trial.csv) | 0.66430 | Ghi nhận theo ảnh của nhóm. Thấp hơn bản chính 0.00449. |
| [`rank_blend_best90_bge10_top333.csv`](submissions/candidates/rank_blend_best90_bge10_top333.csv) | 0.65898 | SHA-256 khớp lượt `59262867`. |
| [`rank_blend_top_candidate_80_abstract20_top333.csv`](submissions/candidates/rank_blend_top_candidate_80_abstract20_top333.csv) | 0.65898 | SHA-256 khớp lượt `59212002`. |
| [`rank_blend_specter2_75_bge20_stack5_top333.csv`](submissions/candidates/rank_blend_specter2_75_bge20_stack5_top333.csv) | 0.65867 | SHA-256 khớp lượt `59211724`. |
| [`two_head_meta_stack_top333.csv`](submissions/candidates/two_head_meta_stack_top333.csv) | 0.65798 | SHA-256 khớp lượt `59262833`. |
| `specter2_cleaned.csv` | 0.65862 | Mốc Public trước bản title đa seed. |
| `03_adjusted_specter2_75_25.csv` | 0.65849 | Bản ghép đã nộp. |
| `submission_abstract_multiseed_v3.csv` | 0.65662 | SPECTER2 có abstract, lần chạy trước khi đồng bộ fold. |
| `blend_s2_knn_a0.9_k360.csv` | 0.65660 | SPECTER2 + kNN, chọn 360 bài. |
| `blend_s2_tfidf_a0.9_k380.csv` | 0.65636 | SPECTER2 + TF-IDF, chọn 380 bài. |
| [`specter2_priority.csv`](submissions/final/specter2_priority.csv) | 0.65576 | Artifact lịch sử, threshold 0.25, chọn 333 bài. Có [manifest](submissions/final/manifest.json) và [registry](submissions/registry.csv). |
| `specter2_seeds_lam0.25_k380.csv` | 0.65502 | Bản đa seed trước lần chạy đồng bộ, chọn 380 bài. |
| [`specter2_v2_expected_hm.csv`](submissions/submitted/specter2_v2_expected_hm.csv) | 0.64859 | Chọn 417 bài theo CSV tải từ Kaggle. |
| [`bge_lexical_nested_v2.csv`](submissions/submitted/bge_lexical_nested_v2.csv) | 0.63258 | BGE + lexical. |
| [`stacked_ridge_alpha5_threshold025.csv`](submissions/submitted/stacked_ridge_alpha5_threshold025.csv) | 0.61972 | Stacked Ridge, alpha 5, threshold 0.25. |
| [`aligned_specter80_ordinal20_top358_trial.csv`](submissions/candidates/aligned_specter80_ordinal20_top358_trial.csv) | Chưa ghi nhận | CSV thử đã kiểm tra đủ 596 ID. Chọn 358 bài, trùng 355 bài với bản chính. |

SHA-256 của CSV xếp lại 0.66879 là `560727dff08506f98c961ca992744b74da508a39224a6edd83bddc5cc397d426`.
SHA-256 của CSV title gốc 0.66859 là `08542d6c6fd0906ef2ceeee671ac5784219f72fedb27c9e7f20dfe8c7e4ab99b`. Các CSV đã kiểm tra nằm trong [`submissions/candidates/`](submissions/candidates/) và [`submissions/submitted/`](submissions/submitted/), kèm điểm đã ghi nhận và hash trong [registry](submissions/registry.csv). Git bỏ qua candidate mới theo mặc định. Các ZIP kết quả và phần lớn output OOF trong `results/experiments/` được giữ local để chạy lại.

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

### 03/12/2026 — Học trọng số ensemble theo từng bài

Thử thay tỷ lệ cố định bằng Ridge học trọng số ordinal và abstract từ dự đoán OOF. Model theo từng bài dùng venue, năm, xác suất `Label > 1` và mức bất đồng giữa các nhánh. Model đối chiếu học một bộ trọng số chung trong mỗi lần fit. Cả hai giữ title ít nhất 50%, chỉ dùng abstract khi khớp tiêu đề ≥ 0.95 và đạt độ dài tối thiểu, chọn 358 bài và giữ cơ chế xếp thứ tự của bản 0.66879. Phần fit trọng số dùng chia nhóm bên trong từng fold gốc.

| Phương án | OOF cùng tỷ lệ venue, seed 42 / 137 | OOF lấy ngẫu nhiên, seed 42 / 137 | Thắng fold giữ riêng so với 0.66879 |
|---|---:|---:|---:|
| Xếp lại nhãn 4–5, mốc Public 0.66879 | 0.62621 / 0.62711 | 0.63271 / 0.63322 | Mốc |
| Chọn theo ordinal 80/20 và xếp theo bản 0.66879 | 0.62708 / 0.62761 | 0.63321 / 0.63355 | 2/5 ở cả hai seed |
| Trọng số chung học bằng Ridge | 0.62654 / 0.62709 | 0.63191 / 0.63246 | 2/5 ở cả hai seed |
| Trọng số theo từng bài | 0.62653 / 0.62704 | 0.63161 / 0.63225 | 1/5 ở cả hai seed |

Trọng số theo từng bài giảm MSE dự đoán gain từ 0.06219 xuống 0.06122 trên 2.038 bài OOF cùng venue với test, nhưng điểm metric giảm ở mẫu ngẫu nhiên và các fold giữ riêng. Trên test, cách này thay 6/358 bài, với trọng số trung bình khoảng 62,5% title, 27,7% ordinal và 9,8% abstract. Dừng hướng này, chưa xuất CSV và chưa nộp Kaggle. Chạy lại bằng [`contextual_mixture.py`](results/experiments/aligned_specter_ensemble/contextual_mixture.py), báo cáo local trong `results/experiments/aligned_specter_ensemble/contextual_mixture/`.

### 03/12/2026 — Lan truyền điểm trên đồ thị bài báo

Dựng đồ thị 20 bài gần nhất theo cosine của embedding tiêu đề BGE đã lưu. Dùng nhãn của tập fit trong mỗi fold để tính phần gain lệch khỏi trung bình venue, rồi truyền phần dư qua các cạnh trong 20 bước. So với kNN một bước trên cùng tập láng giềng. Đồ thị được dựng từ các bài fit. Khi chấm bài giữ riêng hoặc test, bỏ các láng giềng trùng DOI hay trùng title chuẩn hóa. Lần thử này dùng dữ liệu và embedding sẵn có. Chưa lấy số trích dẫn ngoài vì các đoạn Rules hiện có chưa xác nhận cách dùng nguồn này.

| Phương án | OOF cùng tỷ lệ venue, seed 42 / 137 | OOF lấy ngẫu nhiên, seed 42 / 137 |
|---|---:|---:|
| Xếp lại nhãn 4–5, mốc Public 0.66879 | 0.62621 / 0.62711 | 0.63271 / 0.63322 |
| kNN một bước độc lập | 0.59498 / 0.59592 | 0.60261 / 0.60327 |
| Đồ thị nhiều bước độc lập | 0.58942 / 0.59015 | 0.59540 / 0.59592 |
| Chọn bằng 85% title + 15% kNN | 0.62544 / 0.62635 | 0.63285 / 0.63322 |
| Chọn bằng 85% title + 15% đồ thị | 0.62599 / 0.62679 | 0.63295 / 0.63343 |

Hai bản ghép vẫn xếp thứ tự theo model nhãn 4–5. Bản đồ thị thắng bản kNN khi ghép với title, nhưng thấp hơn bản 0.66879 khoảng 0.00022–0.00031 trên mẫu cùng tỷ lệ venue và chỉ thắng 2/5 fold giữ riêng. Nếu áp dụng lên test, bản đồ thị thay 4 trong 358 bài. Dừng hướng này và chưa xuất CSV. Chạy lại bằng [`topic_graph.py`](results/experiments/aligned_specter_ensemble/topic_graph.py), báo cáo local trong `results/experiments/aligned_specter_ensemble/topic_graph/`.

### 03/12/2026 — Học điểm chọn và xếp bài theo relevance và coverage

Huấn luyện hai đầu ra trên điểm title, ordinal, kernel và metadata. Cả hai bắt đầu từ score title + ordinal 80/20 và học hiệu chỉnh có biên ±0.08. Train 120 bước mỗi lần fit trên danh sách tối đa 96 bài theo tỷ lệ venue của test. Loss xấp xỉ bước sắp hạng và chọn top bằng sigmoid, rồi tối đa hóa harmonic mean của relevance và coverage. Khi chấm OOF, quay lại chọn bài rời rạc và metric thật. Mỗi lần fit giữ ngoài tập huấn luyện nhóm title và DOI của các bài dùng để chấm.

| Phương án | OOF cùng tỷ lệ venue, seed 42 / 137 | OOF lấy ngẫu nhiên, seed 42 / 137 | Thắng fold giữ riêng so với 0.66879 |
|---|---:|---:|---:|
| Xếp lại nhãn 4–5, mốc Public 0.66879 | 0.62621 / 0.62711 | 0.63271 / 0.63322 | Mốc |
| Chọn theo ordinal 80/20 và xếp theo bản 0.66879 | 0.62708 / 0.62761 | 0.63321 / 0.63355 | 2/5 rồi 2/5 |
| Học cả chọn và xếp bài | 0.62624 / 0.62727 | 0.63303 / 0.63344 | 3/5 rồi 4/5 |
| Giữ danh sách title, chỉ học thứ tự | 0.62599 / 0.62686 | 0.63243 / 0.63293 | 2/5 rồi 3/5 |

Model học cả hai bước nhỉnh hơn bản 0.66879 khoảng 0.00002–0.00016 trên các mẫu cùng tỷ lệ venue, nhưng thấp hơn bản ghép cố định 0.00034–0.00084 ở hai bộ mẫu đó. Nếu áp dụng lên test, nó thay 3 trong 358 bài. Chưa xuất CSV, chưa nộp Kaggle. Chạy lại bằng [`direct_metric_ranker.py`](results/experiments/aligned_specter_ensemble/direct_metric_ranker.py), báo cáo local trong `results/experiments/aligned_specter_ensemble/direct_metric_ranker/`.

### 03/12/2026 — Cân trọng số lúc train theo tỷ lệ venue của test

So sánh fit thường và fit có trọng số theo `sqrt(tỷ lệ venue trong test / tỷ lệ venue trong tập fit)`. Giới hạn hệ số trong `[0.25, 2]` trước khi chuẩn hóa trung bình về 1. Tỷ lệ test chỉ dùng venue, và tỷ lệ phía train được tính riêng trong tập fit mỗi fold. Đối chứng chạy trước trên kernel BGE + TF-IDF + metadata. Hai bản ghép dùng 80% score title và 20% score kernel để chọn 358 bài, giữ thứ tự theo bản xếp lại 0.66879.

| Phương án | OOF cùng tỷ lệ venue, seed 42 / 137 | OOF lấy ngẫu nhiên, seed 42 / 137 |
|---|---:|---:|
| Xếp lại nhãn 4–5, mốc Public 0.66879 | 0.62621 / 0.62711 | 0.63271 / 0.63322 |
| Kernel độc lập, không cân trọng số | 0.61818 / 0.61931 | 0.62646 / 0.62699 |
| Kernel độc lập, cân trọng số | 0.61783 / 0.61880 | 0.62618 / 0.62663 |
| 80% title + 20% kernel thường | 0.62578 / 0.62660 | 0.63276 / 0.63328 |
| 80% title + 20% kernel cân trọng số | 0.62626 / 0.62719 | 0.63302 / 0.63348 |

Ghép kernel cân trọng số nhỉnh hơn ghép kernel thường. So với bản xếp lại 0.66879, mức tăng trên mẫu cùng tỷ lệ venue chỉ 0.00004–0.00008 và thắng 2/5 fold giữ riêng ở cả hai seed. Chưa xuất CSV từ đối chứng local.

Thử nghiệm chính fine-tune hai lớp cuối của SPECTER2 với **5 cặp fold**, cùng seed, dữ liệu, loss và 3 epoch. Chỉ thay trọng số loss giữa hai lượt trong mỗi cặp. [Notebook Kaggle](https://www.kaggle.com/code/lancheese1906/co3029-specter-venue-weighted) ban đầu ở trạng thái chờ GPU. Khi kiểm tra lại, Kaggle báo phiên đã hủy và chưa có kết quả GPU. Script đối chiếu là [`evaluate_venue_weighted.py`](results/experiments/aligned_specter_ensemble/evaluate_venue_weighted.py), dùng `--local-kernel-control` để chạy lại đối chứng local.

### 03/12/2026 — Chẩn đoán phần chọn bài hay phần xếp thứ tự

Dùng 500 danh sách OOF theo tỷ lệ venue của test, mỗi danh sách 596 bài, chọn trên toàn bộ danh sách và chấm hai nửa. Giữ top 358 để so sánh. Hai hàng oracle dùng nhãn validation thật để xác định dư địa chẩn đoán, không phải model để nộp.

| Phương án | OOF | Relevance | Coverage |
|---|---:|---:|---:|
| Bản xếp lại hiện tại | 0.62697 | 0.52179 | 0.78647 |
| Oracle xếp lại cùng 358 bài | 0.64612 | 0.54877 | 0.78647 |
| Oracle chọn và xếp lại 358 bài | 0.75302 | 0.60890 | 0.98763 |

CAV và LICS chiếm khoảng 84% số bài nhãn ≥ 2 bị bỏ sót trong các danh sách này. Phần lớn dư địa quan sát được nằm ở bước chọn bài. Hướng tiếp theo là kiểm tra model chọn bài trên các ca CAV/LICS gần cutoff, với cách xếp thứ tự giữ nguyên giữa hai bản so sánh. Chạy lại chẩn đoán bằng [`diagnose_top358.py`](results/experiments/aligned_specter_ensemble/diagnose_top358.py), báo cáo local trong `results/experiments/aligned_specter_ensemble/top358_diagnosis/`.

### 03/12/2026 — Chọn lại bài CAV/LICS sát ranh giới top 358

Train logistic phân biệt `Label = 1` với `Label > 1` trên các bài CAV/LICS. Mỗi model tăng trọng số các bài fit có `raw_gain` gần cutoff và dùng dự đoán từ các base model cùng fold, cùng kernel BGE + TF-IDF và metadata. Dự đoán OOF giữ các nhóm title và DOI ngoài bước fit model chọn bài. Chỉ xem xét đổi trong 10% danh sách ở mỗi phía cutoff, tối đa 4 bài mỗi venue trên 596 dòng. Giữ số bài mỗi venue và thứ tự tương đối của các bài giữ lại theo bản 0.66879.

| Phương án | OOF cùng tỷ lệ venue, seed 42 / 137 | OOF lấy ngẫu nhiên, seed 42 / 137 | Số bài thay trên test |
|---|---:|---:|---:|
| Xếp lại nhãn 4–5, mốc Public 0.66879 | 0.62621 / 0.62711 | 0.63271 / 0.63322 | 0 |
| Ghép rank gain và rank xác suất của model CAV/LICS | 0.62648 / 0.62742 | 0.63264 / 0.63310 | 5 |
| Model CAV/LICS, chỉ đổi nếu xác suất tăng ≥ 0.10 và raw gain giảm ≤ 0.05 | 0.62555 / 0.62652 | 0.63222 / 0.63269 | 2 |
| Model chọn bài chung, áp dụng cùng điều kiện đổi | 0.62589 / 0.62683 | 0.63307 / 0.63354 | 3 |

Phương án ghép rank tăng **0.00026–0.00032** ở mẫu cùng tỷ lệ venue, nhưng giảm ở mẫu lấy ngẫu nhiên. Trung bình trên một danh sách 596 bài, nó đưa thêm khoảng **0.25–0.26 bài nhãn 4–5**, còn số bài CAV/LICS nhãn ≥ 2 không tăng. Coverage giữ xấp xỉ 0.786. Vì mục tiêu lấy lại bài đáng đọc chưa đạt, chưa xuất CSV mới. Chạy lại bằng [`cav_lics_margin.py`](results/experiments/aligned_specter_ensemble/cav_lics_margin.py), báo cáo local trong `results/experiments/aligned_specter_ensemble/cav_lics_margin/`.

### 03/12/2026 — Fine-tune SPECTER2 riêng cho coverage

Train nhánh nhị phân `Label > 1` từ cùng revision SPECTER2 và cùng 5 fold. Fine-tune hai lớp cuối trong 3 epoch, dùng một seed mỗi fold và loại DOI trùng validation khỏi tập fit. [Notebook Kaggle](https://www.kaggle.com/code/lancheese1906/co3029-specter-coverage) đã chạy đủ 5 fold. Nhánh gốc dùng hai mục tiêu và trung bình 3 seed nên phép so sánh này đánh giá cấu hình hoàn chỉnh của hai nhánh, chưa cô lập riêng tác dụng của loss nhị phân.

| Tập OOF | AUC head gốc | AUC nhánh coverage |
|---|---:|---:|
| 2.038 bài thuộc các venue test | 0.80785 | 0.76982 |
| 1.261 bài CAV/LICS | 0.77553 | 0.73898 |
| 321 bài CAV/LICS sát cutoff | 0.52269 | 0.49166 |

| Cách chọn 358 bài, giữ nguyên thứ tự nhãn 4–5 | OOF cùng tỷ lệ venue, seed 42 / 137 | Coverage cùng tỷ lệ venue, seed 42 / 137 |
|---|---:|---:|
| Bản xếp lại 0.66879, chọn bằng gain | 0.62621 / 0.62711 | 0.78607 / 0.78644 |
| Chỉ dùng xác suất từ nhánh coverage | 0.61052 / 0.61177 | 0.75749 / 0.75829 |
| 80% rank gain + 20% rank coverage | 0.62570 / 0.62659 | 0.78362 / 0.78404 |
| Chỉ đổi bài CAV/LICS sát cutoff bằng rank coverage | 0.62464 / 0.62559 | 0.78192 / 0.78237 |
| 80% rank gain + 20% rank xác suất head gốc | 0.62634 / 0.62727 | 0.78639 / 0.78684 |

Nhánh coverage không lấy lại thêm bài đáng đọc. Ghép head gốc nhỉnh hơn mốc trong mẫu cùng tỷ lệ venue, nhưng chỉ thắng 1/5 fold giữ riêng. Dừng thử nghiệm, chưa xuất CSV và chưa nộp Kaggle. Chạy lại bằng [`evaluate_coverage.py`](results/experiments/aligned_specter_ensemble/evaluate_coverage.py), báo cáo local trong `results/experiments/aligned_specter_ensemble/coverage_kaggle_output/`.

### 03/12/2026 — Mã hóa riêng phần đầu và cuối abstract

Mã hóa 96 từ đầu và 96 từ cuối bằng MiniLM cố định, tối đa 144 token mỗi phần. Chỉ dùng abstract đã khớp tiêu đề ≥ 0.95 và dài ít nhất 100 ký tự, tổng cộng 1.642 bài train và 405 bài test. Ghép embedding của hai phần vào kernel hiện có. So hai bản kernel Ridge trên cùng 5 fold, cùng tập fit và mức regularization. Kernel chỉ dùng nội dung khi cả hai bài so sánh đều có abstract đạt điều kiện.

| Phương án | OOF cùng tỷ lệ venue, seed 42 / 137 | OOF lấy ngẫu nhiên, seed 42 / 137 |
|---|---:|---:|
| Xếp lại nhãn 4–5, mốc Public 0.66879 | 0.62621 / 0.62711 | 0.63271 / 0.63322 |
| Kernel title độc lập | 0.61818 / 0.61931 | 0.62646 / 0.62699 |
| Kernel title + hai phần abstract độc lập | 0.61940 / 0.62025 | 0.62625 / 0.62663 |
| Chọn bằng 80% SPECTER2 title + 20% kernel title | 0.62578 / 0.62660 | 0.63276 / 0.63328 |
| Chọn bằng 80% SPECTER2 title + 20% kernel có abstract | 0.62564 / 0.62658 | 0.63317 / 0.63355 |
| Chỉ dùng chênh điểm do thêm abstract để hiệu chỉnh bước chọn | 0.62587 / 0.62674 | 0.63301 / 0.63343 |

Abstract cải thiện kernel độc lập trên các mẫu cùng tỷ lệ venue, nhưng khi dùng để chọn bài cho SPECTER2, cả hai cách đều thấp hơn mốc 0.66879 trên các mẫu đó và fold giữ riêng. Ghép toàn bộ điểm kernel sẽ thay 7/358 bài test, chỉ dùng chênh điểm sẽ thay 1/358. Chưa xuất CSV và chưa nộp Kaggle. Chạy lại bằng [`abstract_sections.py`](results/experiments/aligned_specter_ensemble/abstract_sections.py), báo cáo local trong `results/experiments/aligned_specter_ensemble/abstract_sections/`.

### 03/12/2026 — Chuyển suất chọn giữa các venue gần cutoff

Hiệu chỉnh gain và `P(Label > 1)` bằng Ridge và logistic trên các nhóm giữ riêng trong từng fold gốc. Dùng score title, ordinal, kernel, năm và venue. Mỗi lần đổi lấy bài có điểm title thấp nhất đang được chọn của một venue và thay bằng bài có điểm title cao nhất chưa được chọn của venue khác trong cửa sổ 10% ở mỗi phía cutoff. Giữ tổng 358 bài và dùng model nhãn 4–5 để xếp thứ tự. Phương án chính cho tối đa bốn lượt đổi, chỉ nhận đổi nếu điểm tổng và coverage ước tính tăng, đồng thời relevance ước tính giảm tối đa 0.002 so với ban đầu. Đối chứng ưu tiên coverage ước tính.

| Phương án | OOF cùng tỷ lệ venue, seed 42 / 137 | OOF lấy ngẫu nhiên, seed 42 / 137 | Coverage cùng tỷ lệ venue, seed 42 / 137 |
|---|---:|---:|---:|
| Xếp lại nhãn 4–5, mốc Public 0.66879 | 0.62621 / 0.62711 | 0.63271 / 0.63322 | 0.78607 / 0.78644 |
| Đổi suất để tăng coverage | 0.62608 / 0.62707 | 0.63242 / 0.63302 | 0.78615 / 0.78665 |
| Đổi suất theo điểm tổng ước tính | 0.62621 / 0.62725 | 0.63262 / 0.63311 | 0.78636 / 0.78693 |

Đổi theo điểm tổng lấy lại một ít coverage, nhưng mức tăng bị bù bởi relevance giảm. Điểm theo tỷ lệ venue gần như hòa ở seed 42 và chỉ tăng 0.00014 ở seed 137. Điểm ngẫu nhiên giảm ở cả hai seed. Trên test, phương án chính đề xuất chuyển 3 suất từ LICS sang CAV (+1) và LPNMR (+2). Chưa xuất CSV và chưa nộp Kaggle. Chạy lại bằng [`venue_slot_trades.py`](results/experiments/aligned_specter_ensemble/venue_slot_trades.py), báo cáo local trong `results/experiments/aligned_specter_ensemble/venue_slot_trades/`.

### 03/12/2026 — Embedding SPECTER2 với adapter phân loại

Mã hóa cùng 3.090 tiêu đề bằng SPECTER2 base cố định, bật hoặc tắt [adapter phân loại của Ai2](https://huggingface.co/allenai/specter2_classification) tại revision `d843816b414a856d9a5268d5865f188bb589e6e1`. Train các cặp đối chứng trên 5 fold theo cùng tập fit, lọc DOI trùng validation. Thử cả head tuyến tính và kernel có TF-IDF/metadata. Khi ghép 20% điểm nhánh mới, chỉ đổi bước chọn 358 bài và giữ model xếp thứ tự nhãn 4–5.

| Phương án | OOF cùng tỷ lệ venue, seed 42 / 137 |
|---|---:|
| Xếp lại nhãn 4–5, mốc Public 0.66879 | 0.62621 / 0.62711 |
| Head tuyến tính từ base | 0.60246 / 0.60330 |
| Head tuyến tính từ adapter phân loại | 0.60747 / 0.60807 |
| 80% title + 20% head tuyến tính từ base | 0.62646 / 0.62730 |
| 80% title + 20% head tuyến tính từ adapter | 0.62598 / 0.62684 |
| Kernel từ base | 0.61185 / 0.61250 |
| Kernel từ adapter phân loại | 0.61600 / 0.61663 |
| 80% title + 20% kernel từ base | 0.62600 / 0.62680 |
| 80% title + 20% kernel từ adapter | 0.62528 / 0.62617 |

Adapter cải thiện cả hai nhánh độc lập khoảng 0.004–0.005 OOF. Sau khi ghép, hai nhánh adapter đều thấp hơn cách ghép tương ứng của base trên mẫu cùng tỷ lệ venue. Ghép head tuyến tính từ adapter thắng 4/5 rồi 3/5 fold giữ riêng, nhưng điểm trung bình cùng tỷ lệ venue giảm khoảng 0.00024–0.00026 so với 0.66879. Chưa xuất CSV và chưa nộp Kaggle. Chạy bằng [`specter_adapter_ablation.py`](results/experiments/aligned_specter_ensemble/specter_adapter_ablation.py), thêm `--linear-probe` cho đối chứng tuyến tính. Lần này dùng `adapters==1.0.1` và `transformers==4.45.2` trong đường dẫn dependency riêng, không đổi môi trường chính. Báo cáo local trong `results/experiments/aligned_specter_ensemble/specter_adapter_ablation/`.

### 03/12/2026 — Fine-tune adapter với phân phối năm nhãn

Fine-tune adapter phân loại và bốn lớp encoder cuối của SPECTER2, mỗi fold 3 epoch và một seed. Loss là cross-entropy cho năm nhãn cộng loss phụ cho bốn ngưỡng thứ tự. Suy ra gain kỳ vọng từ phân phối softmax, rồi đánh giá nhánh độc lập và hai cách ghép 35% vào bước chọn hoặc cả bước chọn lẫn xếp. Giữ tổng 358 bài. Bổ sung 500 mẫu cho mỗi seed khớp đồng thời `venue × year` của test. Danh sách vẫn được chọn trước rồi chấm hai nửa. [Kaggle](https://www.kaggle.com/code/lancheese1906/co3029-specter-grade-distribution)

| Phương án | OOF cùng tỷ lệ venue, seed 42 / 137 | OOF khớp venue và năm, seed 42 / 137 |
|---|---:|---:|
| Xếp lại nhãn 4–5, mốc Public 0.66879 | 0.62621 / 0.62711 | 0.63286 / 0.63177 |
| Phân phối năm nhãn độc lập | 0.61133 / 0.61249 | 0.61967 / 0.61833 |
| Ghép 35% vào bước chọn | 0.62601 / 0.62697 | 0.63331 / 0.63175 |
| Ghép 35% vào cả chọn và xếp | 0.62626 / 0.62729 | 0.63374 / 0.63212 |

Bản ghép cả chọn và xếp chỉ tăng 0.00005–0.00018 ở kiểm tra theo tỷ lệ venue và thắng 1/5 fold giữ riêng ở mỗi seed. AUC `Label > 1` của nhánh độc lập là 0.78841, so với 0.80785 của head hiện tại. Lần này chưa xuất CSV. Xem [`evaluate_grade_distribution.py`](results/experiments/aligned_specter_ensemble/evaluate_grade_distribution.py) và báo cáo local trong `results/experiments/aligned_specter_ensemble/grade_distribution_kaggle_output/`.

### 03/12/2026 — Fine-tune SciBERT trên tiêu đề và venue

Fine-tune toàn bộ SciBERT trong 3 epoch trên 5 fold, seed 42, bằng RTX 3050. Dùng cùng loss dự đoán năm nhãn và cùng tiêu chí OOF như lượt SPECTER2 phân phối nhãn. Các phép ghép giữ 358 bài.

| Phương án | OOF cùng tỷ lệ venue, seed 42 / 137 | OOF khớp venue và năm, seed 42 / 137 |
|---|---:|---:|
| Xếp lại nhãn 4–5, mốc Public 0.66879 | 0.62621 / 0.62711 | 0.63286 / 0.63177 |
| SciBERT độc lập | 0.62015 / 0.62147 | 0.62970 / 0.62782 |
| Ghép 35% vào bước chọn | 0.62485 / 0.62571 | 0.63194 / 0.63040 |
| Ghép 35% vào cả chọn và xếp | 0.62496 / 0.62594 | 0.63233 / 0.63075 |

Bản ghép cả chọn và xếp thắng 3/5 fold giữ riêng ở mỗi seed nhưng giảm trung bình 0.00117–0.00125 ở mẫu cùng tỷ lệ venue. AUC `Label > 1` là 0.80329. Chưa xuất CSV nộp. Dùng `train_class_distribution.py --scibert` để train và `evaluate_grade_distribution.py --candidate-tag scibert` để chấm. Báo cáo local trong `results/experiments/aligned_specter_ensemble/scibert_local_output/`.

### 03/12/2026 — Hiệu chỉnh điểm theo venue và năm

Trong mỗi fold, dùng nhãn phần fit để ước lượng độ lệch gain của từng nhóm `venue × year` so với venue. Trừ phần chênh đã có trong dự đoán SPECTER2 của validation và test, rồi thu nhỏ theo `n / (n + 30)`. Loại DOI trùng validation khỏi tập fit. Thử cộng một nửa hoặc toàn bộ hiệu chỉnh vào cả bước chọn 358 bài lẫn xếp thứ tự.

| Phương án | OOF cùng tỷ lệ venue, seed 42 / 137 | OOF khớp venue và năm, seed 42 / 137 |
|---|---:|---:|
| Xếp lại nhãn 4–5, mốc Public 0.66879 | 0.62621 / 0.62711 | 0.63286 / 0.63177 |
| Cộng một nửa hiệu chỉnh | 0.62688 / 0.62785 | 0.63355 / 0.63232 |
| Cộng toàn bộ hiệu chỉnh | 0.62648 / 0.62751 | 0.63343 / 0.63239 |

Bản cộng một nửa tăng 0.00067–0.00074 với mẫu cùng tỷ lệ venue, nhưng giảm 0.00111–0.00127 với fold giữ riêng, thắng 2/5 fold ở mỗi seed. Chưa xuất CSV nộp. Chạy lại bằng [`venue_year_calibration.py`](results/experiments/aligned_specter_ensemble/venue_year_calibration.py).

### 03/12/2026 — Thêm thông tin thư mục từ OpenAlex

Tra [OpenAlex](https://help.openalex.org/api/) bằng DOI gốc hoặc ID của bản ghi đã khớp abstract, rồi kiểm tra lại tiêu đề và năm. Xác minh được 1.497/2.494 bài train và 346/596 bài test. Hai model LightGBM cùng 5 fold dự đoán gain, một model có thêm số trang, số tài liệu tham khảo, loại bài, độ dài abstract và số lượt trích dẫn ghi nhận đến hết 2025. Dùng chênh lệch giữa hai model để thử hiệu chỉnh điểm SPECTER2 ở những bài có bản ghi khớp.

| Phương án | OOF cùng tỷ lệ venue, seed 42 / 137 | OOF khớp venue và năm, seed 42 / 137 |
|---|---:|---:|
| Xếp lại nhãn 4–5, mốc Public 0.66879 | 0.62621 / 0.62711 | 0.63286 / 0.63177 |
| Ghép 35% điểm nhánh có OpenAlex | 0.62074 / 0.62125 | 0.62787 / 0.62628 |
| Cộng 35% chênh lệch do thêm OpenAlex | 0.62556 / 0.62650 | 0.63195 / 0.63062 |
| Cộng 70% chênh lệch do thêm OpenAlex | 0.62488 / 0.62583 | 0.63117 / 0.62983 |

RMSE gain trên các bài khớp thuộc venue test giảm từ 0.31863 xuống 0.31482 khi thêm OpenAlex. Cả ba cách ghép đều giảm điểm bài thi trên OOF. Chưa xuất CSV nộp. Báo cáo, hash snapshot và các bản ghi đã lấy nằm trong `results/experiments/aligned_specter_ensemble/openalex_bibliography/`. Chạy `fetch_openalex_metadata.py` với DOI và thêm `--known-works` cho các ID có sẵn, sau đó chạy `openalex_bibliography.py`.

### 03/12/2026 — Học từ cặp tiêu đề dễ nhầm và ghép ba encoder

Fine-tune toàn bộ SPECTER2 trên RTX 3050 với 5 fold, 3 epoch, seed 42. Trong tập fit mỗi fold, ghép cặp bài cùng venue, tiêu đề gần nhau theo TF-IDF, một bài nhãn 1 và một bài nhãn ≥ 3. Cộng loss so thứ tự gain của cặp vào loss phân phối năm nhãn. Phiên [Kaggle](https://www.kaggle.com/code/lancheese1906/co3029-specter-hard-pairs) còn chờ GPU khi lấy kết quả local. Thử thêm trung bình đều phân phối nhãn từ bản học cặp khó, SciBERT và SPECTER2 với adapter phân loại.

| Phương án | OOF cùng tỷ lệ venue, seed 42 / 137 | OOF khớp venue và năm, seed 42 / 137 |
|---|---:|---:|
| Xếp lại nhãn 4–5, mốc Public 0.66879 | 0.62621 / 0.62711 | 0.63286 / 0.63177 |
| SPECTER2 học cặp khó độc lập | 0.62470 / 0.62543 | 0.63085 / 0.62977 |
| Ghép 35% SPECTER2 học cặp khó vào bước chọn | 0.62669 / 0.62750 | 0.63222 / 0.63073 |
| Ghép 35% SPECTER2 học cặp khó vào chọn và xếp | 0.62686 / 0.62766 | 0.63262 / 0.63115 |
| Trung bình ba encoder độc lập | 0.62602 / 0.62656 | 0.63450 / 0.63313 |
| Ghép 35% trung bình ba encoder vào bước chọn | 0.62628 / 0.62709 | 0.63308 / 0.63164 |
| Ghép 35% trung bình ba encoder vào chọn và xếp | 0.62664 / 0.62748 | 0.63364 / 0.63218 |

SPECTER2 học cặp khó đạt AUC `Label > 1` 0.80907, trung bình ba encoder đạt 0.81018, mốc hiện tại là 0.80785. Bản ghép cặp khó thắng 3/5 rồi 4/5 fold giữ riêng, nhưng giảm điểm khi khớp cả venue và năm. Trung bình ba encoder tăng ở kiểm tra khớp venue và năm, nhưng bản độc lập thắng 2/5 fold giữ riêng ở mỗi seed. Chưa xuất CSV nộp. Dùng `train_class_distribution.py --hard-pairs` để train và `evaluate_grade_distribution.py` để chấm. Báo cáo local trong `hard_pairs_local_output/` và `grade_family_ensemble/`.

### 03/12/2026 — Tách xác suất đáng đọc và gain có điều kiện

Trên dự đoán OOF của SPECTER2 gốc và ba encoder mới, fit logistic cho `P(Label > 1)` và Ridge cho gain trên các bài có `Label > 1`. Nhân hai dự đoán để tính gain kỳ vọng. Mỗi model hiệu chỉnh chỉ fit trên những nhóm trong fold gốc đã giữ ngoài bước train encoder, và giữ tiếp nhóm title và DOI của bài cần chấm ngoài bước hiệu chỉnh. Thử thêm hiệu chỉnh bước chọn bằng chênh xác suất đáng đọc, với hệ số 0.5 so với phần chênh gain.

| Phương án | OOF cùng tỷ lệ venue, seed 42 / 137 | OOF khớp venue và năm, seed 42 / 137 |
|---|---:|---:|
| Xếp lại nhãn 4–5, mốc Public 0.66879 | 0.62621 / 0.62711 | 0.63286 / 0.63177 |
| Hai head độc lập | 0.62259 / 0.62328 | 0.63052 / 0.62896 |
| Ghép 35% gain từ hai head | 0.62562 / 0.62627 | 0.63237 / 0.63085 |
| Ghép 35% gain và hiệu chỉnh bước chọn theo xác suất | 0.62548 / 0.62611 | 0.63178 / 0.63033 |

Bản ghép gain thắng 3/5 fold giữ riêng ở mỗi seed và giảm điểm ở cả hai phép lấy mẫu. Chưa xuất CSV nộp. Chạy lại bằng [`hurdle_ensemble.py`](results/experiments/aligned_specter_ensemble/hurdle_ensemble.py).

### 03/12/2026 — Đối chứng SPECTER2 cân trọng số venue trên GPU local

Chạy đủ 5 cặp fold có và không cân trọng số, mỗi lượt fine-tune hai lớp cuối trong 3 epoch. Chỉ dùng tỷ lệ venue của test để tính trọng số. Chấm cùng mốc 358 bài và cùng cách lấy mẫu như các lượt train phân phối nhãn.

| Phương án | OOF cùng tỷ lệ venue, seed 42 / 137 | OOF khớp venue và năm, seed 42 / 137 |
|---|---:|---:|
| Xếp lại nhãn 4–5, mốc Public 0.66879 | 0.62621 / 0.62711 | 0.63286 / 0.63177 |
| SPECTER2 độc lập, trọng số đều | 0.59780 / 0.59910 | 0.60577 / 0.60466 |
| SPECTER2 độc lập, cân trọng số | 0.59971 / 0.60101 | 0.60679 / 0.60569 |
| Ghép 20% bản trọng số đều vào bước chọn | 0.62598 / 0.62697 | 0.63314 / 0.63180 |
| Ghép 20% bản cân trọng số vào bước chọn | 0.62590 / 0.62686 | 0.63329 / 0.63197 |
| Ghép 35% bản cân trọng số vào chọn và xếp | 0.62464 / 0.62567 | 0.63273 / 0.63156 |
| Chỉ cộng 35% độ chênh do cân trọng số | 0.62649 / 0.62736 | 0.63335 / 0.63210 |

Cộng độ chênh thắng 3/5 fold giữ riêng ở cả hai seed. Mức tăng theo venue là 0.00026–0.00028. Chưa xuất CSV nộp. Dùng `train_venue_weighted_specter.py` và `evaluate_venue_weighted.py --local-gpu`. Báo cáo local trong `venue_weighted_local_gpu/`.

### 03/12/2026 — Ghép title, ordinal, cặp khó và hiệu chỉnh theo năm

Chọn 358 bài theo `60% title + 20% ordinal + 20% SPECTER2 học cặp khó`. Xếp trong danh sách theo `80% bản xếp lại nhãn 4–5 + 20% SPECTER2 học cặp khó`. Thử cộng một nửa hiệu chỉnh `venue × year` đã fit trên từng fold vào bước chọn và xếp.

| Phương án | OOF cùng tỷ lệ venue, seed 42 / 137 | OOF khớp venue và năm, seed 42 / 137 |
|---|---:|---:|
| Xếp lại nhãn 4–5, mốc Public 0.66879 | 0.62621 / 0.62711 | 0.63286 / 0.63177 |
| Ghép ordinal và cặp khó | 0.62675 / 0.62758 | 0.63276 / 0.63143 |
| Ghép ordinal và cặp khó, thêm hiệu chỉnh theo năm | **0.62834 / 0.62927** | **0.63425 / 0.63320** |
| Ghép ordinal và hiệu chỉnh theo năm | 0.62698 / 0.62785 | 0.63349 / 0.63244 |

Với nhánh cặp khó seed 42, bản đủ bốn thành phần tăng 0.00213–0.00216 và thắng 74.0%–77.8% số mẫu cùng tỷ lệ venue. Điểm khớp cả venue và năm cũng tăng 0.00139–0.00143. Bản này thắng 3/5 rồi 2/5 fold giữ riêng, dưới yêu cầu 3/5 ở mỗi lượt lấy mẫu. Chưa xuất CSV nộp. Chạy lại bằng [`ensemble_calibrated_rank.py`](results/experiments/aligned_specter_ensemble/ensemble_calibrated_rank.py). Báo cáo local trong `ensemble_calibrated_rank/`.

Thử thêm 35% chênh gain giữa hai lượt train SPECTER2 có và không cân trọng số venue. OOF cùng tỷ lệ venue tăng lên **0.62878 / 0.62960**, đồng thời OOF khớp venue và năm tăng lên **0.63457 / 0.63331**. Bản này thắng 2/5 fold giữ riêng ở cả hai lượt. Chạy `ensemble_calibrated_rank.py --with-venue-delta --report-only` để tái tạo báo cáo `ensemble_calibrated_rank_venue/`.

Train thêm seed 123 trên cả 5 fold với nguyên cấu hình cặp khó. Lấy trung bình xác suất nhãn của hai seed 42 và 123 trước khi tính gain. Bản hiệu chỉnh theo năm đạt **0.62823 / 0.62908** theo venue và **0.63448 / 0.63333** theo venue và năm, thắng 2/5 rồi 1/5 fold giữ riêng. Bản có cả chênh do cân venue đạt **0.62838 / 0.62927** theo venue và **0.63440 / 0.63324** theo venue và năm, thắng 3/5 rồi 2/5 fold giữ riêng. Cả hai bản chưa đạt tiêu chí. Chạy `ensemble_calibrated_rank.py --hard-seeds 42 123 --with-venue-delta` để tái tạo báo cáo `ensemble_calibrated_rank_42_123_venue/`.

Kiểm tra riêng bước chọn và bước xếp bằng `--split-adjustments` trên cùng hai seed train.

| Phương án | OOF cùng tỷ lệ venue, seed 42 / 137 | OOF khớp venue và năm, seed 42 / 137 | Thắng fold giữ riêng |
|---|---:|---:|---:|
| Hiệu chỉnh năm ở bước chọn | 0.62830 / 0.62906 | 0.63447 / 0.63329 | 2/5 và 2/5 |
| Hiệu chỉnh năm ở bước xếp | 0.62611 / 0.62694 | 0.63221 / 0.63104 | 4/5 và 4/5 |
| Hiệu chỉnh năm và venue ở bước chọn | 0.62836 / 0.62915 | 0.63450 / 0.63327 | 2/5 và 3/5 |
| Hiệu chỉnh năm ở bước chọn, venue ở bước xếp | 0.62827 / 0.62906 | 0.63422 / 0.63308 | 3/5 và 3/5 |

Mức tăng trên mẫu cùng tỷ lệ venue tập trung ở bước chọn. Bản cuối thắng 3/5 fold ở cả hai lượt, tăng 0.00205 và 0.00195 ở mẫu cùng tỷ lệ venue. Chưa xuất CSV từ nhóm đối chứng này. Báo cáo trong `ensemble_calibrated_rank_42_123_venue_split/`.

Giữ chung bước chọn có hiệu chỉnh năm và venue, sau đó chỉ hiệu chỉnh venue ở bước xếp. Với thứ tự xếp đã ghép nhánh cặp khó, OOF theo venue đạt **0.62832 / 0.62915**, OOF khớp venue và năm **0.63424 / 0.63306**, thắng 2/5 rồi 3/5 fold giữ riêng. Với thứ tự xếp nhãn 4–5 làm nền, các điểm lần lượt là **0.62809 / 0.62889** và **0.63401 / 0.63280**, thắng 2/5 fold ở mỗi lượt. Chưa xuất CSV nộp từ đối chứng này. Báo cáo trong `ensemble_calibrated_rank_42_123_venue_targeted/`.

### 03/12/2026 — Kiểm tra lại phương án tách hiệu chỉnh chọn và xếp

Cố định bản hiệu chỉnh năm ở bước chọn và venue ở bước xếp. Dùng bốn seed lấy mẫu OOF mới (`2027`, `4021`, `9049`, `12983`) để đo độ nhạy với cách chia danh sách. Bốn lượt đánh giá dùng lại nhãn OOF và các mô hình đã train.

| Seed lấy mẫu | Mốc OOF theo venue | OOF bản ghép theo venue | Δ theo venue | Tỷ lệ thắng | Δ khớp venue và năm |
|---|---:|---:|---:|---:|---:|
| 2027 | 0.62591 | 0.62766 | +0.00175 | 70.0% | +0.00140 |
| 4021 | 0.62749 | 0.62935 | +0.00186 | 70.2% | +0.00171 |
| 9049 | 0.62623 | 0.62771 | +0.00148 | 67.4% | +0.00141 |
| 12983 | 0.62599 | 0.62769 | +0.00170 | 68.8% | +0.00155 |

Điểm tăng khoảng 0.00170 theo venue, dưới mức 0.002 của lượt xác nhận. Trung bình qua các cách chia, ba fold nhỉnh hơn nhưng fold 1 giảm 0.00751 và kéo chênh lệch trung bình của năm fold xuống dưới 0. Chưa xuất CSV nộp. Chạy lại bằng [`confirm_calibrated_candidate.py`](results/experiments/aligned_specter_ensemble/confirm_calibrated_candidate.py), báo cáo trong `calibrated_candidate_confirmation/`.

### 03/12/2026 — Hiệu chỉnh bước chọn theo tỷ lệ đáng đọc từng venue và năm

Ước lượng chênh `P(Label > 1)` theo venue và năm trên tập fit. Thử dùng chênh này thay thế hoặc bổ sung chênh gain ở bước chọn. Giữ thứ tự xếp của bản ghép dùng hai seed.

| Phương án | OOF cùng tỷ lệ venue, seed 42 / 137 | OOF khớp venue và năm, seed 42 / 137 | Thắng fold giữ riêng |
|---|---:|---:|---:|
| Chỉ hiệu chỉnh theo xác suất đáng đọc | 0.62680 / 0.62758 | 0.63278 / 0.63158 | 2/5 và 3/5 |
| Hiệu chỉnh cả gain và xác suất trên bước chọn | 0.62826 / 0.62909 | 0.63433 / 0.63323 | 3/5 và 2/5 |

Chưa xuất CSV nộp. Chạy lại bằng [`venue_year_coverage.py`](results/experiments/aligned_specter_ensemble/venue_year_coverage.py), báo cáo trong `venue_year_coverage/`.

### 03/12/2026 — Giảm hiệu chỉnh ở nhóm venue và năm có ước lượng bất định

Ngoài hệ số dựa trên số bài fit, nhân mức hiệu chỉnh với `d² / (d² + s²)`, trong đó `d` là chênh gain còn lại sau khi trừ chênh đã có trong model và `s²` là phương sai ước lượng của chênh đó. Các nhóm có chênh nhỏ so với độ bất định được hiệu chỉnh ít hơn. Ghép với hai seed của nhánh cặp khó như trên.

| Phương án | OOF cùng tỷ lệ venue, seed 42 / 137 | OOF khớp venue và năm, seed 42 / 137 | Thắng fold giữ riêng |
|---|---:|---:|---:|
| Hiệu chỉnh năm có co theo bất định ở bước chọn | 0.62793 / 0.62867 | 0.63392 / 0.63273 | 3/5 và 4/5 |
| Hiệu chỉnh năm có co theo bất định ở chọn và xếp | 0.62806 / 0.62883 | 0.63402 / 0.63284 | 3/5 và 3/5 |

Hai phương án đều tăng điểm trung bình trên fold giữ riêng ở mỗi lượt lấy mẫu. Bản thứ hai tăng 0.00185 / 0.00172 trên mẫu cùng tỷ lệ venue. Chưa xuất CSV nộp theo tiêu chí ban đầu. Chạy lại bằng [`venue_year_reliability.py`](results/experiments/aligned_specter_ensemble/venue_year_reliability.py), báo cáo trong `venue_year_reliability/`.

### 03/12/2026 — SPECTER2 với một câu từ abstract đã xác minh

Fine-tune toàn bộ SPECTER2 trên 5 fold, 3 epoch, seed 42. Với 1.642 bài train và 405 bài test có abstract khớp tiêu đề ít nhất 0.95, chọn một câu tối đa 48 từ theo độ trùng từ với tiêu đề và dấu hiệu diễn đạt đóng góp. Khi train, một bài đủ điều kiện dùng đầu vào có câu abstract với xác suất 55%. Khi dự đoán, lưu điểm title và điểm có abstract của cùng model. Với các bài có abstract thuộc venue test, RMSE gain là 0.25275 khi chỉ có title và 0.25208 khi thêm câu abstract.

| Phương án | OOF cùng tỷ lệ venue, seed 42 / 137 | OOF khớp venue và năm, seed 42 / 137 | Thắng fold giữ riêng |
|---|---:|---:|---:|
| Xếp lại nhãn 4–5, mốc Public 0.66879 | 0.62621 / 0.62711 | 0.63286 / 0.63177 | — |
| Model độc lập, dự đoán chỉ từ title | 0.62265 / 0.62379 | 0.63064 / 0.62989 | 1/5 và 2/5 |
| Model độc lập, thêm câu abstract | 0.62260 / 0.62320 | 0.63063 / 0.62956 | 2/5 và 2/5 |
| Ghép 20% điểm model với trung bình hai đầu vào | 0.62728 / 0.62806 | 0.63340 / 0.63233 | 3/5 và 4/5 |
| Cộng chênh gain do abstract vào bước chọn | 0.62836 / 0.62891 | 0.63410 / 0.63267 | 4/5 và 4/5 |
| Cộng chênh gain do abstract vào chọn và xếp | 0.62840 / 0.62897 | 0.63417 / 0.63273 | 3/5 và 4/5 |
| Cộng chênh gain vào bản hiệu chỉnh năm có co theo bất định | 0.62812 / 0.62870 | 0.63407 / 0.63275 | 4/5 và 4/5 |
| Cộng thêm chênh xác suất đáng đọc vào bước chọn | 0.62836 / 0.62912 | 0.63440 / 0.63280 | 3/5 và 3/5 |
| **Cộng thêm chênh xác suất vào bản hiệu chỉnh năm có co theo bất định** | **0.62856 / 0.62919** | **0.63445 / 0.63306** | **3/5 và 4/5** |

Bản đạt tiêu chí dùng tổ hợp title, ordinal và hai seed của nhánh cặp khó. Bước chọn cộng hiệu chỉnh năm có co theo bất định và `0.25 × clip(Δgain + 0.5 × ΔP(Label > 1), −0.12, 0.12)` từ abstract. Bước xếp cộng hiệu chỉnh năm, phần chênh do cân venue và `0.25 × clip(Δgain, −0.12, 0.12)`. Mỗi `Δ` đo trên cùng model khi thêm câu abstract. Trên hai lượt lấy mẫu, bản này thắng 74.2% và 72.0% số mẫu theo venue, đồng thời tăng 0.00159 và 0.00129 khi khớp cả venue lẫn năm. Chọn 358 bài trong 596 ID, thay 10 bài so với mốc 0.66879. Kết quả là OOF trên các fold dùng chung trong nhật ký.

Train bằng `train_class_distribution.py --abstract-sentences`, chấm và tạo CSV bằng [`compact_abstract_delta.py`](results/experiments/aligned_specter_ensemble/compact_abstract_delta.py). Báo cáo local trong `compact_abstract_output/` và `compact_abstract_delta/`. [CSV thử đã xác thực](submissions/candidates/aligned_specter_compact_abstract_abstract_utility_reliable_year_top358_trial.csv)

Kết quả nộp theo ảnh Kaggle của nhóm là **Public 0.66851**, thấp hơn bản xếp lại nhãn 4–5 **0.00028**. Bản xếp lại nhãn 4–5 vẫn dẫn đầu Public với **0.66879**. Điểm Private của bản thử chưa có.

### 04/12/2026 — Kết quả Hybrid Worthwhile và Expected HM

Hybrid Worthwhile đạt Public **0.66476**, giảm **0.00403** so với mốc 0.66879. Expected HM đạt **0.64859**, giảm **0.02020**. Giữ bản xếp lại nhãn 4–5 làm bản chính.

[Bản hybrid có DeBERTa 5%](submissions/candidates/specter2_hybrid_ww8515_deberta5_sel_top358.csv) chưa có điểm ghi nhận. So với Hybrid Worthwhile, bản này giữ nguyên 336 vị trí đầu và thứ tự tương đối của 356 bài chung. Hai bài LICS ở cuối danh sách được thay bằng hai bài CAV. Chưa có kết quả OOF riêng cho hai cấu hình hybrid này.

### 04/12/2026 — Học hiệu chỉnh điểm từ các cặp bài có nhãn khác nhau

Fit hai head logistic theo cặp trên điểm OOF của title, ordinal, kernel, SciBERT và SPECTER2 học cặp khó, kèm metadata. Head chọn bài ưu tiên học các cặp gần cutoff và phạt việc bỏ bài nhãn > 1. Head xếp ưu tiên các cặp gần đầu danh sách. Các đầu vào cho từng lần fit đều do base model giữ ngoài cùng fold gốc tạo ra. Mỗi head giữ tiếp một nhóm title và DOI để chấm.

| Phương án | OOF theo venue, seed 42 / 137 | OOF theo venue và năm, seed 42 / 137 | Thắng fold giữ riêng |
|---|---:|---:|---:|
| Mốc Public 0.66879 | 0.62621 / 0.62711 | 0.63286 / 0.63177 | — |
| Hiệu chỉnh bước chọn | 0.62653 / 0.62744 | 0.63290 / 0.63125 | 2/5 và 2/5 |
| Hiệu chỉnh bước xếp | 0.62609 / 0.62698 | 0.63289 / 0.63177 | 3/5 và 4/5 |
| Hiệu chỉnh cả hai bước | 0.62641 / 0.62732 | 0.63294 / 0.63125 | 2/5 và 2/5 |

Chưa xuất CSV mới. Chạy lại bằng [`pairwise_score_correction.py`](results/experiments/aligned_specter_ensemble/pairwise_score_correction.py).

### 04/12/2026 — Kernel chủ đề có tương tác venue và năm

Fit kernel Ridge dự đoán gain và xác suất đáng đọc, dùng BGE + TF-IDF cùng kernel chủ đề từ embedding SPECTER2 với adapter phân loại. Cho từ khóa và ngữ nghĩa tương tác với venue và độ gần năm xuất bản. Mỗi fold dùng nhãn phần fit và loại DOI trùng validation.

| Phương án | OOF theo venue, seed 42 / 137 | OOF theo venue và năm, seed 42 / 137 |
|---|---:|---:|
| Kernel tương tác độc lập | 0.61885 / 0.61958 | 0.62599 / 0.62479 |
| Ghép 20% kernel vào chọn và xếp | 0.62477 / 0.62595 | 0.63226 / 0.63073 |
| Cộng chênh so với kernel đối chứng | 0.62463 / 0.62526 | 0.63126 / 0.63013 |
| Cộng chênh và hiệu chỉnh theo năm | 0.62542 / 0.62606 | 0.63184 / 0.63093 |

Cả bốn cách đều giảm OOF trung bình so với mốc 0.66879. Chưa xuất CSV mới. Chạy lại bằng [`venue_topic_kernel.py`](results/experiments/aligned_specter_ensemble/venue_topic_kernel.py).

### 04/12/2026 — Tối ưu danh sách có đúng 358 bài

Giữ thứ tự đọc do model dự đoán và dùng quy hoạch động để chọn một dãy con. Hàm mục tiêu dùng gain kỳ vọng có chiết khấu theo vị trí và tổng xác suất bài đáng đọc. Trọng số giữa hai thành phần suy từ đạo hàm của harmonic mean tại danh sách ban đầu. Kiểm tra thuật toán bằng vét cạn trên 45 trường hợp nhỏ.

| Phương án | OOF theo venue, seed 42 / 137 | OOF theo venue và năm, seed 42 / 137 | Thắng fold giữ riêng |
|---|---:|---:|---:|
| Tối ưu trên thứ tự của bản 0.66879 | 0.62634 / 0.62722 | 0.63275 / 0.63115 | 1/5 và 2/5 |
| Tối ưu trên thứ tự của bản abstract 0.66851 | 0.62790 / 0.62886 | 0.63409 / 0.63246 | 2/5 và 2/5 |

Bản tối ưu trên thứ tự abstract thấp hơn chính bản abstract trên cả hai lượt OOF theo venue. Chưa xuất CSV mới. Chạy lại bằng [`optimize_fixed_shortlist.py`](results/experiments/aligned_specter_ensemble/optimize_fixed_shortlist.py).

### 04/12/2026 — Hiệu chỉnh phân phối năm nhãn theo venue và năm

Trong mỗi fold, ước lượng tỷ lệ của từng nhãn từ các bài fit cùng venue và năm, loại DOI trùng validation. Co tỷ lệ về mốc của venue để hạn chế tác động của nhóm ít bài. Dùng độ lệch còn lại để cập nhật phân phối nhãn từ hai nhánh SPECTER2 học cặp khó và câu abstract. Từ phân phối đã hiệu chỉnh, tính lại gain và xác suất đáng đọc để ghép vào bản abstract hiện tại. Quy tắc vẫn chọn 358 bài.

| Phương án | OOF theo venue, seed 42 / 137 | OOF theo venue và năm, seed 42 / 137 | Thắng fold giữ riêng so với bản 0.66879 |
|---|---:|---:|---:|
| Mốc Public 0.66879 | 0.62621 / 0.62711 | 0.63286 / 0.63177 | — |
| Mốc abstract Public 0.66851 | 0.62856 / 0.62919 | 0.63445 / 0.63306 | 3/5 và 4/5 |
| Ghép hiệu chỉnh vào bản title và ordinal | 0.62697 / 0.62775 | 0.63322 / 0.63201 | 1/5 và 1/5 |
| **Ghép hiệu chỉnh vào chọn và xếp của bản abstract** | **0.62894 / 0.62969** | **0.63494 / 0.63340** | **4/5 và 3/5** |
| Ghép vào bước chọn của bản abstract | 0.62897 / 0.62970 | 0.63492 / 0.63339 | 4/5 và 4/5 |

Bản hiệu chỉnh cả chọn và xếp nhỉnh nhất trên mẫu khớp đồng thời venue và năm trong hai lượt OOF ban đầu. Cố định bản đó để chấm thêm ba lượt lấy mẫu OOF theo venue.

| Seed lấy mẫu | Δ so với bản 0.66879 | Δ so với bản abstract 0.66851 | Thắng fold giữ riêng so với bản 0.66879 |
|---|---:|---:|---:|
| 104729 | +0.00232 | +0.00034 | 4/5 |
| 130363 | +0.00255 | +0.00042 | 4/5 |
| 174001 | +0.00227 | +0.00054 | 3/5 |

Ba lượt này chia lại cùng dữ liệu OOF. So với bản 0.66879, CSV thay 11 bài trong 358 bài được chọn. So với bản abstract, CSV thay 3 bài. Lượt nộp `59344759` ngày 04/12/2026 đạt **Public 0.66640**, giảm **0.00239** so với bản chính và **0.00211** so với bản abstract. Điểm Private chưa có. Giữ bản chính 0.66879. Chạy lại bằng [`calibrate_grade_priors.py`](results/experiments/aligned_specter_ensemble/calibrate_grade_priors.py) với `--confirm`. [CSV đã nộp](submissions/candidates/aligned_specter_grade_prior_grade_prior_ensemble_top358_trial.csv)

### 04/12/2026 — Fine-tune SPECTER2 học thứ tự theo nhóm bài

Fine-tune toàn bộ encoder trên RTX 3050, 5 fold, 3 epoch, seed 42. Cộng loss xếp hạng theo batch vào loss dự đoán năm nhãn. Epoch 1 và 3 ưu tiên xếp các bài cùng venue vào mỗi batch, epoch 2 trộn venue. Mục tiêu xếp hạng dùng gain và nhãn đáng đọc.

| Phương án | OOF theo venue, seed 42 / 137 | OOF theo venue và năm, seed 42 / 137 | Thắng fold giữ riêng so với bản 0.66879 |
|---|---:|---:|---:|
| Nhánh listwise độc lập | 0.62317 / 0.62393 | 0.62947 / 0.62838 | 0/5 và 2/5 |
| Ghép 35% listwise vào bản title | 0.62670 / 0.62745 | 0.63314 / 0.63195 | 3/5 và 3/5 |
| Ghép 20% vào chọn và xếp của bản abstract | 0.62799 / 0.62876 | 0.63383 / 0.63236 | 4/5 và 4/5 |
| Ghép 20% chỉ vào bước chọn của bản abstract | 0.62787 / 0.62865 | 0.63356 / 0.63207 | 4/5 và 4/5 |

Hai bản ghép listwise với abstract có nhiều fold thắng, nhưng OOF theo venue thấp hơn bản abstract gốc ở cả hai lượt. Chưa xuất CSV mới. Train bằng `train_class_distribution.py --listwise` và chấm bằng [`evaluate_listwise.py`](results/experiments/aligned_specter_ensemble/evaluate_listwise.py).

### 04/12/2026 — So sánh Hybrid RankNet cùng venue và Qwen3B QLoRA

Hybrid so ba lượt train title có cùng 5 fold, seed 42, 2 epoch và batch hiệu dụng 16. Bản đối chứng giữ DOI prefix và RankNet trên mọi cặp trong batch. Bản thứ hai bỏ DOI prefix khỏi input và chỉ tính RankNet với cặp cùng venue. Bản thứ ba thêm trọng số 0.35 cho các bài ICLP trong loss. Cả ba lượt vẫn dùng DOI để lọc trùng với fold validation. Mỗi lượt được chấm với gain thuần và với luật chọn 85% rank gain + 15% rank xác suất đáng đọc, vẫn xếp thứ tự theo gain. Train bằng [`train_hybrid_venue_oof.py`](scripts/train_hybrid_venue_oof.py).

| Cấu hình Hybrid | Gain thuần, OOF theo venue 42 / 137 | Chọn 85/15, OOF theo venue 42 / 137 | Chọn 85/15, OOF khớp venue và năm 42 / 137 |
|---|---:|---:|---:|
| Đối chứng DOI prefix và RankNet mọi cặp | 0.61642 / 0.61706 | 0.61461 / 0.61545 | 0.62193 / 0.62073 |
| Bỏ DOI prefix, RankNet cùng venue | 0.61360 / 0.61415 | 0.61274 / 0.61348 | 0.61900 / 0.61797 |
| Bỏ DOI prefix, RankNet cùng venue, trọng số ICLP 0.35 | 0.61338 / 0.61390 | 0.61523 / 0.61586 | 0.62148 / 0.62001 |

Với 85/15, giảm ICLP cải thiện 0.00249 / 0.00238 so với bản cùng venue trọng số đều. Cấu hình đầy đủ vẫn thấp hơn mốc Public 0.66879 khoảng 0.01098 / 0.01124 OOF theo venue. Gain thuần của đối chứng cũng cao hơn bản 85/15 tốt nhất. Ba cấu hình đã chạy đủ 15 lượt fit. Chưa xuất CSV nộp từ hướng Hybrid. Hai thay đổi bỏ DOI prefix và sửa RankNet được kiểm tra chung, nên chưa có kết quả riêng cho từng thay đổi.

Trên các cặp khác nhãn trong cùng venue và cùng fold, bản bỏ DOI prefix và sửa RankNet xếp đúng ít cặp hơn đối chứng ở cả bốn venue test. Giảm ICLP đưa CAV từ 75.68% lên 76.42% (đối chứng 76.29%), còn LICS đạt 75.49% so với 76.02% của đối chứng. Kiểm tra này dùng gain trước khi áp luật 85/15.

Qwen2.5-3B dùng QLoRA 4-bit và head phân loại 5 nhãn. Hai đầu vào là title/venue/năm và cùng đầu vào đó kèm ba bài gần nhất có nhãn. Chỉ truy hồi từ outer-train, lọc trùng ID, title chuẩn hóa và DOI. So thêm kNN độc lập và ghép 20% gain với SPECTER2. [Notebook Qwen trên Kaggle](https://www.kaggle.com/code/lancheese1906/co3029-qwen3b-retrieval-oof)

Đối chứng kNN đã chạy đủ năm fold. OOF cùng tỷ lệ venue đạt **0.54973 / 0.55103** độc lập, và **0.62465 / 0.62580** khi ghép 20% với SPECTER2 0.66879. Ghép kNN giảm **0.00156 / 0.00130** so với mốc. Đây là kết quả của kNN trong bộ đối chứng retrieval.

Thử QLoRA local trên RTX 3050 4 GB. Batch 2 qua smoke test nhưng mất khoảng mười phút để train một lượt title; trước khi xuất dự đoán, tăng batch vật lý lên 4 và giữ batch hiệu dụng 16. Bài thử độ dài tối đa 192 token dùng khoảng 3.64 GiB bộ nhớ CUDA. Bản local dùng một epoch và cùng seed cho hai đầu vào ở mỗi fold.

| Phương án | OOF trên 400 bài thuộc venue test trong fold 1 | AUC `Label > 1` |
|---|---:|---:|
| SPECTER2 0.66879 | 0.62458 | — |
| SPECTER2 hiệu chỉnh phân phối nhãn | 0.63141 | — |
| kNN độc lập | 0.56233 | 0.67673 |
| Qwen title độc lập | 0.41511 | 0.48710 |
| Qwen có ba hàng xóm độc lập | 0.48847 | 0.60867 |
| Ghép 20% Qwen title với SPECTER2 0.66879 | 0.62270 | — |
| Ghép 20% Qwen có hàng xóm với SPECTER2 0.66879 | 0.62240 | — |

Câu hỏi về lợi ích của retrieval được kiểm tra trực tiếp trên cùng fold: Qwen dùng hàng xóm tốt hơn Qwen title độc lập, nhưng thấp hơn kNN. Cả hai bản ghép đều chưa cải thiện mốc. Bảng này chấm riêng fold 1. Báo cáo local trong `qwen_full_local/fold_diagnostics.csv`. Mã chấm chung là [`evaluate_hybrid_and_qwen.py`](results/experiments/aligned_specter_ensemble/evaluate_hybrid_and_qwen.py).

Trên 500 mẫu cùng tỷ lệ venue lấy trong fold 1 và chấm theo hai nửa, ghép 20% Qwen title vào mốc hiệu chỉnh phân phối nhãn giảm **0.00276** và thắng **92/500** mẫu. Ghép 20% Qwen có hàng xóm giảm **0.00089**, thắng **198/500** mẫu. Đây là kiểm tra độ nhạy khi chia lại cùng fold, dữ liệu gốc vẫn chỉ từ một fold. Báo cáo local trong `qwen_full_local/fold1_paired_venue.csv`.

Sau khi có fold 2, ghép các dự đoán OOF của hai fold rồi lấy 500 mẫu theo tỷ lệ venue cho mỗi seed 713 và 967. Chọn danh sách trên đủ 596 bài của mỗi mẫu, chấm hai nửa và lấy trung bình.

| Phương án | OOF hai fold theo venue, seed 713 / 967 |
|---|---:|
| SPECTER2 0.66879 | 0.62630 / 0.62582 |
| SPECTER2 hiệu chỉnh phân phối nhãn | 0.62952 / 0.62898 |
| kNN độc lập | 0.55687 / 0.55648 |
| Qwen title độc lập | 0.40984 / 0.41018 |
| Qwen có hàng xóm độc lập | 0.47335 / 0.47294 |
| Ghép 20% Qwen title vào bản 0.66879 | 0.62443 / 0.62403 |
| Ghép 20% Qwen có hàng xóm vào bản 0.66879 | 0.62433 / 0.62376 |
| Ghép 20% Qwen title vào bản hiệu chỉnh phân phối nhãn | 0.62958 / 0.62902 |
| Ghép 20% Qwen có hàng xóm vào bản hiệu chỉnh phân phối nhãn | 0.62894 / 0.62856 |

Bản ghép Qwen title và mốc hiệu chỉnh phân phối nhãn gần như hòa, delta +0.00006 / +0.00004 và thắng 234/500 rồi 238/500 mẫu. Bản ghép có hàng xóm giảm 0.00058 / 0.00042. Đây là kết quả lấy mẫu từ hai fold. Báo cáo local trong `qwen_full_local/fold12_paired_venue.csv`.

Phiên Kaggle đầu thất bại trước khi train vì `bitsandbytes==0.46.1` thiếu binary CUDA 13.0 cho runtime mới. Notebook đã được cập nhật sang `bitsandbytes==0.49.0` và kiểm tra NF4 trực tiếp trên CUDA trước khi tải model. Phiên thử lại dùng hai T4 cho hai đầu vào trên fold 3, đã bắt đầu train và sau đó báo `CANCEL_ACKNOWLEDGED` trước khi xuất đủ dự đoán. Điểm Qwen trong các bảng lấy từ phiên local. Notebook local giữ cấu hình đầy đủ năm fold. [Kaggle](https://www.kaggle.com/code/lancheese1906/co3029-qwen3b-retrieval-oof)

Dừng thử nghiệm Qwen ở pilot theo lựa chọn của nhóm. Hai fold đầu có đủ dự đoán của cả hai nhánh còn fold 3 chỉ có dự đoán của nhánh title. Kết luận so sánh dùng hai fold đầu. Hybrid đã chấm đủ năm fold. Hai hướng thử chưa cho mức tăng OOF đủ để xuất CSV mới và chưa có điểm Kaggle Public hoặc Private.

Xem [bảng điểm Hybrid qua 5 fold](results/experiments/aligned_specter_ensemble/hybrid_venue_output/paired_comparisons.csv) và [bảng tóm tắt pilot Qwen](results/experiments/aligned_specter_ensemble/qwen_full_local/fold12_paired_venue.csv).

### 04/12/2026 — SPECTER2 Hybrid, SciNCL, DeBERTa-v3-base và ghép worthwhile

Thử nghiệm trên cùng 5 fold BGE, 3 seed `(42, 123, 456)`, cố định 3 epoch bằng [`scripts/train_aligned_oof_specter_hybrid.py`](scripts/train_aligned_oof_specter_hybrid.py). Thay loss sang `MSE + 0.2·BCE + 0.1·RankNet` (batch 16), ghép `[CLS] + MeanPool` (1.536 chiều), Multi-Sample Dropout 5 nhánh (`0.1`–`0.5`) và thêm `DOI prefix` vào chuỗi đầu vào.

| Phương án (top 358, cùng tỷ lệ venue, seed 42 / 137) | OOF `venue_matched` | OOF `unstratified` | Thắng fold giữ riêng | Ghi chú |
|---|---:|---:|---:|---|
| Mốc title gốc (`0.66859`) | 0.62612 / — | 0.63259 / — | — | Mốc đối chiếu |
| SPECTER2 Hybrid `raw_gain` (`title`) | 0.62729 / 0.62828 | 0.63410 / 0.63402 | — | Thắng baseline 15/15 chỉ số |
| **SPECTER2 Hybrid + `worthwhile 85/15`** (`title`) | **0.62810 / 0.62893** | **0.63476 / 0.63481** | **4/5** | Chọn `85% rank(gain) + 15% rank(P(Label>1))`, xếp bằng `raw_gain`. Đã nộp **Public 0.66476** |
| `malteos/scincl` Hybrid (`title`) | 0.62155 / — | 0.62806 / — | — | Blend 5–50% không thắng rõ |
| `microsoft/deberta-v3-base` Hybrid (LLRD 0.9, FP32) | 0.58566 / — | 0.59250 / — | — | Độc lập yếu; ghép 5% vào bước chọn đạt 0.62887 / 0.62960 (thắng 2/5 fold) |

Chấm bằng [`scripts/evaluate_hybrid_aux.py`](scripts/evaluate_hybrid_aux.py) và [`scripts/evaluate_blend.py`](scripts/evaluate_blend.py). Nhánh `abstract_multiseed` tiếp tục thấp hơn `title_multiseed` trên cả SPECTER2 (`0.62252`) lẫn SciNCL (`0.61397`). Lưu ý `DOI prefix` `10.24963` giảm tỷ lệ từ 18.5% (train test-venues) xuống 9.9% (test).

### 05/12/2026 — Audit A1–A5 và hiệu chỉnh cấu trúc kỷ yếu (H1)

Chạy kiểm tra chẩn đoán [`scripts/audit_a1_a5.py`](scripts/audit_a1_a5.py) trên OOF `SPECTER2 Hybrid` (`aligned_specter_hybrid_oof_results.zip`) để tìm nút thắt ngoài văn bản tiêu đề:

- **A1 (Bài sót trong `CAV ∪ LICS`):** 64.7% bài dương bị sót ngoài top 60% là `Label 2` (29.8% `Label 3`, 5.5% `Label 4`, 0% `Label 5`). Pairwise AUC: `1 vs 4–5 = 0.9342`, `1 vs 3 = 0.7868`, `1 vs 2 = 0.6909`, `1 vs >1 = 0.7860` (ranh giới 1–2 vẫn còn tín hiệu).
- **A3 (Cấu trúc kỷ yếu — tín hiệu mới):** Phần dư (`Label - SPECTER2`) trong `CAV ∪ LICS` có **`vol_icc = 0.0564`** theo mã quyển DOI (vượt ngưỡng `0.02`) và tự tương quan **`id` liền kề lag-1 `r = +0.0773` (`p = 0.008`)**.
- **A4 (Từ khóa `CAV ∪ LICS`):** 7 cụm có `|z| > 3.0` (`p = 0.0`): nhóm dương mạnh gồm *probabilistic (+4.28), learning (+3.48), neural (+3.31), networks (+3.20), logic (+3.04)*; nhóm âm gồm *computer (-3.36), quantum (-3.04), homotopy (-2.13), smt (-2.11)*.
- **A5 (Độ phủ ngoài):** 69.3% bài test có tác giả từng xuất hiện trong train; 68.1% bài `CAV ∪ LICS` trong test có DOI `10.xxxx` hợp lệ (đủ điều kiện khai thác OpenAlex).

Từ kết quả A3, [`scripts/probe_h1_proceedings.py`](scripts/probe_h1_proceedings.py) cộng thêm điều chỉnh phần dư kỷ yếu (`0.5 × vol_shrunk_res + 0.5 × id_nbr_w3_res` trong cửa sổ `id ±3`, fit hoàn toàn trên `outer-train` sau khi loại validation, trùng title và trùng DOI):

| Phương án (`h1_direct_on_ww`, top 358) | OOF `venue_matched` (seed 42 / 137) | Tỷ lệ thắng (`win%`) | OOF `unstratified` | Thắng fold giữ riêng |
|---|---:|---:|---:|---:|
| H1 trên nền `SPECTER2` gốc (`0.66859`) | **0.62869** / — (`+0.00239`) | 77.8% | 0.63575 (83.0%) | 3/5 (`h1_direct_on_base` **4/5**, 0.63587) |
| **H1 trên nền `SPECTER2 Hybrid`** | **0.63129 / 0.63199** (`+0.00319 / +0.00306`) | **83.2% / 82.0%** | **0.63723 / 0.63757** | 3/5 (`h1_direct_on_base` **4/5**, 0.63670) |

- **Quyết định H1:** OOF tăng mạnh nhưng Public giảm xuống **0.66242** (`-0.00637` so với `0.66879`) do phụ thuộc cấu trúc đánh số `id` và `DOI volume` đặc thù của tập train → **dừng hướng H1**.

### 05/12/2026 — Thực nghiệm H2 (Frozen LLM), H3 (OpenAlex Coupling) và Audit chống Overfit

Kiểm chứng hai hướng mở rộng sạch metadata ngoài `id`/`DOI prefix` trên cùng 5 fold aligned, mặc định ghép trên nền `SPECTER2 title_multiseed` sạch (`Public 0.66859`: OOF `venue_matched` `0.62612 / 0.62702`, `unstratified` `0.63259 / 0.63306`, `outer_fold` `0.63100`):

- **H3 — OpenAlex Bibliographic Coupling** ([`scripts/run_h3_openalex_coupling.py`](scripts/run_h3_openalex_coupling.py), [`summary.csv`](results/experiments/h3_openalex/summary.csv)):
  - Lấy `1.813` bản ghi DOI từ OpenAlex (`11.032` token `ref`/`rel`/`topic`), độ phủ `>= 8` refs trong `CAV ∪ LICS` đạt **64.9%** (`Train = 57.3%`, `Test = 59.6%`).
  - Dùng `TruncatedSVD(128)` + cosine kernel trên phần dư từng venue trong outer-train. **Partial Spearman** với phần dư SPECTER2 trong `CAV ∪ LICS` (`n = 817`) chỉ đạt **`-0.0056`**.
  - `h3_rank_blend_95_5` chỉ nhỉnh ở `venue_matched` (`0.62639 / 0.62734`, `+0.00028 / +0.00032`), nhưng giảm trên `unstratified` (`0.63251 / 0.63301`, `-0.00009 / -0.00005`) và thua **`4/5` outer folds** (`1/5` wins, `0.63063`, `-0.00038`); các trọng số `>= 10%` đều giảm. **Quyết định:** Dừng H3, không xuất CSV.

- **H2 — Frozen LLM (`Qwen3-Embedding-4B` + 8 genre logits `Qwen2.5-7B-Instruct`)** ([`notebooks/extract_h2_qwen_embedding_kaggle.ipynb`](notebooks/extract_h2_qwen_embedding_kaggle.ipynb), [`scripts/evaluate_h2_frozen_llm.py`](scripts/evaluate_h2_frozen_llm.py), [`seed 42`](results/experiments/h2_frozen_llm_eval_seed42/summary.csv), [`seed 137`](results/experiments/h2_frozen_llm_eval/summary.csv)):
  - Trích xuất embedding đóng băng trên chuỗi `Title | Venue | Year | Authors`, sau đó fit `PCA(256) + RidgeCV / LogisticRegression` trong từng outer-fold. Các nhánh dùng 8 genre logits (`h2_genre_stack`: `-0.00238 / -0.00211`; `blend_sp85_h2emb10_genre5`: `+0.00122 / +0.00126`, `2/5` folds) đều kém hơn chỉ dùng embedding.

| Phương án H2 (top 358, `pca256`, seed 42 / 137) | `venue_matched` (win%) | `unstratified` (win%) | `outer_fold` (wins) | Ghi chú |
|---|---:|---:|---:|---|
| `blend_sp80_h2emb20` (80% SP + 20% H2) | `0.62765 / 0.62868` (67.2% / 69.2%) | `0.63427 / 0.63471` | `0.63274` (**4/5**) | Tăng chủ yếu `relevance` |
| `blend_sp85_h2emb15` (85% SP + 15% H2) | `0.62792 / 0.62884` (71.8% / 74.2%) | `0.63407 / 0.63453` | `0.63247` (3/5) | Tăng cả `relevance` & `coverage` |
| `sel_sp80_h2worth10_spworth10_ord_sp` | `0.62816 / 0.62908` (76.4% / 76.6%) | `0.63449 / 0.63497` | `0.63307` (3/5) | Đẩy `coverage` bằng `P(Label > 1)` |

- **Audit chống Overfit H2 ([`scripts/audit_h2_generalization.py`](scripts/audit_h2_generalization.py), [`report.json`](results/experiments/h2_generalization_audit/report.json), [`pca_sweep.csv`](results/experiments/h2_generalization_audit/pca_sweep.csv)) — Cảnh báo nhóm KHÔNG đi theo hướng này:**
  1. **Adversarial Validation (`Train` test-venues vs `Test.csv`):** **`adv_auc_pca64 = 0.6654`**, **`adv_auc_pca256 = 0.7607`** (vượt ngưỡng `<= 0.65`). Do prompt chứa `Venue | Year | Authors`, các chiều PCA cao phân biệt rất mạnh Train và Test thay vì chỉ mang ngữ nghĩa khoa học chung.
  2. **Khử `(Venue × Year)` & Forward Holdout (`<= 2019` fit → `> 2019` test):**
     - Trong từng nhóm `(venue, year)` cố định (`n = 1.261`, `27.927` cặp `CAV ∪ LICS`): `Spearman(H2, sp_residual)` bị âm (**`-0.0218`** ở `pca128`, **`-0.0416`** ở `pca256`); pairwise accuracy ở `pca256` giảm từ `0.77939` xuống **`0.77771` (`-0.00168`)**.
     - Khi dự đoán sang năm mới (`> 2019`, `n = 743`): `Spearman(H2, sp_residual) = -0.0475`, **`blend_80_20` giảm `-0.00432`** (`0.56257` vs `0.56689`), `ord_only_80_20` cũng giảm nhẹ (`0.56654`).
  3. **Hạ dung lượng PCA (`256 → 64`):** Giảm xuống `pca64` làm `blend_85_15` mất một nửa mức tăng (`+0.00087 / +0.00095`), `outer_fold` chỉ còn `2/5–3/5`. Ngay cả chế độ giữ nguyên 358 bài (`ord_only_85_15`) vẫn âm nhẹ trên forward holdout.
  4. **Diff `Test.csv` vs `0.66879`:** `80/20` đổi 9/358 bài, đẩy nhầm một số bài research CAV (*PrIC3*, *An SMT Solver...*, *Synthesizing Reactive Systems...*) để lấy bài trùng từ khóa train (*Learning*) và cụm `cav 2019`.
  - **Kết luận:** Tương tự `H1 (0.66242)`, `grade_prior (0.66640)` và `Hybrid ww (0.66476)`, mức tăng OOF của H2 đến từ việc 5-fold chia lẫn bài cùng năm/tác giả với train chứ không tổng quát hóa trong `(venue, year)` hay sang năm mới. **Không nộp H2 để bảo vệ Private LB; giữ nguyên [`aligned_specter_upper_tail_rerank_top358_trial.csv`](submissions/candidates/aligned_specter_upper_tail_rerank_top358_trial.csv) (`Public 0.66879`).**

### 05/12/2026 — Đồng thuận ensemble và hiệu chỉnh sai số từ bốn encoder

Chọn 358/596 bài ở tất cả phương án. Với mỗi seed lấy 500 danh sách 596 bài OOF theo tỷ lệ venue, 500 danh sách khớp cả venue và năm, và 500 danh sách ngẫu nhiên trong các venue có mặt ở test. Chọn bài trước khi chia từng danh sách thành hai nửa 298 bài để chấm. Dùng cùng danh sách và cùng cách chia để so từng cặp với bản **Public 0.66879**, bản abstract **0.66851** và grade-prior **0.66640**. Công thức ghép và tiêu chí xuất CSV được cố định trước khi chấm. Điểm Kaggle chỉ dùng làm mốc đã ghi nhận.

**Ghép đồng thuận.** Trung bình hoặc trung vị các điểm chọn và xếp từ các bản SPECTER2 đã mạnh. Các nhánh trong nhóm này có chung model title và nhiều tín hiệu phụ.

| Phương án | OOF theo venue, seed 8191 / 15013 | OOF khớp venue và năm | OOF ngẫu nhiên | Thắng fold so với 0.66879 | Bài thay trong 358 |
|---|---:|---:|---:|---:|---:|
| Trung bình upper-tail, title + ordinal và abstract | 0.62658 / 0.62734 | 0.63273 / 0.63356 | 0.63431 / 0.63358 | 3/5 và 4/5 | 5 |
| Trung vị bốn bản, thêm grade-prior | 0.62685 / 0.62773 | 0.63305 / 0.63379 | 0.63452 / 0.63384 | 3/5 và 4/5 | 7 |
| Trung vị chỉ để chọn, xếp theo upper-tail | 0.62662 / 0.62755 | 0.63294 / 0.63369 | 0.63435 / 0.63367 | 3/5 và 2/5 | 7 |
| 50% upper-tail + 50% trung vị | 0.62646 / 0.62731 | 0.63277 / 0.63358 | 0.63427 / 0.63372 | 2/5 và 5/5 | 4 |

Trung vị chọn và xếp tăng 0.00090–0.00103 OOF theo venue so với bản chính. Cả bốn cách ghép đều thấp hơn bản abstract trong mọi mẫu theo venue và venue/năm, nên dừng hướng này. Xem [mã chấm](results/experiments/aligned_specter_ensemble/evaluate_consensus_and_authors.py) và [bảng điểm](results/experiments/aligned_specter_ensemble/consensus_only/paired_comparisons.csv).

**Hồi quy sai số từ bốn encoder.** Dùng SPECTER2 học cặp khó (2 seed), SciBERT, SPECTER2 listwise và SPECTER2 có adapter phân loại (1 seed mỗi nhánh). Từ mỗi nhánh lấy gain, xác suất đáng đọc và xác suất nhãn 4–5. Trong mỗi fold gốc, fit Ridge đối chứng từ hai score title, sau đó fit Ridge thứ hai dự đoán sai số của đối chứng khi biết bốn nhánh bổ sung. Hiệu chỉnh gain để xếp và ghép thêm xác suất đáng đọc khi chọn. Cả hai Ridge dùng `alpha=60`. Dự đoán hiệu chỉnh OOF giữ nhóm tiêu đề và DOI của bài chấm ngoài bước fit. Khi áp dụng cho test, fit hiệu chỉnh từ validation của từng fold, chấm dự đoán test của chính fold đó rồi lấy trung bình năm fold.

| Phương án | OOF theo venue, seed 8191 / 15013 | OOF khớp venue và năm | OOF ngẫu nhiên | Thắng fold so với 0.66879 | Bài thay trong 358 |
|---|---:|---:|---:|---:|---:|
| Upper-tail, mốc Public 0.66879 | 0.62581 / 0.62682 | 0.63241 / 0.63316 | 0.63341 / 0.63282 | — | 0 |
| Abstract, mốc Public 0.66851 | 0.62773 / 0.62886 | 0.63420 / 0.63485 | 0.63578 / 0.63495 | 4/5 và 3/5 | 10 |
| Grade-prior, mốc Public 0.66640 | 0.62825 / 0.62931 | 0.63475 / 0.63523 | 0.63680 / 0.63595 | 4/5 và 3/5 | 11 |
| Trung bình đều bốn encoder, độc lập | 0.62741 / 0.62856 | 0.63554 / 0.63615 | 0.63468 / 0.63328 | 2/5 và 3/5 | 16 |
| 20% trung bình bốn encoder + 80% abstract | 0.62777 / 0.62907 | 0.63423 / 0.63497 | 0.63684 / 0.63591 | 4/5 và 4/5 | 11 |
| Hiệu chỉnh chọn và xếp cho upper-tail | 0.62549 / 0.62674 | 0.63256 / 0.63330 | 0.63383 / 0.63317 | 3/5 và 3/5 | 5 |
| **Hiệu chỉnh chọn và xếp cho abstract** | **0.62820 / 0.62911** | **0.63618 / 0.63672** | **0.63636 / 0.63561** | **4/5 và 4/5** | **13** |
| Hiệu chỉnh chỉ bước chọn cho abstract | 0.62788 / 0.62877 | 0.63586 / 0.63639 | 0.63608 / 0.63531 | 4/5 và 4/5 | 13 |

Phương án hiệu chỉnh cả chọn lẫn xếp vượt tiêu chí thử đã cố định. Hai seed xác nhận 25793 và 40177 cho **+0.00257 / +0.00250** theo venue so với upper-tail, thắng **375/500 / 366/500** cặp và **4/5 fold** mỗi lượt. So với bản abstract, delta theo venue là **+0.00032 / +0.00042** và theo venue/năm là **+0.00175 / +0.00168**. So với grade-prior, hai lượt xác nhận gần hòa theo venue (**−0.00025 / +0.00005**) và tốt hơn theo venue/năm (**+0.00143 / +0.00134**). Các lượt xác nhận chia lại cùng dự đoán OOF. CSV đạt **Public 0.66430** theo ảnh của nhóm, giảm **0.00449** so với upper-tail. Private chưa ghi nhận. Xem [CSV đã nộp](submissions/candidates/aligned_specter_encoder_residual_abstract_top358_trial.csv), [script](results/experiments/aligned_specter_ensemble/diverse_model_residuals.py), [bảng điểm](results/experiments/aligned_specter_ensemble/diverse_model_residuals/paired_comparisons.csv) và [xác nhận](results/experiments/aligned_specter_ensemble/diverse_model_residuals/confirmation.csv).

**Độ nhạy số bài chọn.** Chấm thêm seed 66553 sau khi cố định mô hình và CSV. Mỗi hàng so với upper-tail và abstract ở cùng số lượng bài. Điểm tuyệt đối cao nhất tại 358 ở cả hai cách khớp, nên giữ CSV 358 bài. [Bảng đầy đủ](results/experiments/aligned_specter_ensemble/diverse_model_residuals/cutoff_sensitivity.csv)

| Số bài | OOF theo venue | Δ so với upper-tail | Δ so với abstract | OOF khớp venue và năm | Δ so với upper-tail | Δ so với abstract |
|---:|---:|---:|---:|---:|---:|---:|
| 333 | 0.62895 | +0.00350 | +0.00108 | 0.63401 | +0.00342 | +0.00092 |
| 358 | 0.62949 | +0.00251 | +0.00037 | 0.63571 | +0.00311 | +0.00155 |
| 387 | 0.62747 | +0.00152 | +0.00074 | 0.63300 | +0.00083 | −0.00026 |

### 05/12/2026 — Ẩn ngẫu nhiên tên tác giả khi train SPECTER2

Fine-tune toàn bộ SPECTER2 base trên RTX 3050, đủ 5 fold, seed 42, 3 epoch, batch 4 và tích lũy gradient để đạt batch hiệu dụng 16. Trong mỗi epoch, ẩn tên tác giả của mỗi bài với xác suất 50%, giữ title, venue và năm. Cả hai phiên bản input được chấm bằng cùng checkpoint. Dùng loss phân phối năm nhãn và loss phụ cho các ngưỡng thứ tự. Giữ nhóm title và DOI của validation ngoài tập fit. Không lấy thêm dữ liệu trong lần chạy này.

| Phương án | OOF theo venue, seed 8191 / 15013 | OOF khớp venue và năm | OOF ngẫu nhiên | Thắng fold so với 0.66879 | Bài thay trong 358 |
|---|---:|---:|---:|---:|---:|
| Chấm với tên tác giả | 0.62088 / 0.62200 | 0.62879 / 0.62978 | 0.63103 / 0.62989 | 3/5 và 2/5 | 20 |
| Chấm khi ẩn tên tác giả | 0.62249 / 0.62340 | 0.63121 / 0.63197 | 0.63217 / 0.63105 | 4/5 và 3/5 | 22 |
| Trung bình hai đầu vào | 0.62160 / 0.62261 | 0.62983 / 0.63073 | 0.63201 / 0.63088 | 4/5 và 3/5 | 21 |
| Ghép 20% trung bình vào upper-tail | 0.62573 / 0.62682 | 0.63235 / 0.63308 | 0.63357 / 0.63295 | 3/5 và 2/5 | 4 |
| Ghép 20% trung bình vào abstract | 0.62618 / 0.62725 | 0.63233 / 0.63311 | 0.63575 / 0.63480 | 4/5 và 4/5 | 11 |
| Cộng 20% chênh lệch khi ẩn tên vào abstract | 0.62803 / 0.62920 | 0.63447 / 0.63519 | 0.63614 / 0.63525 | 4/5 và 3/5 | 10 |

Ẩn tên ở bước chấm cải thiện nhánh độc lập khoảng 0.0014–0.0016 theo venue. Cách ghép dùng chênh lệch gain giữa hai input, giới hạn trong ±0.12 trước khi nhân 0.2, rồi cộng vào điểm chọn và xếp của abstract. Hai lượt xác nhận tăng **0.00256 / 0.00236** theo venue so với upper-tail và thắng **4/5 fold** mỗi lượt. So với abstract, tăng **0.00032 / 0.00028** theo venue và **0.00019 / 0.00030** theo venue/năm. AUC phát hiện bài đáng đọc tăng từ 0.78791 lên 0.79348 ở CAV và từ 0.74938 lên 0.75488 ở LICS khi ẩn tên. Đã xuất CSV thử dự phòng, chưa ghi nhận Public hay Private. Ưu tiên bản hiệu chỉnh bốn encoder trong lượt tiếp theo vì mức tăng khi khớp venue và năm lớn hơn. [CSV dự phòng](submissions/candidates/aligned_specter_author_delta20_abstract_top358_trial.csv)

Chạy lại bằng [script train](results/experiments/aligned_specter_ensemble/train_class_distribution.py) với `--author-dropout --folds 1 2 3 4 5 --seeds 42 --batch 4`, trỏ `--project` tới thư mục `project` giải nén từ gói đầu vào đã đồng bộ fold. Chấm bằng [script đánh giá](results/experiments/aligned_specter_ensemble/evaluate_consensus_and_authors.py) với `--author-source` trỏ đến thư mục chứa năm file NPZ. Xem [bảng điểm](results/experiments/aligned_specter_ensemble/author_dropout/paired_comparisons.csv) và [hai lượt xác nhận](results/experiments/aligned_specter_ensemble/author_dropout/confirmation.csv).

### 05/12/2026 — Ghép hai phương án đã qua kiểm tra

Lấy trung bình 50/50 điểm chọn và điểm xếp của hai phương án mới. Giữ 358 bài. Dùng hai seed lấy mẫu khác, 67957 và 69899. Điều kiện xuất CSV là tăng ít nhất 0.0005 và thắng hơn nửa số cặp so với từng thành phần trên cả hai cách lấy mẫu khớp test, đồng thời thắng ít nhất 3/5 fold so với từng thành phần.

| Phương án | OOF theo venue, seed 67957 / 69899 | OOF khớp venue và năm | OOF ngẫu nhiên | Thắng fold so với 0.66879 |
|---|---:|---:|---:|---:|
| Upper-tail, mốc Public 0.66879 | 0.62581 / 0.62626 | 0.63330 / 0.63246 | 0.63280 / 0.63229 | — |
| Bản hiệu chỉnh bốn encoder | 0.62859 / 0.62887 | **0.63657 / 0.63561** | 0.63558 / 0.63518 | 4/5 và 4/5 |
| Bản hiệu chỉnh bằng cách ẩn tác giả | 0.62846 / 0.62860 | 0.63496 / 0.63400 | 0.63550 / 0.63485 | 3/5 và 3/5 |
| Ghép 50/50 hai bản | 0.62865 / 0.62870 | 0.63532 / 0.63434 | **0.63626 / 0.63566** | 5/5 và 5/5 |

Bản ghép tăng trên mẫu ngẫu nhiên nhưng kém bản bốn encoder **0.00124 / 0.00127** trên mẫu khớp venue và năm. Bản ghép sẽ thay 11 trong 358 bài so với upper-tail. Giữ bản bốn encoder làm CSV thử ưu tiên và không xuất CSV nộp từ phép ghép. Chạy `diverse_model_residuals.py --author-source <thư mục chứa năm NPZ>` để tái lập. [Bảng so sánh](results/experiments/aligned_specter_ensemble/diverse_model_residuals/author_blend/paired_comparisons.csv)

### 05/12/2026 — Chủ đề và đồ thị trích dẫn OpenAlex

Đọc 1.878 bản ghi công khai từ các ID OpenAlex đã lưu. Xác minh lại DOI, tiêu đề và năm để ghép 1.497/2.494 bài train và 346/596 bài test. Có danh sách tham chiếu cho 1.487 bài train và 346 bài test. Thử kernel cho bài dùng chung tài liệu tham chiếu, kernel cho topic/subfield/keyword, kernel kết hợp cả hai và hiệu chỉnh theo bài trích dẫn trực tiếp. Mỗi fold chỉ học từ nhãn tập fit và bỏ DOI trùng validation. Chọn 358 bài. [Các trường của OpenAlex](https://help.openalex.org/data/works/attributes/) · [Danh sách tham chiếu](https://help.openalex.org/data/works/references/)

| Tín hiệu | OOF theo venue khi dùng riêng, seed 8191 / 15013 | Khi ghép vào upper-tail | Khi ghép vào abstract |
|---|---:|---:|---:|
| Kernel title đối chứng | 0.61820 / 0.61843 | — | — |
| Tham chiếu chung | 0.61800 / 0.61815 | 0.62529 / 0.62614 | 0.62618 / 0.62726 |
| Chủ đề và từ khóa | 0.61564 / 0.61592 | 0.62601 / 0.62710 | 0.62585 / 0.62689 |
| Tham chiếu chung và chủ đề | 0.61569 / 0.61594 | 0.62567 / 0.62659 | 0.62581 / 0.62681 |
| Cạnh trích dẫn trực tiếp và tham chiếu chung | 0.61709 / 0.61732 | 0.62530 / 0.62601 | 0.62531 / 0.62619 |

Trên 1.243 bài train đã ghép thuộc venue test, AUC phát hiện bài đáng đọc của kernel title là **0.73883**, cao hơn cả bốn phương án có đồ thị (**0.72754–0.73478**). Kernel chủ đề ghép upper-tail tăng 0.00020–0.00027 theo venue nhưng thắng 2/5 fold mỗi lượt. Cả bốn cách bổ sung vào bản abstract đều giảm điểm. Dừng hướng này và chưa xuất CSV. Tải snapshot bằng `fetch_openalex_metadata.py --citation-graph` và chấm bằng [citation_graph_ranker.py](results/experiments/aligned_specter_ensemble/citation_graph_ranker.py). [Bảng điểm](results/experiments/aligned_specter_ensemble/citation_graph/paired_comparisons.csv) · [Chẩn đoán AUC](results/experiments/aligned_specter_ensemble/citation_graph/graph_diagnostics.csv)

### 05/12/2026 — Dùng abstract và chủ đề làm mục tiêu phụ lúc train

Train MLP trên embedding title SPECTER2 base, SPECTER2 classification và BGE đã cố định, kèm venue và năm. Ba cấu hình dùng cùng 5 fold, seed train 42 và 123, 24 epoch, batch 96. Đối chứng dự đoán năm nhãn bằng cross-entropy và loss thứ tự. Hai bản mở rộng dự đoán thêm 48 thành phần PCA của embedding abstract đã xác minh, hoặc dự đoán thêm cả 32 thành phần SVD của chủ đề OpenAlex. Fit các phép chiếu trong mỗi tập train và tính loss phụ chỉ cho bài có nguồn tương ứng. Khi suy luận cả ba cấu hình dùng cùng input title và metadata. Nhánh này học được từ 1.642 abstract train đã xác minh. Khi ghép, áp dụng một nửa chênh lệch gain với đối chứng và dùng thêm chênh lệch xác suất đáng đọc ở bước chọn.

| Phương án | OOF theo venue, seed 8191 / 15013 | OOF khớp venue và năm | Thắng fold so với 0.66879 |
|---|---:|---:|---:|
| Đối chứng title | 0.60121 / 0.60165 | 0.60375 / 0.60380 | 0/5 và 0/5 |
| Thêm mục tiêu abstract | 0.60366 / 0.60450 | 0.60766 / 0.60759 | 0/5 và 0/5 |
| Mục tiêu abstract, ghép vào upper-tail | 0.62667 / 0.62766 | 0.63460 / 0.63515 | 3/5 và 3/5 |
| Mục tiêu abstract, ghép vào bản abstract | 0.62810 / 0.62922 | **0.63671 / 0.63750** | 3/5 và 3/5 |
| Hai mục tiêu abstract và chủ đề | 0.60141 / 0.60210 | 0.60591 / 0.60607 | 0/5 và 0/5 |
| Hai mục tiêu, ghép vào upper-tail | 0.62706 / 0.62823 | 0.63495 / 0.63550 | 2/5 và 3/5 |
| Hai mục tiêu, ghép vào bản abstract | **0.62838 / 0.62949** | 0.63655 / 0.63695 | 3/5 và 3/5 |

Bản hai mục tiêu ghép abstract tăng **0.00292 / 0.00260** OOF theo venue và **0.00341 / 0.00349** theo venue/năm ở hai lượt xác nhận. Trên fold giữ riêng, bản này thắng 3/5 so với upper-tail và 2/5 so với abstract mỗi lượt. Đã xuất CSV thử 596 ID và 358 bài được chọn, đổi 13 bài so với upper-tail. Điểm Public và Private chưa ghi nhận. Mức tăng OOF ở cùng cỡ các thử nghiệm trước, trong đó hiệu chỉnh bốn encoder đã giảm điểm Public. [CSV thử](submissions/candidates/aligned_specter_with_abstract_and_topic_teachers_abstract_top358_trial.csv) · [Script](results/experiments/aligned_specter_ensemble/abstract_distillation.py) · [Bảng điểm](results/experiments/aligned_specter_ensemble/abstract_distillation/paired_comparisons.csv) · [Xác nhận](results/experiments/aligned_specter_ensemble/abstract_distillation/confirmation.csv)

#### Kiểm tra độ nhạy khi giữ riêng các cụm năm

Train lại ba nhánh độc lập trên năm cụm năm giữ riêng, gồm tất cả venue trong train. Chỉ dùng một tập con dữ liệu train để fit, giữ cả cụm năm ngoài tập fit và loại các bài fit trùng DOI hoặc tiêu đề chuẩn hóa. Giữ nguyên hai seed, kiến trúc, số epoch và tỷ lệ chọn của thí nghiệm. Dùng các file embedding đã lưu theo thứ tự ID chung của train và test, rồi chỉ lấy dòng train để fit và chấm. Tỷ lệ venue, năm và điểm Public của test không tham gia phép thử này.

| Cụm năm giữ riêng | Số bài | Title đối chứng | Thêm abstract | Thêm abstract và chủ đề |
|---|---:|---:|---:|---:|
| 2016–2017 | 414 | 0.58715 | 0.59341 | 0.59373 |
| 2018–2019 | 467 | 0.59247 | 0.59413 | 0.58892 |
| 2020–2021 | 518 | 0.63386 | 0.63353 | 0.63555 |
| 2022–2023 | 487 | 0.64689 | 0.64914 | 0.64891 |
| 2024–2026 | 608 | 0.63809 | 0.63895 | 0.63943 |

So với đối chứng, bản dùng abstract tăng trung bình **0.00214**, còn bản dùng abstract và chủ đề tăng **0.00161**. Cả hai thắng 4/5 cụm nhưng thua ở những cụm khác nhau. Nhánh hai mục tiêu giảm **0.00355** ở 2018–2019. Với **CSV ensemble** ở phép thử trước, mức tăng so với bản abstract gốc giảm từ **+0.00196 / +0.00205** ở mẫu khớp venue và năm xuống **+0.00009 / +0.00011** ở mẫu không khớp tỷ lệ, và còn **−0.00043 / −0.00019** trên fold giữ riêng. Phép kiểm tra năm chỉ chấm nhánh độc lập, nên các điểm này chưa đủ để nâng CSV ensemble thành bản chính. [Script kiểm tra](results/experiments/aligned_specter_ensemble/audit_distillation_year_blocks.py) · [Điểm từng cụm](results/experiments/aligned_specter_ensemble/abstract_distillation/year_block_audit/scores.csv)

### 05/12/2026 — Xác minh hội nghị và track từ kỷ yếu

Trong venue `cav`, DOI có tiền tố hội nghị `10.1109/cavs…` xác định được 42 bài train và 10 bài test thuộc Connected and Automated Vehicles Symposium. Điểm nhãn trung bình của 42 bài train này là 3.05. Mục lục Springer xác định được các bài Computer Aided Verification và một số hội thảo khác nằm cùng venue. Ghép kỷ yếu Springer và KR bằng DOI với kiểm tra tiêu đề, hoặc tiêu đề chuẩn hóa khớp duy nhất trong cùng venue và năm. Tổng cộng xác minh được 972 bài train và 252 bài test. DBLP trả HTTP 202 và chưa cung cấp mục lục đọc được ở lần thử này. [Springer CAV](https://link.springer.com/conference/cav) · [IEEE CAVS](https://ieeexplore.ieee.org/document/9334558/) · [Kho kỷ yếu KR](https://proceedings.kr.org/) · [DBLP CAVS](https://dblp.org/db/conf/cavs/cavs2019.html)

Dùng chuyên mục, hội nghị thực và nhóm số trang làm đặc trưng kernel. Thử thêm hiệu chỉnh gain và xác suất đáng đọc từ phân phối nhãn trong từng hội nghị hoặc track so với venue danh nghĩa. Ước lượng trên tập fit mỗi fold, bỏ DOI trùng bài giữ riêng và co hiệu chỉnh về 0 khi ít dữ liệu. Không sử dụng số thứ tự chương hay bài báo làm điểm ưu tiên.

| Phương án | OOF theo venue, seed 8191 / 15013 | OOF khớp venue và năm | Thắng fold so với 0.66879 |
|---|---:|---:|---:|
| Kernel title đối chứng | 0.61820 / 0.61843 | 0.62414 / 0.62370 | 1/5 và 0/5 |
| Kernel với thông tin kỷ yếu | 0.61637 / 0.61696 | 0.62147 / 0.62095 | 0/5 và 0/5 |
| Chênh lệch kernel ghép upper-tail | 0.62258 / 0.62376 | 0.62939 / 0.62983 | 1/5 và 1/5 |
| Chênh lệch kernel ghép abstract | 0.62586 / 0.62681 | 0.63246 / 0.63287 | 2/5 và 2/5 |
| Hiệu chỉnh hội nghị cho upper-tail | 0.62508 / 0.62597 | 0.63125 / 0.63175 | 1/5 và 2/5 |
| Hiệu chỉnh hội nghị cho abstract | 0.62719 / 0.62815 | 0.63319 / 0.63392 | 3/5 và 4/5 |
| Hiệu chỉnh hội nghị và track cho upper-tail | 0.62437 / 0.62544 | 0.63077 / 0.63134 | 0/5 và 1/5 |
| Hiệu chỉnh hội nghị và track cho abstract | 0.62673 / 0.62770 | 0.63388 / 0.63466 | 2/5 và 4/5 |

Hiệu chỉnh hội nghị cho abstract nhỉnh hơn upper-tail ở mẫu OOF theo venue. Điểm vẫn thấp hơn bản abstract gốc 0.00054 / 0.00072. AUC trên phần xác minh giảm từ 0.74727 xuống 0.71939 khi đưa đặc trưng track vào kernel. Chưa xuất CSV từ hướng này. [Script lấy mục lục](results/experiments/aligned_specter_ensemble/fetch_proceedings.py) · [Script train và chấm](results/experiments/aligned_specter_ensemble/proceedings_ranker.py) · [Bảng điểm](results/experiments/aligned_specter_ensemble/proceedings/paired_comparisons.csv)

### 05/12/2026 — Chẩn đoán khoảng cách đến 0.70

Dùng 500 danh sách OOF theo tỷ lệ venue của test. Khởi đầu từ top 358 của upper-tail. Trên mỗi danh sách, dùng nhãn validation thật để đổi các bài nhãn thấp trong danh sách lấy các bài nhãn cao ngoài danh sách. Chấm hai cách xếp, một theo score hiện có và một theo nhãn thật. Đây là phép đo dư địa giả định, chỉ dùng nhãn train giữ riêng và không tạo submission.

| Số bài được đổi bằng nhãn thật | OOF giữ thứ tự model | OOF xếp theo nhãn thật |
|---:|---:|---:|
| 0 | 0.62559 | 0.64488 |
| 10 | 0.64552 | 0.66549 |
| 20 | 0.66316 | 0.68262 |
| 30 | 0.67925 | 0.69879 |
| 40 | 0.69271 | 0.71210 |
| 60 | 0.71840 | 0.73706 |

Chỉ xếp lại 358 bài hiện tại đạt trung bình 0.64488 ngay cả khi biết nhãn đúng. Với thứ tự hiện tại, 40 lượt đổi tốt nhất vẫn đạt trung bình 0.69271. Con số này tham chiếu các danh sách OOF đã mô phỏng, không quy đổi sang Public hoặc Private. Kết quả định lượng ưu tiên cải thiện khả năng chọn đúng bài. [Script](results/experiments/aligned_specter_ensemble/diagnose_target_score.py) · [Bảng đầy đủ](results/experiments/aligned_specter_ensemble/target_score_diagnostic/target_sensitivity.csv)

### 05/12/2026 — SPECTER2 học so sánh với bài tham chiếu có nhãn

Train bốn lớp cuối SPECTER2 trên RTX 3050, đủ 5 fold, 2 epoch, seed 42, batch hiệu dụng 16. Mỗi bài có ba tham chiếu gần nhất theo embedding title BGE, lấy riêng từ các nhóm nhãn 1, 2–3 và 4–5, cộng ưu tiên nhỏ cho cùng venue. Chỉ lấy bài từ tập fit và loại trùng nhóm tiêu đề hoặc DOI. Ở mỗi epoch, chọn đều một trong bốn input, gồm bản tiêu đề và ba bản kèm từng tham chiếu có nhãn. Mô hình dự đoán cả phân phối năm nhãn lẫn quan hệ thấp hơn, bằng hoặc cao hơn nhãn tham chiếu. Chấm hai đầu vào trên cùng checkpoint. Lấy trung bình ba dự đoán có tham chiếu ở nhánh contextual.

| Phương án | OOF theo venue, seed 8191 / 15013 | OOF khớp venue và năm | Thắng fold so với 0.66879 |
|---|---:|---:|---:|
| Chấm bằng input chỉ có title và metadata | 0.60064 / 0.60139 | 0.60818 / 0.60855 | 0/5 và 0/5 |
| Chấm với ba tham chiếu | 0.59859 / 0.59898 | 0.60763 / 0.60789 | 0/5 và 0/5 |
| Trung bình hai kiểu input | 0.60188 / 0.60246 | 0.61008 / 0.61035 | 0/5 và 0/5 |
| Ghép 20% trung bình vào upper-tail | 0.62521 / 0.62622 | 0.63297 / 0.63372 | 3/5 và 2/5 |
| Ghép chênh lệch do tham chiếu vào upper-tail | 0.62448 / 0.62540 | 0.63207 / 0.63271 | 4/5 và 4/5 |
| Ghép chênh lệch do tham chiếu vào abstract | 0.62682 / 0.62758 | 0.63400 / 0.63453 | 3/5 và 4/5 |

Nhánh có tham chiếu giảm 0.00205–0.00241 OOF theo venue khi chạy độc lập. Ghép chênh lệch vào abstract giảm 0.00091–0.00128 so với chính bản abstract. AUC ở LICS giảm từ 0.69092 xuống 0.68079 khi chấm với tham chiếu. Dừng thử nghiệm sau đủ năm fold và chưa xuất CSV. [Script train](results/experiments/aligned_specter_ensemble/train_reference_pairs.py) · [Script chấm](results/experiments/aligned_specter_ensemble/evaluate_reference_pairs.py) · [Bảng điểm](results/experiments/aligned_specter_ensemble/reference_pairs/paired_comparisons.csv)

### Artifact và cách cập nhật nhật ký

- `aligned_specter_oof_results.zip` là kết quả GPU T4 của 30 lượt train, gồm 15 lượt title và 15 lượt có abstract. Có dự đoán trên 2.494 bài OOF, 596 bài test và test score riêng cho từng fold. Để tái tạo CSV 0.66859, lấy trung bình `raw_gain` theo ID từ `test_fold_raw_title_multiseed.csv`, xếp giảm dần theo gain, xử lý hòa bằng ID dạng chuỗi, gán priority từ 358 xuống 1 cho 358 bài đầu và 0 cho các bài còn lại. Đọc điểm từng fold để tránh sai thứ tự do làm tròn trong CSV trung bình.
- Biến thể [Kaggle TPU](https://www.kaggle.com/code/lancheese1906/co3029-aligned-specter-tpu) đã được tạo nhưng không chạy thành công theo ghi nhận của nhóm. Không có điểm TPU.
- Báo cáo local nằm dưới `results/experiments/aligned_specter_ensemble/`. Các file chính là `summary.csv`, `submission_policy_summary.csv`, `submission_venue_matched_samples.csv`, `abstract_subset_scores.csv`, `abstract_gated_comparison.csv`, `<tên-thử-nghiệm>/summary.csv` và log của [ordinal](https://www.kaggle.com/code/lancheese1906/co3029-specter-ordinal-oof) hay [DeBERTa](https://www.kaggle.com/code/lancheese1906/co3029-deberta-pairwise).
- Khi thử thêm, ghi ngày, model và input, fold/seed/epoch, cách chọn và xếp bài, điểm OOF cùng mốc đối chiếu, Public/Private nếu đã có, tên CSV hoặc notebook và quyết định sau thử nghiệm. Ghi cả lần chạy lỗi, lần điểm giảm và lần chưa nộp. Dùng `chưa ghi nhận` cho điểm chưa có.

### 05/12/2026 — Đối chứng học từ abstract trên Colab T4

Fine-tune bốn lớp cuối của SPECTER2 base trong 3 epoch, batch 16. Mỗi cụm năm giữ riêng có hai lần fit cùng seed và cùng dữ liệu. Nhánh đối chứng dùng loss dự đoán nhãn, nhánh thử cộng loss dự đoán 48 thành phần PCA của embedding abstract với trọng số 0.45. PCA chỉ đọc các bài có abstract trong tập fit. Cả hai model chấm bằng title, venue và năm. Gói đầu vào gồm đúng 2.494 bài có nhãn, với 1.642 embedding abstract đã xác minh. Dùng tỷ lệ chọn đã cố định trên tập train và chấm từng cụm năm, loại bài fit trùng DOI hoặc tiêu đề chuẩn hóa.

Đã hoàn thành 10 lượt fit trên Colab Tesla T4 và tải ZIP kết quả về. Đã đối chiếu hash mã nguồn, hash gói train, ID các cụm năm và chấm lại từ xác suất nhãn.

| Cụm năm giữ riêng | Title đối chứng | Thêm mục tiêu abstract | Δ |
|---|---:|---:|---:|
| 2016–2017 | 0.599708 | 0.599013 | −0.000695 |
| 2018–2019 | 0.609481 | 0.611367 | +0.001886 |
| 2020–2021 | 0.634409 | 0.636588 | +0.002179 |
| 2022–2023 | 0.665330 | 0.663748 | −0.001582 |
| 2024–2026 | 0.640664 | 0.640518 | −0.000146 |

Delta trung bình **+0.00033** và nhánh abstract thắng **2/5** cụm. Kết quả chưa đủ ổn định để chọn cho một lượt nộp mới. [Notebook](notebooks/train_abstract_teacher_year_blocks_colab.ipynb) · [Script train](scripts/train_abstract_teacher_year_blocks.py) · [Script dựng notebook và gói đầu vào](scripts/build_abstract_teacher_colab.py) · [Kết quả Colab](results/experiments/abstract_teacher_year_blocks_colab/paired_deltas.csv)

### 05/12/2026 — Cân trọng số theo loss của nhóm hội nghị và năm

Nhóm các bài trong tập fit theo venue và cụm năm hai năm. Huấn luyện bốn lớp cuối của SPECTER2 trong 3 epoch, batch 16. So hai lượt fit cùng seed và cùng split. Epoch đầu dùng trọng số 1 cho mọi bài. Nhánh thử tính loss trung bình từng nhóm sau mỗi epoch, co ước lượng về loss chung bằng 20 quan sát giả, rồi chuyển chênh lệch loss sang hệ số bằng hàm mũ với hệ số 2. Hệ số đề xuất được giới hạn trong [0.667, 1.5] và trộn đều với hệ số epoch trước. Đối chứng dùng trọng số 1 trong toàn bộ quá trình.

Gói đầu vào có 2.494 bài train và chỉ gồm tiêu đề, metadata phục vụ chia fold, cùng nhãn. Cả hai nhánh giữ riêng cùng năm cụm năm, loại trùng tiêu đề và DOI khỏi tập fit, và dùng cùng tỷ lệ chọn đã cố định. [Notebook](notebooks/train_cohort_weighted_year_blocks_colab.ipynb) · [Script train](scripts/train_abstract_teacher_year_blocks.py)

Notebook đã được nhập lên Colab. Khi cấp runtime, Colab báo **quá nhiều phiên đang hoạt động**, nên đã chạy đủ 10 lượt fit trên RTX 3050 local với cùng mã và gói dữ liệu.

| Cụm năm giữ riêng | Title đối chứng | Cân theo loss nhóm | Δ |
|---|---:|---:|---:|
| 2016–2017 | 0.598223 | 0.595866 | −0.002357 |
| 2018–2019 | 0.608650 | 0.606760 | −0.001889 |
| 2020–2021 | 0.634775 | 0.630068 | −0.004707 |
| 2022–2023 | 0.661747 | 0.663067 | +0.001320 |
| 2024–2026 | 0.642386 | 0.642758 | +0.000371 |

Delta trung bình **−0.00145**, thắng **2/5** cụm. Chọn 60% riêng trong từng venue đủ ít nhất 25 bài ở validation cho thêm 23 phép kiểm tra. Delta trung bình của chúng là **−0.00036**, thắng 11/23. Đã chấm lại từ mã chuẩn trên tất cả dự đoán. Dừng hướng này sau phép đối chứng. [Điểm ghép cặp](results/experiments/cohort_weighted_year_blocks_local/paired_deltas.csv) · [Kiểm tra theo venue](results/experiments/cohort_weighted_year_blocks_local/held_venue_deltas.csv) · [Trọng số đã áp dụng](results/experiments/cohort_weighted_year_blocks_local/cohort_weights.csv)

ZIP của lượt Colab T4 được đối chiếu ngày 07/12. Cùng gói train và năm cụm năm, nhánh cân trọng số giảm trung bình **0.00104**, chỉ thắng **1/5** cụm. Kết quả này củng cố quyết định dừng hướng cân theo loss nhóm. [Kết quả Colab](results/experiments/cohort_weighted_year_blocks_colab/paired_deltas.csv)

### 05/12/2026 — Pha trộn biểu diễn giữa các bài cùng venue

Trong mỗi batch train, tìm bài khác gần nhất cùng venue theo cosine của biểu diễn CLS. Dự đoán thêm từ biểu diễn pha 75% bài gốc và 25% bài lân cận. Loss mới kết hợp 75% loss gốc với 25% loss dự đoán biểu diễn pha, trong đó nhãn của hai bài có trọng số tương ứng 75/25. Bài không có đối tác cùng venue trong batch dùng loss gốc. Khi chấm, đưa từng bài qua SPECTER2 và dùng điểm gain của riêng bài đó.

Đã train 5 nhánh thử trên RTX 3050, 3 epoch mỗi fold. Tái sử dụng 5 checkpoint đối chứng title của thí nghiệm ngay trên, cùng train bundle, split, seed, kiến trúc và cutoff. Các cụm năm giữ riêng và dữ liệu test nằm ngoài bước chọn cặp.

| Cụm năm giữ riêng | Title đối chứng | Pha trộn biểu diễn | Δ |
|---|---:|---:|---:|
| 2016–2017 | 0.598223 | 0.595843 | −0.002380 |
| 2018–2019 | 0.608650 | 0.613113 | +0.004463 |
| 2020–2021 | 0.634775 | 0.631531 | −0.003244 |
| 2022–2023 | 0.661747 | 0.665887 | +0.004139 |
| 2024–2026 | 0.642386 | 0.643464 | +0.001077 |

Delta trung bình **+0.00081**, thắng **3/5** cụm. Trong 23 phép kiểm tra riêng theo venue, delta trung bình **+0.00075**, thắng 14/23. Nhánh thử tăng ở ba cụm và giảm 0.00238–0.00324 ở hai cụm còn lại. Đã kiểm tra lại điểm từ xác suất nhãn và hash của dữ liệu, mã và đối chứng. Mức tăng chưa đủ ổn định để xuất CSV nộp thử. [Script train](scripts/train_title_mixup_year_blocks.py) · [Điểm ghép cặp](results/experiments/title_mixup_year_blocks_local/paired_deltas.csv) · [Kiểm tra theo venue](results/experiments/title_mixup_year_blocks_local/held_venue_deltas.csv)

### 07/12/2026 — So sánh ba hàm loss và chọn ba CSV

Chạy SPECTER2 title + metadata trên RTX 3050 local, cùng năm fold theo nhóm tiêu đề, loại các DOI trùng với phần giữ riêng khỏi tập fit. Cả ba cấu hình dùng seed 42, batch 16, 3 epoch và fine-tune bốn lớp cuối. Đối chứng dùng cross-entropy và BCE cho các ngưỡng nhãn. Ranked Probability Score (RPS) phạt sai số ở các ngưỡng nhãn, với ngưỡng `Label > 1` nặng gấp đôi. Coverage hurdle học riêng `P(Label > 1)` và phân phối nhãn 2–5 có điều kiện. Hai nhánh mới đều có thêm MSE trên gain kỳ vọng.

Mỗi nhánh mới được chấm độc lập và được thử hiệu chỉnh hai mốc sẵn có, upper-tail và compact abstract, bằng chênh lệch so với đối chứng cùng fold. RPS hiệu chỉnh cả chọn bài và thứ tự. Coverage hurdle chỉ hiệu chỉnh chọn bài. Thử thêm bản chỉ nhận hiệu chỉnh khi hai nhánh cùng dấu, cùng một phép tương tự cho nhánh ẩn tên tác giả và nhánh học từ abstract/chủ đề. Mức hiệu chỉnh được cố định trước khi chấm. Mọi bản giữ tỷ lệ 358/596.

Phép so chính dùng 2.494 dòng train và ba phạm vi. Với mỗi seed, lấy 500 mẫu ngẫu nhiên cỡ 400 hoặc 596 dòng và 500 mẫu cân đều năm venue train, gồm cả ICLP. Mỗi danh sách được chia đôi để chấm ghép cặp. Phạm vi thứ ba chấm 20 block validation giữ riêng rồi lấy trung bình trong từng fold. Mỗi bản được xếp theo số phạm vi có delta dương, rồi theo delta trung vị. Phân tích theo giai đoạn năm dùng lại dự đoán OOF từ cùng các fold chia theo tiêu đề. Điểm Public chỉ liên kết với artifact đã nộp. So SHA-256 của thứ tự bài được chọn để phát hiện cả CSV trùng thứ tự dưới tên khác.

| Phương án | OOF ngẫu nhiên | Δ ngẫu nhiên | Δ cân venue | Δ theo fold | Δ theo năm |
|---|---:|---:|---:|---:|---:|
| Upper-tail, Public 0.66879 | 0.65843 | 0 | 0 | 0 | 0 |
| Compact abstract, Public 0.66851 | 0.66091 | +0.00248 | +0.00240 | +0.00138 | +0.00181 |
| Hiệu chỉnh phân phối nhãn theo venue và năm, Public 0.66640 | 0.66013 | +0.00169 | +0.00183 | +0.00051 | +0.00102 |
| **1. Compact abstract + học từ abstract** | **0.66149** | **+0.00306** | **+0.00255** | **+0.00154** | −0.00012 |
| **2. Compact abstract + hiệu chỉnh khi ẩn tác giả** | **0.66096** | **+0.00253** | **+0.00254** | **+0.00108** | +0.00287 |
| **3. Compact abstract + hiệu chỉnh RPS** | **0.66087** | **+0.00244** | **+0.00224** | **+0.00288** | +0.00111 |
| Compact abstract + học từ abstract và chủ đề | 0.66008 | +0.00165 | +0.00192 | +0.00022 | +0.00051 |
| Đồng thuận giữa nhánh ẩn tác giả và học từ abstract/chủ đề | 0.66110 | +0.00267 | +0.00237 | −0.00023 | +0.00141 |
| Compact abstract + đồng thuận giữa RPS và coverage hurdle | 0.66025 | +0.00182 | +0.00133 | +0.00208 | +0.00133 |
| Title 80% + ordinal 20% | 0.65863 | +0.00020 | +0.00083 | +0.00055 | −0.00090 |
| Upper-tail + hiệu chỉnh RPS | 0.65877 | +0.00034 | +0.00001 | +0.00077 | +0.00082 |
| Compact abstract + hiệu chỉnh coverage hurdle | 0.65937 | +0.00094 | +0.00008 | −0.00081 | −0.00091 |
| Upper-tail + hiệu chỉnh coverage hurdle | 0.65587 | −0.00256 | −0.00083 | −0.00330 | −0.00139 |
| Đối chứng loss, SPECTER2 đơn | 0.64304 | −0.01539 | −0.01104 | −0.01652 | −0.01599 |
| RPS, SPECTER2 đơn | 0.64636 | −0.01207 | −0.00904 | −0.01196 | −0.01262 |
| Coverage hurdle, SPECTER2 đơn | 0.64560 | −0.01283 | −0.01346 | −0.01100 | −0.01461 |

Cột Δ dùng upper-tail làm mốc. Mỗi CSV trong ba bản đề xuất có đủ 596 ID, 358 bài được chọn và thứ tự riêng. Ba bản thay tương ứng 11, 10 và 9 bài của mốc upper-tail. Tại lúc xuất file, cả ba có thứ tự khác với 25 lượt Kaggle trong lịch sử nhóm. Nhánh ẩn tác giả đã tạo ngày 05/12 và được đánh giá lại trong cùng phép so. Hai CSV còn lại được xuất ngày 07/12. [Danh sách CSV](submissions/README.md#ba-lượt-thử-đề-xuất-ngày-07122026) · [Bảng OOF đầy đủ](results/experiments/aligned_specter_ensemble/shortlist_20261207/summary.csv) · [Xếp hạng và SHA](results/experiments/aligned_specter_ensemble/shortlist_20261207/decision.json)

Lấy riêng compact abstract 0.66851 làm mốc, bản học từ abstract tăng **0.00058**, **0.00016** và **0.00016** trên ba phép chính. Bản ẩn tác giả tăng **0.00106** ở phân tích theo năm. Bản RPS tăng **0.00150** theo fold, với AUC `Label > 1` của mô hình RPS đơn là **0.80230** so với **0.79589** của đối chứng. Coverage hurdle kém RPS cả về AUC và mức tăng sau ensemble. Bản học từ abstract sau đó đạt **Public 0.67191**, tăng 0.00312 so với upper-tail. [Chẩn đoán xác suất](results/experiments/aligned_specter_ensemble/shortlist_20261207/probability_diagnostics.csv)

Để chạy lại, dùng `--no-adapter --folds 1 2 3 4 5 --seeds 42 --batch 16 --probability-objective <mode>` với `--project` trỏ đến thư mục project của gói aligned OOF. Lưu ở `probability_objectives/<mode>` với ba mode `control`, `ranked_probability`, `coverage_hurdle`. Script chọn CSV đọc năm dự đoán mỗi mode, dự đoán nhánh ẩn tác giả và snapshot đã dùng cho các mục tiêu phụ. [Script train](results/experiments/aligned_specter_ensemble/train_class_distribution.py) · [Script chọn CSV](results/experiments/aligned_specter_ensemble/evaluate_daily_shortlist.py)

### 07/12/2026 — Học nhãn từ abstract và hiệu chỉnh quanh ngưỡng chọn

Mốc đối chiếu của lượt này là CSV **0.67191** đã xác nhận SHA-256. Giữ nguyên gói dữ liệu, tỷ lệ chọn 358/596 và snapshot abstract. Có 1.642/2.494 bài train đủ điều kiện ghép abstract. Mô hình đối chứng học nhãn và biểu diễn abstract 48 chiều bằng SPECTER2/BGE đã đóng băng. Cùng kiến trúc, 24 epoch, batch 96 và hai seed, thử thêm ba mục tiêu phụ. Nhánh thứ nhất học phân phối năm nhãn từ logistic regression chạy trên title và abstract. Nhánh thứ hai học ma trận cosine giữa các abstract cùng batch. Nhánh thứ ba thay giáo viên logistic bằng kernel ridge có regularization. Nhãn mềm của mỗi bài đến từ một lượt fit giữ riêng nhóm tiêu đề và DOI của bài đó. [Script nhãn mềm và cosine](results/experiments/aligned_specter_ensemble/train_privileged_abstract.py) · [Script kernel](results/experiments/aligned_specter_ensemble/distill_kernel_grade_teacher.py)

Mỗi nhánh được train lại theo năm cụm năm giữ riêng. Phép kiểm tra năm chấm từng mô hình học từ abstract chạy độc lập, vì các phần của CSV 0.67191 đã train theo fold tiêu đề. Khi thử ghép vào CSV mốc, dùng chênh lệch dự đoán giữa mỗi nhánh và đối chứng. Thử hiệu chỉnh cả chọn và xếp bài, chỉ hiệu chỉnh chọn bài, cùng các bản ghép với tín hiệu ẩn tác giả và RPS. Một phép thử khác huấn luyện ba quy tắc hiệu chỉnh quanh ngưỡng chọn trên dự đoán ngoài mẫu. Các quy tắc so sánh mô hình chỉ có tín hiệu title với mô hình thêm chênh lệch của kernel và cosine. Mỗi rule đánh giá trên block validation có nhóm title và DOI riêng, rồi áp dụng cho test theo từng fold. [Script hiệu chỉnh](results/experiments/aligned_specter_ensemble/calibrate_cutoff_teacher.py) · [Script chấm bổ sung](results/experiments/aligned_specter_ensemble/evaluate_abstract_followup.py)

| Student chạy độc lập | Δ trung bình ở 5 giai đoạn giữ riêng | Số giai đoạn thắng |
|---|---:|---:|
| Nhãn mềm từ logistic | +0.00288 | 3/5 |
| Ma trận cosine abstract | +0.00089 | 4/5 |
| Nhãn mềm từ kernel ridge | +0.00758 | 5/5 |

Kernel ridge cho log loss trung bình khoảng 1.40 trên nhãn mềm có abstract, so với 2.26 ở logistic. Thêm abstract làm log loss của cả hai giáo viên cao hơn phiên bản chỉ có title. Điểm của student kernel cải thiện qua phép giữ riêng năm, đồng thời giảm khi ghép chênh lệch thẳng vào ensemble 0.67191. [Điểm theo năm của ba nhánh đầu](results/experiments/aligned_specter_ensemble/abstract_followup_20261207/held_year_scores.csv) · [Điểm và log loss của kernel](results/experiments/aligned_specter_ensemble/abstract_followup_20261207/kernel_teacher_scores.csv)

Bảng dưới ghi Δ OOF so với CSV 0.67191. Sáu giá trị là ba phạm vi gồm mẫu ngẫu nhiên, mẫu cân đều venue train và fold giữ riêng, chấm với hai bộ seed lấy mẫu khác nhau. Các lượt này dùng lại cùng dự đoán OOF. Xếp theo số phạm vi có Δ dương và mức tăng nhỏ nhất. Quy tắc xuất thử yêu cầu cả sáu Δ dương, ít nhất 52% mẫu ghép cặp thắng ở hai phạm vi lấy mẫu và thứ tự khác các file đã nộp.

| Phương án ghép vào 0.67191 | Δ trung bình | Δ thấp nhất | Số Δ dương | Bài thay trong 358 |
|---|---:|---:|---:|---:|
| **Hiệu chỉnh gain quanh ngưỡng, giữ hàm xếp bài** | **+0.00065** | **+0.00033** | **6/6** | **2** |
| Hiệu chỉnh gain quanh ngưỡng và xếp bài | +0.00080 | +0.00026 | 6/6 | 2 |
| Hiệu chỉnh khi ẩn tên tác giả | +0.00048 | +0.00020 | 6/6 | 0 |
| Hiệu chỉnh xác suất `Label > 1` quanh ngưỡng | +0.00053 | −0.00002 | 5/6 | 3 |
| Chỉ ghép khi kernel và cosine cùng dấu | +0.00072 | −0.00029 | 4/6 | 4 |
| Chỉ ghép khi ẩn tên tác giả và RPS cùng dấu | +0.00002 | −0.00035 | 4/6 | 0 |
| Cosine, chỉ chọn bài | −0.00018 | −0.00054 | 2/6 | 0, trùng thứ tự |
| RPS | −0.00044 | −0.00060 | 0/6 | 2 |
| Cosine, chọn và xếp bài | −0.00018 | −0.00061 | 2/6 | 0 |
| Kernel ridge, chỉ chọn bài | −0.00063 | −0.00235 | 2/6 | 15 |
| Kernel ridge, chọn và xếp bài | −0.00078 | −0.00284 | 2/6 | 15 |
| Logistic, chỉ chọn bài | −0.00156 | −0.00328 | 2/6 | 10 |
| Logistic, chọn và xếp bài | −0.00166 | −0.00341 | 2/6 | 10 |

Bản hiệu chỉnh gain chỉ đổi 2 bài được chọn và 8 giá trị priority so với CSV 0.67191. Tăng **0.00123 / 0.00124** khi chấm theo fold và giảm **0.00045 / 0.00052** khi phân tích cùng OOF theo giai đoạn năm. Bản ẩn tác giả tăng **0.00049 / 0.00043** theo giai đoạn năm, giữ toàn bộ 358 bài và xếp lại 230 vị trí priority. Hai file khác thứ tự của 26 lượt Kaggle đã đối chiếu. Bản hiệu chỉnh gain là thử nghiệm ưu tiên, còn CSV 0.67191 vẫn là mốc có điểm Kaggle cao nhất đã xác nhận. [CSV hiệu chỉnh gain](submissions/candidates/aligned_specter_abstract_teacher_plus_calibrated_gain_top358_trial.csv) · [CSV ẩn tác giả](submissions/candidates/aligned_specter_abstract_teacher_plus_author_top358_trial.csv) · [Điểm OOF theo phạm vi](results/experiments/aligned_specter_ensemble/abstract_followup_20261207/summary.csv) · [Quyết định xuất file](results/experiments/aligned_specter_ensemble/abstract_followup_20261207/decision.json)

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
