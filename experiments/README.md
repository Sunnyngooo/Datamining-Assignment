# Thử nghiệm đã loại

Mỗi chủ đề một thư mục. Số Public lấy từ `submissions/registry.csv` và `docs/experiment_log.md`. Ô không có số ghi "xem nhật ký".

| Chủ đề | Đã thử | Kết quả chính | Vì sao loại | File |
|---|---|---|---|---|
| `lexical_and_stacking` | TF-IDF, BGE + lexical, stacked ridge, meta-stack hai đầu, kNN-gain, blend SPECTER2 với TF-IDF/kNN, cutoff thích nghi | Public stacked ridge 0.61972; BGE lexical 0.63258; blend kNN 0.65660; blend TF-IDF 0.65636; meta-stack 0.65798 | Thấp hơn SPECTER2 title đã đồng bộ fold | `notebooks/`, `scripts/` |
| `specter2_first_runs` | SPECTER2 v1, bản cleaned + abstract, ensemble seed cũ, chuẩn bị abstract và fold cũ, ensemble abstract v3 | Public v1 0.65576; cleaned 0.65862; ensemble seed λ=0.25 chọn 380 bài 0.65502; abstract nhiều seed trước khi đồng bộ fold 0.65662 | Fold chưa khớp BGE; thấp hơn bản aligned | `notebooks/`, `scripts/`, `results/` |
| `specter2_aligned` | Fold đồng bộ, ensemble title, xếp lại nhãn 4–5, hybrid, ordinal, coverage, venue-year, DeBERTa, SciNCL, Qwen, gói input GPU | Public title aligned 0.66859; upper-tail rerank 0.66879; abstract compact 0.66851; hybrid worthwhile 0.66476. Các nhánh loss/encoder khác: xem nhật ký | Không vượt tiêu chí OOF đã chốt so với bản đang giữ, hoặc Public không lặp lại mức tăng OOF | `notebooks/core`, `notebooks/losses_and_calibration`, `notebooks/other_encoders`, `scripts/`, `results/` |
| `audits_h1_h2_h3` | Audit A1–A5, hiệu chỉnh kỷ yếu H1, embedding Qwen đông lạnh H2, bibliographic coupling OpenAlex H3 | H1 đã nộp Public 0.66242 (`specter2_hybrid_h1_ww_top358.csv`, file không còn trong repo). H2/H3: xem nhật ký | Không giữ làm đường chạy chính | `scripts/` |
