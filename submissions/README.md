# CSV nộp Kaggle và candidate

- [Bản xếp lại nhãn 4–5](candidates/aligned_specter_upper_tail_rerank_top358_trial.csv) là bản chính hiện tại, đạt **Public 0.66879**. Thư mục [`candidates/`](candidates/) cũng có bản title **0.66859** và các CSV thử đã kiểm tra.
- [`registry.csv`](registry.csv) ghi điểm đã biết và SHA-256. Các ô `unknown` là thông tin chưa xác nhận.
- [Bản thử ensemble abstract](candidates/aligned_specter_compact_abstract_abstract_utility_reliable_year_top358_trial.csv) đạt **Public 0.66851**, thấp hơn bản dẫn đầu **0.00028**. Bản này tăng 0.00234 / 0.00209 OOF trên hai lượt lấy mẫu theo tỷ lệ venue. Điểm Private chưa có.
- [Bản hiệu chỉnh phân phối nhãn theo venue và năm](candidates/aligned_specter_grade_prior_grade_prior_ensemble_top358_trial.csv) đạt **Public 0.66640** ở lượt `59344759`, thấp hơn bản chính **0.00239**. Bản này tăng **0.00227–0.00255 OOF** trên ba lượt lấy mẫu theo venue. Điểm Private chưa có.
- [`submitted/`](submitted/) lưu CSV đã nộp của [Hybrid Worthwhile 0.66476](submitted/specter2_hybrid_worthwhile_top358.csv), [Expected HM 0.64859](submitted/specter2_v2_expected_hm.csv), Stacked Ridge **0.61972**, SPECTER2 **0.65576** và BGE Lexical **0.63258**. Bản SPECTER2 0.65576 cũng có manifest trong [`final/`](final/).

Xem [nhật ký thử nghiệm](../README.md#nhật-ký-thử-nghiệm) để đối chiếu OOF, cấu hình và lý do tiếp tục hoặc dừng mỗi hướng.
