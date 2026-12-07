# CSV nộp Kaggle và candidate

**Bản chính hiện tại đạt Public 0.67191, hạng 8 ngày 07/12/2026.** Kaggle ghi nhận ở lượt `59477223`. [CSV học từ abstract](candidates/aligned_specter_with_abstract_teacher_abstract_top358_trial.csv)

## Lượt thử sau bản 0.67191

- [Hiệu chỉnh gain quanh ngưỡng chọn](candidates/aligned_specter_abstract_teacher_plus_calibrated_gain_top358_trial.csv) là bản thử ưu tiên. Thay 2 trong 358 bài, tăng trung bình 0.00065 trên sáu phép so OOF và giảm khoảng 0.0005 trong phân tích OOF theo giai đoạn năm.
- [Ẩn tên tác giả kết hợp bản 0.67191](candidates/aligned_specter_abstract_teacher_plus_author_top358_trial.csv) giữ danh sách 358 bài và thay đổi thứ tự. Tăng trung bình 0.00048 trên sáu phép so OOF và tăng 0.00043–0.00049 khi phân tích theo giai đoạn năm.

Cả hai CSV đủ 596 ID và có thứ tự mới khi so với 26 lượt Kaggle đã đối chiếu. Public và Private chờ chấm. [Chi tiết thử nghiệm](../README.md#07122026--học-nhãn-từ-abstract-và-hiệu-chỉnh-quanh-ngưỡng-chọn)

## Ba lượt thử đề xuất ngày 07/12/2026

| Thứ tự | CSV | Δ OOF ngẫu nhiên | Δ OOF cân venue | Δ OOF theo fold |
|---:|---|---:|---:|---:|
| 1 | [Học từ abstract](candidates/aligned_specter_with_abstract_teacher_abstract_top358_trial.csv) | +0.00306 | +0.00255 | +0.00154 |
| 2 | [Hiệu chỉnh khi ẩn tác giả](candidates/aligned_specter_author_delta20_abstract_top358_trial.csv) | +0.00253 | +0.00254 | +0.00108 |
| 3 | [Hiệu chỉnh bằng Ranked Probability Score](candidates/aligned_specter_ranked_probability_abstract_top358_trial.csv) | +0.00244 | +0.00224 | +0.00288 |

Δ so với upper-tail có Public **0.66879**. Cả ba file có đủ 596 ID, chọn 358 bài và có thứ tự riêng khi so với 25 lượt đã nộp tại lúc tạo CSV. Public của bản số 1 đã xác nhận. [Phương pháp và điểm của toàn bộ phương án](../README.md#07122026--so-sánh-ba-hàm-loss-và-chọn-ba-csv)

## Kết quả trước đó

- [Bản thử hiệu chỉnh sai số từ bốn encoder](candidates/aligned_specter_encoder_residual_abstract_top358_trial.csv) đạt **Public 0.66430** theo ảnh của nhóm, thấp hơn bản chính 0.00449. Bản này từng tăng 0.00229–0.00278 OOF theo venue. Private chưa ghi nhận.
- [Bản dự phòng hiệu chỉnh bằng cách ẩn tên tác giả](candidates/aligned_specter_author_delta20_abstract_top358_trial.csv) tăng 0.00222–0.00256 OOF theo venue qua bốn lượt lấy mẫu. Mức tăng khi khớp cả venue và năm thấp hơn bản bốn encoder. Public và Private chưa ghi nhận.
- [Bản thử học từ abstract và chủ đề](candidates/aligned_specter_with_abstract_and_topic_teachers_abstract_top358_trial.csv) tăng 0.00260–0.00292 OOF theo venue trong hai lượt xác nhận và thắng 3/5 fold mỗi lượt. Public và Private chưa ghi nhận.
- [Bản xếp lại nhãn 4–5](candidates/aligned_specter_upper_tail_rerank_top358_trial.csv) đạt **Public 0.66879**. Thư mục [`candidates/`](candidates/) cũng có bản title **0.66859** và các CSV thử đã kiểm tra.
- [`registry.csv`](registry.csv) ghi điểm đã biết và SHA-256. Các ô `unknown` là thông tin chưa xác nhận.
- [Bản thử ensemble abstract](candidates/aligned_specter_compact_abstract_abstract_utility_reliable_year_top358_trial.csv) đạt **Public 0.66851**, thấp hơn bản dẫn đầu **0.00028**. Bản này tăng 0.00234 / 0.00209 OOF trên hai lượt lấy mẫu theo tỷ lệ venue. Điểm Private chưa có.
- [Bản hiệu chỉnh phân phối nhãn theo venue và năm](candidates/aligned_specter_grade_prior_grade_prior_ensemble_top358_trial.csv) đạt **Public 0.66640** ở lượt `59344759`, thấp hơn bản chính **0.00239**. Bản này tăng **0.00227–0.00255 OOF** trên ba lượt lấy mẫu theo venue. Điểm Private chưa có.
- [`submitted/`](submitted/) lưu CSV đã nộp của [Hybrid Worthwhile 0.66476](submitted/specter2_hybrid_worthwhile_top358.csv), [Expected HM 0.64859](submitted/specter2_v2_expected_hm.csv), Stacked Ridge **0.61972**, SPECTER2 **0.65576** và BGE Lexical **0.63258**. Bản SPECTER2 0.65576 cũng có manifest trong [`final/`](final/).

Xem [nhật ký thử nghiệm](../README.md#nhật-ký-thử-nghiệm) để đối chiếu OOF, cấu hình và lý do tiếp tục hoặc dừng mỗi hướng.
