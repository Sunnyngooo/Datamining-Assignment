# CSV nộp Kaggle và candidate

- [`candidates/`](candidates/) giữ các CSV đã kiểm tra, gồm bản xếp lại **Public 0.66879**, bản title **0.66859** và các bản thử chưa có điểm được xác nhận.
- [`registry.csv`](registry.csv) ghi điểm đã biết và SHA-256. Các ô `unknown` là thông tin chưa xác nhận.
- [Bản thử ensemble abstract](candidates/aligned_specter_compact_abstract_abstract_utility_reliable_year_top358_trial.csv) đạt **Public 0.66851**, thấp hơn bản dẫn đầu **0.00028**. Bản này tăng 0.00234 / 0.00209 OOF trên hai lượt lấy mẫu theo tỷ lệ venue. Điểm Private chưa có.
- [`submitted/`](submitted/) lưu ba lần nộp lịch sử: Stacked Ridge **0.61972**, SPECTER2 **0.65576**, BGE Lexical **0.63258**. Bản SPECTER2 0.65576 cũng được lưu cùng manifest trong [`final/`](final/).

Xem [nhật ký thử nghiệm](../README.md#nhật-ký-thử-nghiệm) để đối chiếu OOF, cấu hình và lý do tiếp tục hoặc dừng mỗi hướng.
