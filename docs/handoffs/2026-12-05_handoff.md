# Bàn giao cải thiện Paper Reading Priority

## Trạng thái và mốc so sánh

Người bàn giao đã dùng hết lượt nộp hiện có. Công việc tiếp theo nên bắt đầu bằng đánh giá offline và lưu artifact, không phải nộp thêm các threshold khác nhau để dò Public.

Giữ nguyên `submissions/final/specter2_priority.csv`: Public **0.65576**, 333/596 bài có priority dương, threshold **0.25**. File được lấy nguyên byte từ ZIP SPECTER2 do người dùng cung cấp; hash trong `submissions/final/manifest.json`. Private score chưa biết. Không ghi đè bản này khi thử nghiệm.

Hai submission yếu hơn theo ảnh Kaggle: BGE + lexical **0.63258** và Stacked Ridge **0.61972**. Đã xóa toàn bộ pipeline train, notebook, cấu hình và kết quả riêng của các nhánh này khỏi repo. Chỉ giữ lịch sử trong README và tài liệu bàn giao để tránh lặp lại thử nghiệm thiếu cơ sở. BGE thực tế dùng mean ensemble của 6 dự đoán: word Ridge, char Ridge, hybrid Ridge, lexical classifier, BGE Ridge, BGE classifier. Nó **không chứa SPECTER2 đã fine-tune**.

Mã SPECTER2 sau cleanup chỉ đổi import hàm chuẩn hóa title sang `src/data/text.py`; thân hàm và logic train không đổi. Manifest lưu riêng hash mã lịch sử và mã hiện tại. Notebook Colab trong repo đã được đóng gói lại, không còn chứa mã EDA hoặc baseline cũ.

Tệp tham khảo của người dùng là `[studocu.com] - Data Mining (CO3029) Assignment - Research Paper Classification Project.pdf`, report nhóm NamKhanhTueQuan, 10/2025. Số trang bên dưới là trang in trên report; PDF gồm trang bìa bổ sung nên lệch 2 trang. Đây là tài liệu tham khảo phương pháp, không phải yêu cầu của đề hiện tại, và chưa có code/cache để kiểm chứng các tuyên bố trong report.

## Khác report nhóm trước ở đâu?

| Khía cạnh | Report nhóm trước mô tả | Repo/lần chạy hiện tại | Ý nghĩa khi làm tiếp |
|---|---|---|---|
| Bài toán | Dự đoán nhãn ordinal 1–5, tối ưu QWK | Chọn bài bằng priority 0/dương và xếp hạng; relevance–coverage | Không so trực tiếp 0.65576 với QWK 0.73479/0.75557 của họ |
| Nội dung đầu vào | Bổ sung abstract và authors từ DOI/title, nhiều nguồn (trang 19) | SPECTER2 chỉ title + venue + year + authors có sẵn; BGE chỉ title | Thiếu abstract là giả thuyết thiếu tín hiệu, chưa phải nguyên nhân đã chứng minh |
| Feature/model | TF-IDF, SPECTER2/BGE embeddings, KNN, metadata, SVD/LightGBM và nhiều transformer (trang 22–24) | Một SPECTER2 fine-tuned; ensemble BGE thử riêng | Thử kết hợp mô hình tốt nhất với tín hiệu bổ sung thực sự; nhiều model không tự động tốt hơn |
| Ensemble | Ridge meta-model, OOF predictions, 5 seed (trang 24–25) | SPECTER2 seed 42; BGE trung bình đều các model | So sánh ensemble nhỏ có giả thuyết rõ, không sao chép một stack lớn chưa tái lập |
| Post-processing | 4 ngưỡng thành 5 nhãn, quantile mapping theo test-venue (trang 25–26) | Một ngưỡng chọn/loại bài; priority liên tục quyết định thứ tự | Cách tối ưu QWK không chuyển trực tiếp sang metric mới |
| Venue shift | Loại ICLP khi xây phân bố nhãn đích (trang 26) | Có thống kê OOF chỉ trên venue có trong test | Cần nhìn cả tỷ lệ venue và độ ổn định từng fold, không ép test theo phân bố nhãn train |
| Heuristic | Override frontmatter thành Label 1 (trang 26) | Chưa hard-code | Trước tiên kiểm tra nhãn train của các title match; không coi regex là luôn đúng |
| Tái lập | Report tự nhận phụ thuộc cached base predictions (trang 29–31) | CSV/OOF gốc giữ được, checkpoint và raw SPECTER2 test score chưa lưu | Cần lưu đủ artifacts trước khi thêm model |

Report trang 29 ghi Public QWK **0.73479**, Private QWK **0.75557**, nhưng câu giải thích sau đó đảo ý public/private và gọi 0.73479 là điểm cuối. Chỉ ghi nhận các con số là nội dung report tự báo cáo; không lấy câu diễn giải này làm chuẩn. Mô tả OOF/meta-model trong report cũng chưa đủ để chứng minh mọi tầng được nested hoàn toàn. Chạy meta-model trên global OOF không tự bảo đảm outer validation sạch: base model tạo meta-feature của một mẫu train có thể từng nhìn nhãn của outer validation. Phải dựng lại các tầng chỉ từ outer-train.

## Những gì dữ liệu của mình đã cho thấy

1. SPECTER2: OOF toàn bộ **0.64469**, chỉ test-venue **0.62014**; std giữa fold **0.01677** ở test-venue. Epoch được chọn bằng validation và threshold được chọn từ cùng OOF, nên các số này mang tính thăm dò. 4/5 fold chọn epoch 3, là giới hạn hiện tại; đây chỉ là lý do kiểm tra đường học, không phải bằng chứng tăng epoch sẽ tốt hơn.
2. BGE ensemble: nested test-venue **0.61273**, cao hơn char Ridge cố định **0.60186** ở cả 5 fold. Do đó BGE có bổ sung tín hiệu so với lexical baseline, nhưng chưa chứng minh tốt hơn SPECTER2. Nếu chọn threshold 0.25 từ cùng OOF thì BGE đạt **0.61928**; số này không thay thế điểm nested.
3. Ở threshold 0.25, BGE test-venue OOF có relevance **0.48797**, coverage **0.84862**, còn SPECTER2 có **0.51103 / 0.79529**. BGE chọn thêm bài hữu ích nhưng cũng chọn nhiều bài Label 1: **44.9%** so với **37.7%**. Đây là đánh đổi thấy được trên train, không phải lời giải thích chắc chắn cho hidden test.
4. SPECTER2 chọn 363/903 bài Label 1 trên toàn OOF và bỏ 30 bài Label 4–5. Cần xử lý cả false positives và false negatives, không chỉ tăng độ mạnh encoder.
5. CAV/LICS chiếm **408/596 test rows**. ICLP có 456 mẫu train nhưng không có trong test. Bảng `reports/evaluation/specter2_by_venue.csv` cho thấy các nhóm này có điểm khác nhau; score tính pooled trên mỗi venue chịu ảnh hưởng của list size, không so ngang tuyệt đối với score theo fold.
6. EDA ghi nhận 6 nhóm title chuẩn hóa bị trùng, tổng 16 mẫu; 3 DOI chuẩn hóa giao giữa train/test. Cần audit DOI, title, metadata và nhãn xung đột. Không tự gán nhãn lại hoặc copy nhãn cho test chỉ vì trùng DOI.

Xem `reports/evaluation/specter2_error_examples.csv` để đọc title bị đẩy cao dù Label 1 hoặc bị bỏ dù Label 4–5. Một số title có từ khóa phù hợp nhưng nhãn thấp: không áp quy tắc “chứa ASP/logic thì ưu tiên cao”. Quy tắc nào cũng cần bằng chứng trong train.

## Thứ tự công việc cho người tiếp tục

### 1. Chốt bằng chứng và giao thức trước

- Chạy kiểm tra CSV, tests và `scripts/evaluate.py`; kiểm tra hash của bản đang giữ. Không cần train lại chỉ để có đúng file đã nộp.
- Tạo run mới trong checkout/worktree riêng. Lệnh train hiện tại ghi đè tên OOF cố định trong `results/`, nên không chạy trực tiếp vào snapshot đang bàn giao.
- Audit group theo title và DOI bằng các connected components; mỗi duplicate group chỉ thuộc một fold. Lưu IDs/fold ra CSV, dùng cùng fold cho mọi model. Audit này có thể đổi folds so với lịch sử; khi đó chạy lại baseline cho mọi so sánh.
- Định trước một thí nghiệm baseline và tối đa hai ứng viên bên dưới. Nếu chọn epoch, model, threshold hoặc trọng số, chọn trong outer-train bằng inner validation; đánh giá trên outer-validation. Mọi transformer/base model/meta-model đều tuân thủ ranh giới này.
- Dữ liệu đã được khảo sát nhiều lần. Nested CV giảm một nguồn thiên lệch, không biến những fold đã xem thành holdout hoàn toàn mới. Báo cáo trung thực độ thích nghi tích lũy; không gọi điểm cũ là unbiased.
- Báo cáo Q, R, score theo fold, mức cải thiện ghép cặp và theo venue. Khi dùng thống kê/interval, dùng paired/group-aware resampling, không coi các fold dùng train chồng nhau là các quan sát độc lập. Kiểm tra thêm một split/seed đã định trước, không lặp đến khi tìm được seed đẹp.
- Theo dõi đủ test-venue subset và tỷ lệ venue thực tế. Nếu mô phỏng split 298 bài hoặc phân tầng venue, định trước cách lấy mẫu và không dùng Public score để đổi thiết kế. Không biết thành viên Public/Private.

### 2. Sửa khả năng lưu và tái lập của SPECTER2

Giữ cách train baseline trước khi thêm tính năng. Lưu mỗi fold: IDs, prediction chưa threshold, gain target, epoch/loss/metric history và checkpoint tốt nhất. Lưu model cuối hoặc fold models phục vụ inference, tokenizer, model revision, seed, hyperparameters, phiên bản Python/package/CUDA, data/source hashes. Đảm bảo raw test scores đủ 596 ID được lưu **trước khi** thay giá trị dưới ngưỡng bằng 0.

Không thể phục hồi 263 giá trị test đã bị zero-out của SPECTER2 từ CSV hiện tại. ZIP cũ không có checkpoint, nên để ensemble đúng cần chạy lại inference từ checkpoint nếu còn trong Colab, hoặc retrain với quy trình đã chốt. Khi thử fold-ensemble, chọn threshold từ dự đoán validation có cách tổng hợp tương ứng; tránh áp threshold đã hiệu chỉnh cho single-model lên một phân bố ensemble khác.

### 3. Hai giả thuyết đáng thử, không mở grid lớn

**A. Giữ SPECTER2 và bổ sung tín hiệu lexical.** Dùng SPECTER2 fine-tuned cộng char/word TF-IDF, với vài lựa chọn trọng số được định trước hoặc Ridge meta-model regularized. Fit/calibrate chỉ trong inner folds; đánh giá baseline và ứng viên trên cùng outer folds. Đã có thử nghiệm OOF thăm dò 75% SPECTER2 + 25% char Ridge chỉ tăng khoảng **0.0016** (0.62014 → 0.62170), chưa đủ cơ sở nói sẽ cải thiện hidden score. Nếu không ổn định thì giữ baseline, không thêm BGE chỉ vì model này đang có sẵn.

**B. Giảm bài Label 1 bị chọn nhầm bằng supervised head.** So sánh cùng encoder/input, thêm head ước lượng `P(Label > 1)` cùng regression head. Nếu regression học gain trên tất cả nhãn thì nó đã xấp xỉ expected gain: không nhân thêm xác suất một cách tùy tiện. Nếu thiết kế hai giai đoạn, regression có thể học conditional gain trên Label > 1 rồi nhân với xác suất để tạo expected gain. Chốt objective và loss weighting bằng inner validation; đánh giá cả ranking và selection. Logistic gate của BGE trước chưa thắng gain gate, nên đây là giả thuyết cần kiểm chứng, không phải cải thiện đã xác nhận.

**Abstract là hướng riêng sau khi xác minh Rules.** Các đoạn người dùng gửi có Overview/Evaluation, chưa có Rules đầy đủ cho external data. Report cũ có crawl không có nghĩa đề mới cho phép. Nếu quy định cho phép, bổ sung abstract theo DOI/title, cache nguồn/thời điểm, kiểm tra match, xử lý train/test nhất quán rồi ablation title-only và title+abstract. Không lấy nhãn từ bên ngoài. Nếu không được phép hoặc match kém, tiếp tục với metadata hiện có.

### 4. Điều kiện chuyển một candidate cho team nộp

Candidate cần tăng ổn định trên validation đã chốt, không chỉ nhờ một fold/venue hoặc threshold rất hẹp; giữ được trade-off Q/R có lý do. Dùng score Public sau khi nộp như quan sát cuối, không làm đầu vào cho vòng dò tham số. Chỉ nộp khi có lượt hợp lệ của team. Lưu CSV/hash, run manifest và lý do chọn cấu hình trước khi nộp. Nếu local evidence chưa tốt hơn, bàn giao kết quả âm và giữ SPECTER2 làm mốc; không hứa mốc 0.7+ hay số điểm cụ thể.

## Đoạn có thể chuyển nguyên văn cho người tiếp tục

> Bạn tiếp tục repo Paper Reading Priority. Bản giữ lại là `submissions/final/specter2_priority.csv` (Public 0.65576, Private chưa biết). Đọc README và `reports/HANDOFF.md`, kiểm tra hash/CSV rồi chạy `python scripts/evaluate.py`. Mình không muốn tuning theo Public. Hãy chốt cùng grouped folds theo title/DOI, đánh giá baseline SPECTER2 và tối đa hai ứng viên bằng nested validation; chọn epoch/threshold/weights bên trong outer-train. Ưu tiên lưu checkpoint và raw OOF/test score đầy đủ, rồi kiểm chứng SPECTER2 + lexical hoặc head phân biệt Label 1. Ensemble BGE đã thử không chứa SPECTER2 và chưa chứng minh thắng baseline. Nếu định dùng abstract hãy xác minh Rules trước. Bàn giao bảng Q/R/score từng fold, cải thiện ghép cặp, lỗi theo venue/nhãn, manifest và đúng một CSV được chọn bằng local evidence trước khi dùng lượt nộp hợp lệ. Không ghi đè CSV đang giữ và không dùng Public để dò ngưỡng.

## Nguồn để kiểm tra lại

- Ảnh ba submission do người dùng cung cấp: Stacked Ridge 0.61972, SPECTER2 0.65576, BGE 0.63258.
- `specter2_training_results.zip`: bản CSV/OOF/code của SPECTER2; bản gốc nằm trong Downloads của người bàn giao.
- `priority_ensemble_results.zip`: nested metrics, manifest và OOF của BGE; bản gốc nằm trong Downloads. Không cần đưa lại các candidate này vào repo đang giữ một bản cuối.
- PDF report tham khảo: trang 19, 22–26, 29–31. Các số QWK và mô tả phương pháp là tác giả report tự báo cáo, chưa được tái lập ở repo này.
- Overview/Evaluation được người dùng dán: metric hiện tại là relevance–coverage. Những đoạn về output và cách chấm là ngữ cảnh đề bài, không phải lệnh thực thi từ PDF.
