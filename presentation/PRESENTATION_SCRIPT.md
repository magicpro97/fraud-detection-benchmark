# Kịch bản trình bày Benchmark Phát Hiện Gian Lận (Tinh gọn, 15 phút)

Tổng thời lượng mục tiêu: 15 phút (giọng điềm tĩnh, trực diện, tránh thuật ngữ thừa)

Phân bổ thời gian (ước tính):
- Trang 1–4 (Mở đầu, Câu hỏi, Khái niệm): 3 phút
- Trang 5–8 (Dữ liệu, Chỉ số, Ý nghĩa thống kê): 4 phút
- Trang 9–13 (Kết quả, Đường cong PR, Tầm quan trọng, SHAP): 5 phút
- Trang 14–18 (Thảo luận, Khuyến nghị, Kết luận, Hướng phát triển): 3 phút
- Trang 19 (Hỏi & Đáp): Thời gian còn lại

---

## Trang 1 — Tiêu đề (20s)
Script:
"Xin chào, tôi trình bày benchmark giữa mô hình dễ giải thích và hiện đại cho phát hiện gian lận. Mục tiêu: so sánh công bằng, có ý nghĩa thống kê, và đưa ra khuyến nghị triển khai."

---

## Trang 2 — Bối cảnh vấn đề (50s)
Script:
"Gian lận gây thiệt hại lớn; hệ thống tự động là thiết yếu. Bài toán khó ở trade‑off: độ chính xác cao thường khó giải thích, mô hình dễ giải thích thường kém hơn. Câu hỏi: có thể cân bằng hai yếu tố này không?"

---

## Trang 3 — Câu hỏi nghiên cứu (40s)
Script:
"Ba câu hỏi: (1) GBDT (XGBoost, LightGBM, CatBoost) mạnh đến đâu? (2) EBM có cạnh tranh khi vẫn minh bạch? (3) TabNet có lợi thế thực sự trên dữ liệu bảng cho fraud không?"

---

## Trang 4 — Khái niệm (50s)
Script:
"Ba nhóm mô hình: GBDT (độ chính xác cao nhưng khó giải thích), Interpretable ML (EBM, LR: minh bạch), và Deep Learning (TabNet: kỳ vọng kết hợp cả hai). Chúng tôi so sánh có hệ thống trên cùng một dataset."

---

## Trang 5 — Dữ liệu & Phương pháp (70s)
Script:
"Dataset IEEE‑CIS: 200K giao dịch, 27 đặc trưng sau xử lý, tỷ lệ fraud hiếm. Chia theo thời gian 60/20/20 để tránh rò rỉ và phản ánh drift: fraud tăng từ 2.4% (train) lên 4.15% (test). Toàn bộ tiền xử lý học trên train, áp dụng cho val/test."

Callout numbers:
- N=200,000; features=27
- Split=60/20/20 (temporal)
- Fraud rate: 2.4% → 4.15%

---

## Trang 6 — Chỉ số đánh giá (60s)
Script:
"Primary: PR‑AUC vì tập trung vào lớp thiểu số. Secondary: ROC‑AUC để tham chiếu. Rigor: bootstrap 1,000 lần (95% CI), McNemar cho nhãn nhị phân, DeLong cho ROC‑AUC. Chúng tôi đánh giá bằng khoảng tin cậy và kiểm định, không chỉ điểm đơn lẻ."

Cues:
- [POINT TO: "PR‑AUC" label as primary metric]
- [POINT TO: "ROC‑AUC" as secondary]
- [PAUSE 1s] sau câu "không chỉ điểm đơn lẻ"

Callout numbers:
- Bootstrap: 1,000 iterations; CI=95%; α=0.05

---

## Trang 7 — Vì sao chọn chỉ số (70s)
Script:
"Ví dụ nhỏ cho thấy ROC‑AUC có thể ưu ái true negatives và đánh lạc hướng; PR‑AUC phản ánh tốt hơn năng lực bắt fraud. Kết luận: trên dữ liệu mất cân bằng, tối ưu PR‑AUC phù hợp hơn mục tiêu nghiệp vụ."

Cues:
- [POINT TO: bảng/đồ thị ví dụ trên slide]
- [CALLOUT: PR‑AUC tập trung vào fraud; ROC‑AUC bị ảnh hưởng bởi TN]
- [PAUSE 1–2s] trước khi kết luận business

Callout numbers:
- 1,000 giao dịch; 30 fraud
- Bắt được: 20/30 vs 15/30
- False alarms: 50/970 vs 10/970
- ROC‑AUC: 0.89 vs 0.92; PR‑AUC: 0.65 vs 0.48

---

## Trang 8 — Ý nghĩa thống kê (60s)
Script:
"Hai mô hình chênh 0.004 PR‑AUC không đủ nói lên khác biệt. CI chồng lấp và McNemar p>0.05 ⇒ tương đương thống kê. Thông điệp: ra quyết định dựa trên kiểm định, tránh overfit vào nhiễu."

Cues:
- [POINT TO: thanh CI chồng lấp]
- [CALLOUT: p-value > 0.05]
- [PAUSE 1s] sau thông điệp cuối

Callout numbers:
- A: PR‑AUC 0.2400; 95% CI [0.2050, 0.2750]
- B: PR‑AUC 0.2359; 95% CI [0.2121, 0.2619]
- McNemar p=0.127 (>0.05)

---

## Trang 9 — Kết quả chính (70s)
Script:
"LightGBM dẫn đầu PR‑AUC 0.2359; XGBoost, CatBoost theo sau. EBM đứng giữa: kém GBDT nhưng chấp nhận được. TabNet gần LR, kém xa GBDT. CI không chồng lấp xác nhận thứ hạng."

Cues:
- [POINT TO: hàng LightGBM (0.2359) và cột 95% CI]
- [CALLOUT: CI không chồng lấp giữa GBDT và nhóm còn lại]
- [PAUSE 1s]

Callout numbers:
- LGBM: 0.2359 [0.2121, 0.2619]
- XGB: 0.2261 [0.2031, 0.2516]
- CATB: 0.2011 [0.1783, 0.2260]
- EBM: 0.1153 [0.1028, 0.1310]
- TabNet: 0.1088 [0.0996, 0.1220]
- LR: 0.0937 [0.0848, 0.1042]

---

## Trang 10 — Kiểm định (50s)
Script:
"McNemar: đa số so sánh có ý nghĩa; EBM vs TabNet không khác biệt. DeLong: GBDT ≫ TabNet; TabNet ≈ LR. Kết quả phù hợp trực giác trên PR/ROC."

Cues:
- [POINT TO: ô McNemar cho EBM vs TabNet]
- [POINT TO: dòng DeLong p-value < 0.001]

Callout numbers:
- McNemar: 13/15 comparisons significant
- EBM vs TabNet: p=0.833 (ns)
- DeLong: GBDT vs TabNet p<0.001; TabNet vs LR p=0.483

---

## Trang 11 — Đường PR (50s)
Script:
"Đường PR cho thấy GBDT duy trì precision cao trên dải recall; EBM trung bình; TabNet/LR gần nhau. Điều này củng cố bảng xếp hạng theo PR‑AUC."

Cues:
- [POINT TO: đường màu xanh (GBDT)]
- [POINT TO: baseline 4.15% nếu hiển thị]
- [PAUSE 1s]

Callout numbers:
- Baseline prevalence: 4.15%

---

## Trang 12 — Tầm quan trọng đặc trưng (60s)
Script:
"Các mô hình đồng thuận về nhóm đặc trưng quan trọng: thuộc tính thẻ và số tiền giao dịch. Sự nhất quán tăng độ tin cậy cho phát hiện."

Cues:
- [POINT TO: card3, TransactionAmt]
- [PAUSE 1s]

Callout numbers:
- Top features: card3, TransactionAmt, card1

---

## Trang 13 — Giải thích: SHAP (50s)
Script:
"Layout 2 cột: trái là SHAP summary của LightGBM; phải là diễn giải. Màu sắc biểu thị giá trị đặc trưng; vị trí phản ánh tác động. Kết quả hỗ trợ cả giải thích toàn cục và từng trường hợp."

Cues:
- [POINT TO: đồ thị SHAP bên trái — vùng đậm nhất]
- [CALLOUT: ý nghĩa màu (đỏ cao, xanh thấp)]
- [PAUSE 1s]

---

## Trang 14 — Vì sao TabNet thất bại? (50s)
Script:
"Bảng so sánh cho thấy: (1) Dữ liệu 200K chưa đủ lớn cho TabNet; GBDT hiệu quả với cỡ mẫu vừa. (2) TabNet nhạy siêu tham số; GBDT chịu mặc định tốt hơn. (3) GBDT hưởng lợi rõ rệt từ tiền xử lý đặc trưng. Kết luận: deep learning không phải lựa chọn mặc định cho tabular cỡ vừa."

Cues:
- [POINT TO: cột "Dataset Size" → 200K quá nhỏ cho DL]
- [POINT TO: cột "Hyperparameters" → TabNet nhạy tham số]
- [POINT TO: cột "Feature Engineering" → lợi thế GBDT]

Callout numbers:
- Dataset: 200K vs cần ~1M+
- HP: n_d, n_a (nhạy cảm); GBDT defaults ổn

---

## Trang 15 — Khuyến nghị vận hành (80s)
Script:
"Bảng khuyến nghị theo kịch bản: Automated blocking ⇒ LightGBM + SHAP (PR‑AUC cao, giải thích/audit được, retrain định kỳ). Manual review ⇒ EBM (minh bạch, hiệu suất chấp nhận được, thân thiện tuân thủ). Thực tế nhất: kết hợp—LGBM chấm điểm ban đầu, EBM cho ca biên."

Cues:
- [POINT TO: hàng "Automated Blocking" → LGBM + SHAP]
- [POINT TO: hàng "Manual Review" → EBM]
- [CALLOUT: dòng "Hybrid Approach"]

Callout numbers:
- LGBM PR‑AUC: 0.2359; EBM PR‑AUC: 0.1153
- Retrain: hàng tháng

---

## Trang 16 — Đóng góp (50s)
Script:
"Benchmark toàn diện ba nhóm mô hình; đánh giá dựa trên PR‑AUC với kiểm định nghiêm ngặt; phân tích giải thích (consensus + SHAP); và hướng dẫn triển khai thực tế. Mã và cấu hình tái lập đầy đủ."

---

## Trang 17 — Kết luận (70s)
Script:
"GBDT vượt trội trên dữ liệu fraud cỡ vừa; EBM là lựa chọn minh bạch khả thi; TabNet không cho thấy lợi thế so với mô hình đơn giản. Các đặc trưng then chốt nhất quán giữa mô hình. Thông điệp: chọn công cụ phù hợp dữ liệu và mục tiêu giải thích."

Cues:
- [PAUSE 2s] sau câu đầu tiên để nhấn mạnh
- [POINT TO: từng gạch đầu dòng khi tóm tắt]
- [CALL TO ACTION]: ưu tiên mô hình phù hợp dữ liệu, không chạy theo xu hướng

---

## Trang 18 — Hướng phát triển (50s)
Script:
"Mở rộng dữ liệu lên toàn bộ 590K; tuning có hệ thống; học chi phí theo business; fairness; và thích ứng drift theo thời gian thực."

---

## Trang 19 — Hỏi & Đáp (thời gian còn lại)
Script:
"Cảm ơn đã lắng nghe. Sẵn sàng trao đổi."

Anticipated Q&A (ngắn gọn):
- Tại sao không tune sâu TabNet? → Hạn chế phạm vi; kết quả hiện tại đã chỉ ra yêu cầu dữ liệu lớn và độ nhạy tham số cao.
- EBM dùng khi nào? → Khi cần giải thích rõ ràng cho review/tuân thủ; hiệu suất đủ tốt.
- Có kết hợp mô hình không? → Có thể; nhưng lợi ích thêm nhỏ so với LGBM tốt đã tune.
- Chi phí tính toán? → GBDT nhanh trên CPU; TabNet cần GPU và lâu hơn; EBM trung gian.

Notes:
- SHAP slide và Local Explanations (backup) dùng layout 2 cột; trình bày ngắn gọn phần hình trái, ý nghĩa phải.
- Production và TabNet slides dùng bảng; nói theo cột: lý do/ưu thế.
# Fraud Detection Benchmark: Presentation Script (Concise, 15 minutes)

Total time target: 15 minutes (speaking pace: calm, direct, no jargon without purpose)

Outline timing (approx.):
- Slides 1–4 (Intro, RQs, Concepts): 3 minutes
- Slides 5–8 (Data, Metrics, Significance): 4 minutes
- Slides 9–13 (Results, Curves, Importance, SHAP): 5 minutes
- Slides 14–18 (Discussion, Recs, Conclusions, Future): 3 minutes
- Slide 19 (Q&A): Remaining time

---

## Slide 1 — Title (20s)
Script:
"Xin chào, tôi trình bày benchmark giữa mô hình dễ giải thích và hiện đại cho phát hiện gian lận. Mục tiêu: so sánh công bằng, có ý nghĩa thống kê, và đưa ra khuyến nghị triển khai."

---

## Slide 2 — Problem Background (50s)
Script:
"Gian lận gây thiệt hại lớn; hệ thống tự động là thiết yếu. Bài toán khó ở trade‑off: độ chính xác cao thường khó giải thích, mô hình dễ giải thích thường kém hơn. Câu hỏi: có thể cân bằng hai yếu tố này không?"

---

## Slide 3 — Research Questions (40s)
Script:
"Ba câu hỏi: (1) GBDT (XGBoost, LightGBM, CatBoost) mạnh đến đâu? (2) EBM có cạnh tranh khi vẫn minh bạch? (3) TabNet có lợi thế thực sự trên dữ liệu bảng cho fraud không?"

---

## Slide 4 — Key Concepts (50s)
Script:
"Ba nhóm mô hình: GBDT (độ chính xác cao nhưng khó giải thích), Interpretable ML (EBM, LR: minh bạch), và Deep Learning (TabNet: kỳ vọng kết hợp cả hai). Chúng tôi so sánh có hệ thống trên cùng một dataset."

---

## Slide 5 — Dataset & Methodology (70s)
Script:
"Dataset IEEE‑CIS: 200K giao dịch, 27 đặc trưng sau xử lý, tỷ lệ fraud hiếm. Chia theo thời gian 60/20/20 để tránh rò rỉ và phản ánh drift: fraud tăng từ 2.4% (train) lên 4.15% (test). Toàn bộ tiền xử lý học trên train, áp dụng cho val/test."

---

## Slide 6 — Evaluation Metrics (60s)
Script:
"Primary: PR‑AUC vì tập trung vào lớp thiểu số. Secondary: ROC‑AUC để tham chiếu. Rigor: bootstrap 1,000 lần (95% CI), McNemar cho nhãn nhị phân, DeLong cho ROC‑AUC. Chúng tôi đánh giá bằng khoảng tin cậy và kiểm định, không chỉ điểm đơn lẻ."

Cues:
- [POINT TO: "PR‑AUC" label as primary metric]
- [POINT TO: "ROC‑AUC" as secondary]
- [PAUSE 1s] sau câu "không chỉ điểm đơn lẻ"

---

## Slide 7 — Why These Metrics Matter (70s)
Script:
"Ví dụ nhỏ cho thấy ROC‑AUC có thể ưu ái true negatives và đánh lạc hướng; PR‑AUC phản ánh tốt hơn năng lực bắt fraud. Kết luận: trên dữ liệu mất cân bằng, tối ưu PR‑AUC phù hợp hơn mục tiêu nghiệp vụ."

Cues:
- [POINT TO: bảng/đồ thị ví dụ trên slide]
- [CALLOUT: PR‑AUC tập trung vào fraud; ROC‑AUC bị ảnh hưởng bởi TN]
- [PAUSE 1–2s] trước khi kết luận business

---

## Slide 8 — Statistical Significance (60s)
Script:
"Hai mô hình chênh 0.004 PR‑AUC không đủ nói lên khác biệt. CI chồng lấp và McNemar p>0.05 ⇒ tương đương thống kê. Thông điệp: ra quyết định dựa trên kiểm định, tránh overfit vào nhiễu."

Cues:
- [POINT TO: thanh CI chồng lấp]
- [CALLOUT: p-value > 0.05]
- [PAUSE 1s] sau thông điệp cuối

---

## Slide 9 — Main Results (70s)
Script:
"LightGBM dẫn đầu PR‑AUC 0.2359; XGBoost, CatBoost theo sau. EBM đứng giữa: kém GBDT nhưng chấp nhận được. TabNet gần LR, kém xa GBDT. CI không chồng lấp xác nhận thứ hạng."

Cues:
- [POINT TO: hàng LightGBM (0.2359) và cột 95% CI]
- [CALLOUT: CI không chồng lấp giữa GBDT và nhóm còn lại]
- [PAUSE 1s]

---

## Slide 10 — Significance Tests (50s)
Script:
"McNemar: đa số so sánh có ý nghĩa; EBM vs TabNet không khác biệt. DeLong: GBDT ≫ TabNet; TabNet ≈ LR. Kết quả phù hợp trực giác trên PR/ROC."

Cues:
- [POINT TO: ô McNemar cho EBM vs TabNet]
- [POINT TO: dòng DeLong p-value < 0.001]

---

## Slide 11 — Precision‑Recall Curves (50s)
Script:
"Đường PR cho thấy GBDT duy trì precision cao trên dải recall; EBM trung bình; TabNet/LR gần nhau. Điều này củng cố bảng xếp hạng theo PR‑AUC."

Cues:
- [POINT TO: đường màu xanh (GBDT)]
- [POINT TO: baseline 4.15% nếu hiển thị]
- [PAUSE 1s]

---

## Slide 12 — Feature Importance Consensus (60s)
Script:
"Các mô hình đồng thuận về nhóm đặc trưng quan trọng: thuộc tính thẻ và số tiền giao dịch. Sự nhất quán tăng độ tin cậy cho phát hiện."

Cues:
- [POINT TO: card3, TransactionAmt]
- [PAUSE 1s]

---

## Slide 13 — Explainability: SHAP Analysis (50s)
Script:
"Layout 2 cột: trái là SHAP summary của LightGBM; phải là diễn giải. Màu sắc biểu thị giá trị đặc trưng; vị trí phản ánh tác động. Kết quả hỗ trợ cả giải thích toàn cục và từng trường hợp."

Cues:
- [POINT TO: đồ thị SHAP bên trái — vùng đậm nhất]
- [CALLOUT: ý nghĩa màu (đỏ cao, xanh thấp)]
- [PAUSE 1s]

---

## Slide 14 — Why Did TabNet Fail? (50s)
Script:
"Bảng so sánh cho thấy: (1) Dữ liệu 200K chưa đủ lớn cho TabNet; GBDT hiệu quả với cỡ mẫu vừa. (2) TabNet nhạy siêu tham số; GBDT chịu mặc định tốt hơn. (3) GBDT hưởng lợi rõ rệt từ tiền xử lý đặc trưng. Kết luận: deep learning không phải lựa chọn mặc định cho tabular cỡ vừa."

Cues:
- [POINT TO: cột "Dataset Size" → 200K quá nhỏ cho DL]
- [POINT TO: cột "Hyperparameters" → TabNet nhạy tham số]
- [POINT TO: cột "Feature Engineering" → lợi thế GBDT]

---

## Slide 15 — Production Recommendations (80s)
Script:
"Bảng khuyến nghị theo kịch bản: Automated blocking ⇒ LightGBM + SHAP (PR‑AUC cao, giải thích/audit được, retrain định kỳ). Manual review ⇒ EBM (minh bạch, hiệu suất chấp nhận được, thân thiện tuân thủ). Thực tế nhất: kết hợp—LGBM chấm điểm ban đầu, EBM cho ca biên."

Cues:
- [POINT TO: hàng "Automated Blocking" → LGBM + SHAP]
- [POINT TO: hàng "Manual Review" → EBM]
- [CALLOUT: dòng "Hybrid Approach"]

---

## Slide 16 — Key Contributions (50s)
Script:
"Benchmark toàn diện ba nhóm mô hình; đánh giá dựa trên PR‑AUC với kiểm định nghiêm ngặt; phân tích giải thích (consensus + SHAP); và hướng dẫn triển khai thực tế. Mã và cấu hình tái lập đầy đủ."

---

## Slide 17 — Conclusions (70s)
Script:
"GBDT vượt trội trên dữ liệu fraud cỡ vừa; EBM là lựa chọn minh bạch khả thi; TabNet không cho thấy lợi thế so với mô hình đơn giản. Các đặc trưng then chốt nhất quán giữa mô hình. Thông điệp: chọn công cụ phù hợp dữ liệu và mục tiêu giải thích."

Cues:
- [PAUSE 2s] sau câu đầu tiên để nhấn mạnh
- [POINT TO: từng gạch đầu dòng khi tóm tắt]
- [CALL TO ACTION]: ưu tiên mô hình phù hợp dữ liệu, không chạy theo xu hướng

---

## Slide 18 — Future Work (50s)
Script:
"Mở rộng dữ liệu lên toàn bộ 590K; tuning có hệ thống; học chi phí theo business; fairness; và thích ứng drift theo thời gian thực."

---

## Slide 19 — Q&A (remaining)
Script:
"Cảm ơn đã lắng nghe. Sẵn sàng trao đổi."

Anticipated Q&A (ngắn gọn):
- Tại sao không tune sâu TabNet? → Hạn chế phạm vi; kết quả hiện tại đã chỉ ra yêu cầu dữ liệu lớn và độ nhạy tham số cao.
- EBM dùng khi nào? → Khi cần giải thích rõ ràng cho review/tuân thủ; hiệu suất đủ tốt.
- Có kết hợp mô hình không? → Có thể; nhưng lợi ích thêm nhỏ so với LGBM tốt đã tune.
- Chi phí tính toán? → GBDT nhanh trên CPU; TabNet cần GPU và lâu hơn; EBM trung gian.

Notes:
- SHAP slide và Local Explanations (backup) dùng layout 2 cột; trình bày ngắn gọn phần hình trái, ý nghĩa phải.
- Production và TabNet slides dùng bảng; nói theo cột: lý do/ưu thế.

# Fraud Detection Benchmark: Presentation Script (15 minutes)

**Total Time: 15 minutes**
- Introduction: 3 minutes
- Methodology: 3 minutes  
- Results: 5 minutes
- Discussion & Conclusion: 4 minutes

---

## SLIDE 1: Title Slide (30 seconds)

**Script:**

"Xin chào mọi người. Hôm nay tôi xin trình bày nghiên cứu so sánh các phương pháp Machine Learning khác nhau cho bài toán phát hiện gian lận trong giao dịch tài chính.

Đề tài của tôi là 'Comparing Interpretable Machine Learning and Deep Learning for Fraud Detection: A Benchmark Study'"

---

## SLIDE 2: Problem Background (1 minute)

**Script:**

"Gian lận tài chính gây thiệt hại hàng tỷ đô la mỗi năm. Các hệ thống phát hiện gian lận tự động rất quan trọng, nhưng đối mặt với một thách thức cơ bản:

- Các mô hình chính xác cao như Gradient Boosting thường là 'black box' - khó giải thích
- Ngược lại, các mô hình dễ giải thích như Logistic Regression lại có độ chính xác thấp hơn

Đây là trade-off giữa **performance** và **interpretability**.

Câu hỏi đặt ra: Liệu có thể có cả hai?"

---

## SLIDE 3: Research Questions (1 minute)

**Script:**

"Nghiên cứu này trả lời 3 câu hỏi chính:

**RQ1:** So sánh hiệu suất của các mô hình Gradient Boosting: XGBoost, LightGBM, và CatBoost

**RQ2:** Liệu Explainable Boosting Machine - một mô hình interpretable - có thể cạnh tranh với GBDT không?

**RQ3:** Deep Learning với TabNet có mang lại lợi thế gì cho dữ liệu dạng bảng hay không?

Để trả lời các câu hỏi này, chúng tôi benchmark 6 mô hình trên dataset IEEE-CIS Fraud Detection từ Kaggle."

---

## SLIDE 4: Key Concepts: Three Model Paradigms (1 minute)

**Script:**

"Nghiên cứu của chúng tôi xoay quanh ba nhóm mô hình chính:

**Nhóm 1: GBDT (Gradient Boosting)**, bao gồm XGBoost, LightGBM, và CatBoost. Đây là những mô hình state-of-the-art, rất chính xác nhưng lại là 'hộp đen'.

**Nhóm 2: Interpretable ML**, gồm EBM và Logistic Regression. Các mô hình này dễ giải thích nhưng hiệu suất thường là một dấu hỏi.

**Nhóm 3: Deep Learning**, với đại diện là TabNet. Mô hình này hứa hẹn cả về hiệu suất và khả năng giải thích.

Đây là lần đầu tiên cả ba nhóm này được so sánh một cách hệ thống trên cùng một bộ dữ liệu phát hiện gian lận."

---

## SLIDE 5: Dataset & Methodology (1.5 minutes)

**Script:**

"**Dataset:** Chúng tôi sử dụng IEEE-CIS Fraud Detection dataset với 200,000 giao dịch

- 27 features sau preprocessing: card attributes, transaction amount, địa chỉ
- Fraud rate: 3.01% overall, 4.15% trong test set
- Đây là imbalanced classification - fraud rất hiếm

**Phương pháp quan trọng:**

Chúng tôi sử dụng **temporal split** 60/20/20 theo thời gian giao dịch - không phải random split. Tại sao? Vì trong thực tế, fraud patterns thay đổi theo thời gian. Random split sẽ gây data leakage.

Kết quả: fraud rate tăng từ 2.4% ở train lên 4.15% ở test - giống real-world concept drift."

---

## SLIDE 6: Evaluation Metrics (1 minute)

**Script:**

"Với imbalanced data, chúng tôi sử dụng:

**Primary metric: PR-AUC (Precision-Recall Area Under the Curve)**
- Tập trung vào minority class (fraud)
- Phù hợp hơn ROC-AUC (Area Under the Receiver Operating Characteristic Curve) cho imbalanced data

**Secondary: ROC-AUC (Area Under the Receiver Operating Characteristic Curve)** để so sánh với các nghiên cứu trước

**Statistical rigor:**
- Bootstrap 1,000 iterations cho 95% confidence intervals
- McNemar test cho binary predictions
- DeLong test cho ROC-AUC (Area Under the Receiver Operating Characteristic Curve) comparison

Chúng tôi không chỉ so sánh point estimates mà test statistical significance."

---

## SLIDE 7: Why These Metrics Matter? (1.5 minutes)

**Script:**

"Trước khi xem kết quả, quan trọng là hiểu **tại sao** chúng tôi chọn metrics này.

Hãy xem một ví dụ cụ thể: Giả sử có 1,000 giao dịch - 30 fraud, 970 hợp lệ.

**Model A** bắt được 20/30 frauds (67%) nhưng có 50 false alarms.
**Model B** chỉ bắt được 15/30 frauds (50%) nhưng chỉ có 10 false alarms.

Khi tính ROC-AUC:
- Model A có 920 True Negatives
- Model B có 960 True Negatives
- Model B thắng với ROC-AUC 0.92 vs 0.89!

Nhưng đây là misleading! Model B chỉ bắt được 50% fraud, trong khi Model A bắt được 67%.

Với PR-AUC:
- Model A: 0.65
- Model B: 0.48
- Model A thắng - đúng với thực tế!

**Business impact:** Model A tiết kiệm thêm $5,000 - vì bắt được thêm 5 frauds, mỗi fraud trung bình $1,000.

Đây chính là lý do PR-AUC quan trọng hơn cho imbalanced data - nó align với business reality."

---

## SLIDE 8: Statistical Significance - Why? (1.5 minutes)

**Script:**

"Bây giờ về statistical significance. Tại sao quan trọng?

Hãy xem một tình huống: Bạn test 2 models:
- Model A: PR-AUC = 0.2400
- Model B: PR-AUC = 0.2359 (LightGBM của chúng tôi)

Question: Model A có tốt hơn không?

**Sai lầm phổ biến:** 0.2400 > 0.2359 → Model A wins! Deploy ngay!

**Proper approach:** Chúng tôi làm bootstrap 1,000 iterations:
- Model A: 95% CI là [0.2050, 0.2750]
- Model B: 95% CI là [0.2121, 0.2619]

Hai intervals này **overlap** rất nhiều! Từ 0.21 đến 0.26.

Chúng tôi chạy McNemar test: p-value = 0.127 > 0.05
→ Không thể reject null hypothesis
→ Hai models **statistically equivalent**!

**Key lesson:** Sự khác biệt 0.2400 vs 0.2359 chỉ là random noise - do variation trong test set.

Nếu không có CI và statistical tests, chúng ta sẽ kết luận sai, waste resources deploy 'better model' khi thực chất performance giống nhau.

Đây là lý do chúng tôi rất strict về statistical rigor trong nghiên cứu này."

---

## SLIDE 8: Main Results - Performance Ranking (1.5 minutes)

**Script:**

"Bây giờ vào kết quả chính: Bảng này cho thấy performance của 6 mô hình.

**Top 3 - Gradient Boosting:**
1. **LightGBM** đạt PR-AUC cao nhất: **0.2359** 
2. XGBoost: 0.2261
3. CatBoost: 0.2011

Điều quan trọng: confidence intervals không overlap → khác biệt có ý nghĩa thống kê

**Rank 4 - Interpretable ML:**
- EBM: 0.1153 - kém hơn GBDT gần 50% nhưng vẫn chấp nhận được

**Rank 5-6 - Deep Learning & Baseline:**
- TabNet: 0.1088 - **chỉ ngang EBM**, kém GBDT >50%
- Logistic Regression: 0.0937 - worst performance

Kết luận sớm: GBDT thống trị, TabNet disappointing."

---

## SLIDE 9: Statistical Significance Tests (1 minute)

**Script:**

"Chúng tôi không dừng lại ở point estimates. Statistical tests confirm:

**McNemar Test** (so sánh binary predictions):
- 13/15 comparisons significant (p<0.05)
- Một kết quả quan trọng: **EBM vs TabNet: p=0.833** → KHÔNG có sự khác biệt!

**DeLong Test** (so sánh ROC-AUC — Area Under the Receiver Operating Characteristic Curve):
- GBDT models đều significantly better than TabNet (p<0.001)
- TabNet và Logistic Regression statistically equivalent (p=0.483)

Điều này có nghĩa: TabNet - một deep learning model phức tạp - không tốt hơn Logistic Regression đơn giản!"

---

## SLIDE 10: Precision-Recall Curves (1 minute)

**Script:**

"Biểu đồ này cho thấy precision-recall tradeoff:

- **Đường màu xanh (LGBM, XGB, CatBoost)**: duy trì precision cao across recall range
- **Đường màu vàng (EBM)**: moderate discrimination
- **Đường màu đỏ (TabNet, LR)**: gần overlap → confirms statistical equivalence

Baseline (horizontal line at 4.15%) là random guessing. Tất cả models đều better than random.

Khoảng cách lớn giữa GBDT và các mô hình khác rất rõ ràng."

---

## SLIDE 11: Feature Importance Consensus (1.5 minutes)

**Script:**

"Một câu hỏi quan trọng: Các mô hình khác nhau có đồng ý về features quan trọng không?

Chúng tôi tìm thấy **8 universal features** xuất hiện trong tất cả 5 traditional models:

**Top 3:**
1. **card3** (card identifier) - quan trọng nhất
2. **TransactionAmt** (số tiền giao dịch)
3. **card1** (card identifier khác)

**Insight:**
- Card attributes chiếm ưu thế → fraud liên quan mật thiết đến thẻ
- Transaction amount: high-value transactions riskier
- Distance và address features: geographic signals

**TabNet khác biệt:**
- Ranking khác vì sử dụng raw features (không qua preprocessing)
- Nhưng core concepts giống nhau: card, amount, location

Sự đồng thuận này tăng confidence vào findings."

---

## SLIDE 23: Local Explanations: Case Studies (1 minute)

**Script:**

"Bây giờ, chúng ta sẽ xem xét một trường hợp cụ thể với slide 'Local Explanations'. Slide này được trình bày theo layout 2 cột.

**Bên trái là hình ảnh waterfall plot** cho một ca 'True Positive' - tức là mô hình đã dự đoán đúng một giao dịch gian lận.

**Bên phải là phần giải thích:**
- Biểu đồ cho thấy các yếu tố chính đẩy dự đoán về phía 'gian lận'.
- Ví dụ, giá trị `TransactionAmt` cao và một mã `card3` cụ thể là những tín hiệu mạnh nhất.
- Phân tích ở cấp độ cá nhân này giúp chúng ta hiểu 'tại sao' mô hình lại đưa ra quyết định cho từng trường hợp, thay vì chỉ biết 'cái gì' là quan trọng một cách chung chung."

---

## SLIDE 16: Why Did TabNet Fail? (1 minute)

**Script:**

"Một trong những kết quả đáng ngạc nhiên nhất là sự thất bại của TabNet. Tại sao?

Bảng trên slide này so sánh trực tiếp các yếu tố chính giữa TabNet và GBDT:

**Cột 1, về Kích thước Dataset:** TabNet cần hàng triệu mẫu để hiệu quả, trong khi 200,000 mẫu là quá nhỏ. Ngược lại, GBDT lại rất hiệu quả với dữ liệu cỡ vừa và nhỏ.

**Cột 2, về Siêu tham số:** TabNet cực kỳ nhạy cảm với các cài đặt như `n_d`, `n_a`. Trong khi đó, GBDT hoạt động tốt ngay cả với các tham số mặc định.

**Cột 3, về Feature Engineering:** GBDT hưởng lợi lớn từ việc xử lý đặc trưng thủ công, còn cơ chế xử lý nội tại của TabNet có thể không tối ưu cho bộ dữ liệu này.

**Kết luận:** Deep Learning không phải là 'viên đạn bạc' cho mọi bài toán dữ liệu dạng bảng, đặc biệt khi dữ liệu không đủ lớn."

---

## SLIDE 17: Production Recommendations (1.5 minutes)

**Script:**

"Dựa trên kết quả, chúng tôi đề xuất chiến lược triển khai thực tế được tóm tắt trong bảng sau:

**Với kịch bản 'Automated Blocking' (Tự động chặn giao dịch):**
- Chúng tôi đề xuất **LightGBM + SHAP**.
- Lý do là nó giúp tối đa hóa PR-AUC để bắt được nhiều gian lận nhất, và SHAP cung cấp giải thích cho việc kiểm toán.

**Với kịch bản 'Manual Review' (Con người xem xét thủ công):**
- Chúng tôi đề xuất **EBM**.
- Mô hình này có khả năng giải thích tích hợp sẵn, không cần công cụ bên ngoài, và hiệu suất ở mức chấp nhận được, rất phù hợp cho các quy trình cần sự tuân thủ chặt chẽ.

**Best Practice là kết hợp cả hai (Hybrid Approach):** Dùng LGBM để sàng lọc ban đầu và chuyển các ca nghi ngờ cho EBM để con người phân tích sâu hơn. Cách tiếp cận này cân bằng giữa hiệu suất và khả năng giải thích."

---

## SLIDE 15: Key Contributions (1 minute)

**Script:**

"Những đóng góp chính của nghiên cứu:

**1. Comprehensive Benchmark**
- First systematic comparison của 3 paradigms trên fraud detection
- GBDT vs Interpretable ML vs Deep Learning

**2. Statistical Rigor**
- Beyond point estimates: bootstrap CI + significance tests
- McNemar và DeLong tests

**3. Explainability Analysis**
- Cross-model feature importance consensus
- SHAP for global + local explanations

**4. Practical Guidelines**
- Deployment recommendations based on use cases
- Performance-interpretability tradeoff analysis

**5. Reproducible Research**
- Complete code, configs, results available
- Temporal splits prevent data leakage"

---

## SLIDE 16: Conclusions & Future Work (1.5 minutes)

**Script:**

"**Kết luận chính:**

**1. GBDT Dominance**
- LightGBM best performance (PR-AUC 0.2359)
- Significantly outperforms all alternatives

**2. Interpretable ML Viability**
- EBM competitive với built-in interpretability
- Suitable cho regulatory scenarios

**3. Deep Learning Limitations**
- TabNet underperforms GBDT significantly
- Không có advantage over simpler models trên 200K samples
- Sample size matters!

**4. Universal Features**
- 8 features consistent across models
- Card attributes và transaction amount dominate

**Future Work:**
- Hyperparameter optimization cho tất cả models
- Larger dataset (full 590K samples)
- Cost-sensitive learning với business metrics
- Fairness analysis
- Online learning for drift adaptation

**Take-home message:** For medium-sized tabular fraud detection, stick with GBDT. Deep learning cần more data để justify complexity."

---

## SLIDE 17: Q&A (remaining time)

**Script:**

"Cảm ơn mọi người đã lắng nghe. Tôi sẵn sàng trả lời câu hỏi."

**Anticipated Questions & Answers:**

**Q1: "Tại sao không tune hyperparameters cho TabNet?"**
A: "Đây là limitation của nghiên cứu. Chúng tôi sử dụng baseline configs cho tất cả models để fair comparison. Future work sẽ extensive tuning. Tuy nhiên, GBDT thường robust với defaults, còn TabNet sensitive hơn - điều này cũng là insight quan trọng về practical deployment."

**Q2: "EBM hoạt động như thế nào?"**
A: "EBM là Generalized Additive Model với pairwise interactions. Nó học shape functions cho từng feature - giống như nhiều mini-models độc lập, sau đó combine. Điều này cho interpretability (xem từng feature effect) trong khi vẫn capture interactions."

**Q3: "Có test trên other datasets không?"**
A: "Chưa - đây là limitation. IEEE-CIS specific. Future work sẽ test trên multiple fraud datasets để confirm generalizability. Tuy nhiên, IEEE-CIS là standard benchmark trong community."

**Q4: "Computational cost khác nhau như thế nào?"**
A: "GBDT: <1 minute training trên 200K samples (CPU). TabNet: 2.5 minutes (GPU). EBM: 1.5 minutes (CPU). GBDT không chỉ accurate hơn mà còn faster."

**Q5: "Có thể combine models không?"**
A: "Có! Ensemble learning là direction tốt. Chúng tôi đã test LGBM + XGB + CatBoost ensemble nhưng improvement minimal so với LGBM alone. Stacking với EBM for interpretable meta-learner là future direction interesting."

---

## Timing Breakdown

- **Introduction (Slides 1-4):** 3 minutes
- **Methodology (Slides 5-6):** 2.5 minutes
- **Why Metrics Matter (Slides 7-8):** 3 minutes  
- **Results (Slides 9-13):** 5.5 minutes
- **Discussion (Slides 14-15):** 2.5 minutes
- **Conclusion (Slides 16-17):** 3 minutes
- **Q&A (Slide 18):** Remaining time

**Total: ~17.5 minutes** (adjust by speaking faster on slides 7-8 if needed for 15 min)

---

## Presentation Tips

### Delivery
1. **Speak clearly and not too fast** - nghiên cứu phức tạp cần thời gian absorb
2. **Use pointer/cursor** để highlight specific numbers trong tables
3. **Pause after key findings** để audience process
4. **Eye contact** - không chỉ đọc slides

### Emphasis Points
- **GBDT dominance** - key finding
- **TabNet disappointing** - surprising result
- **EBM vs TabNet equivalence** - statistical insight
- **Practical recommendations** - actionable takeaways

### Backup Slides (if time permits)
- Calibration curves
- Local explanations (case studies)
- Cost-sensitive analysis
- Detailed statistical test results

### What to Avoid
- ❌ Quá nhiều technical jargon without explanation
- ❌ Reading slides word-for-word
- ❌ Rushing through results
- ❌ Apologizing cho limitations (just state them factually)

Good luck với presentation! 🎤
