# CASEKG End-to-End Inference Walkthrough & Concrete Clinical Example (`PMC9631603`)

> **Mục đích:** Minh họa trực quan cách hệ thống **CASEKG (`Tier_4_CASEKG_Aug_Calib_Safe`)** xử lý từ **1 đoạn văn bản bệnh án thô (`raw_text`)** đến **kết quả chẩn đoán, phân phối xác suất đã hiệu chuẩn, cảnh báo Cờ đỏ (Red-Flag) và bằng chứng giải thích truy vết**.
> **Dữ liệu minh họa:** Ca bệnh thực tế có độ tự tin cao nhất trong tập 349 ca Out-of-Fold Gold (`PMC9631603` từ `results/gold_5fold_retrain/oof_predictions_all_tiers.jsonl`).

---

## 1. Quy trình 6 Bước Suy luận trên 1 Văn bản Đầu vào

Khi nhận vào 1 đoạn bệnh án tiếng Anh thô (`raw_text`), hệ thống đã huấn luyện thực hiện tuần tự 6 bước sau (tổng thời gian suy luận trung bình ~**30.69 ms/ca trên CPU**, Peak RAM ~**148.89 MB**):

```mermaid
flowchart LR
    A["1. Raw Clinical Text"] --> B["2. Temporal Scope Gate\n(stage_two_scope.scope_prefix)"]
    B --> C["3. ContentSectionRouter\n(8 Clinical Sections)"]
    C --> D1["4A. Structured & KG Evidence\nBASE (86) + FACTS (167)\n+ OBSERVATIONS (123)\n+ KNOWLEDGE (6)\n+ SEMANTIC_POOLED (4608)\n+ OBSERVED_EVIDENCE (664)"]
    B --> D2["4B. Frozen Encoders & TF-IDF\nSapBERT (768) + Orbit-SapBERT (768)\n+ TF-IDF (2000)"]
    D1 --> E["5. Hybrid Ensemble + KG Prior\nLR + ShrinkageLDA/Centroid + HGB\n+ observation_mix(KNOWLEDGE)"]
    D2 --> E
    E --> F["6. Tier 4 Post-Processing\nTemperature Scaling (ECE=0.0249)\n+ Pareto Red-Flag Safety Decision"]
    F --> G["Final Output:\nFamily + Calibrated Probs\n+ Red-Flag Alert + Evidence Trace"]
```

1. **Bước 1 — Lọc thời gian tiền chẩn đoán (`stage_two_scope.scope_prefix`):**
   - Quét văn bản bằng bộ regex `INTERVENTION` (`src/casekg/diagnosis/stage_two_scope.py`).
   - Nếu bệnh án vô tình có đoạn kết quả sinh thiết, giải phẫu bệnh hoặc mô tả sau phẫu thuật (ví dụ *"biopsy confirmed..."*, *"tumor was removed..."*), hệ thống **cắt bỏ hoàn toàn phần sau mốc đó** để đảm bảo chỉ chẩn đoán từ dữ kiện *trước chẩn đoán* (`prediagnosis_text`).
2. **Bước 2 — Phân đoạn lâm sàng không cần tiêu đề (`ContentSectionRouter`):**
   - Mô hình đóng băng `models/section/casekg_isolated_section.joblib` tách văn bản thành chuỗi mệnh đề (`units`) và định tuyến mỗi mệnh đề vào **1 trong 8 nhãn section chuẩn** (`ADMINISTRATIVE_DEMOGRAPHIC`, `PAST_MEDICAL_HISTORY`, `PRESENTING_SYMPTOMS`, `EXAMINATION_INVESTIGATION`, `DIAGNOSTIC_ASSESSMENT`, `TREATMENT_MEDICATION`, `FOLLOW_UP_OUTCOME`, `OTHER_REVIEW`).
3. **Bước 3 — Khai thác 3 nhánh đặc trưng song song:**
   - **Nhánh Đồ thị Tri thức & Bằng chứng có cấu trúc:** Liên kết thực thể với `resources/kg/casekg_orbit.duckdb` (`HP`, `SYMP`, `UBERON`, `MAXO`, `MONDO`), trả lời **90 câu hỏi bằng chứng** (`config/lbp_evidence_questions.json`) $\rightarrow$ `BASE (86)`, trích xuất triệu chứng/nguy cơ/xét nghiệm theo khoảng tham chiếu $\rightarrow$ `FACTS (167)`, trích xuất quan sát kèm kênh phủ định/thời gian/quan hệ $\rightarrow$ `OBSERVATIONS (123)` + tiên nghiệm tri thức `KNOWLEDGE (6)`, và gộp ngữ nghĩa đồ thị $\rightarrow$ `SEMANTIC_POOLED (4.608)` + `OBSERVED_EVIDENCE (664)`.
   - **Nhánh Ngôn ngữ Y sinh Đóng băng:** Mã hóa `prediagnosis_text` qua 2 encoder `safetensors` cục bộ là `models/sapbert_base` (**768 chiều**) và `models/sapbert_ontology` (**768 chiều**).
   - **Nhánh Từ vựng Cục bộ:** Biến đổi qua `TfidfVectorizer` (**2.000 chiều**).
   - *(Lưu ý: `SynonymSwapper` chỉ dùng trong tập Train khi huấn luyện, **không** chạy lúc suy luận).*
4. **Bước 4 — Hội đồng 3 Chuyên gia + Trộn Tiên nghiệm Tri thức (`ObservationEvidenceDiagnosis`):**
   - Chuẩn hóa đặc trưng cấu trúc bằng **Max-Abs Floor Scaling** (`scale = max(|x|, 0.05)`) và chọn lọc cột bằng **Fisher F-ratio (`select_extra`)**.
   - Chạy song song 3 chuyên gia: **`LogisticRegression`** (trên toàn bộ đặc trưng nối), **Native CASEKG Gaussian Ensemble** (`3 ShrinkageLDA + 2 ShrunkenCentroid` trên 150 cột cấu trúc chọn lọc), và **`HistGradientBoosting`** (trên đặc trưng cấu trúc + 24 chiều SVD).
   - Trộn tuyến tính 3 chuyên gia rồi kết hợp với tiên nghiệm `KNOWLEDGE (6 chiều)` qua hàm `observation_mix`:
     $$p_{\text{raw}} = (1 - w_k)\cdot(\alpha_{\text{LR}} p_{\text{LR}} + \alpha_{\text{LDA}} p_{\text{LDA}} + \alpha_{\text{HGB}} p_{\text{HGB}}) + w_k \cdot \text{softmax}(\text{KNOWLEDGE})$$
5. **Bước 5 — Hiệu chuẩn Xác suất bảo toàn thứ hạng (`Temperature Scaling`):**
   - Hiệu chuẩn hậu nghiệm bằng nhiệt độ $T$ học trên inner-CV ($T \approx 0.56$):
     $$p_{\text{cal}} = \text{softmax}\!\left(\frac{\log p_{\text{raw}}}{T}\right)$$
   - Giữ nguyên 100% thứ hạng và `Rare-3 F1` nhưng kéo `Top-1 ECE` xuống **`0.0249`** ($\le 0.05$).
6. **Bước 6 — Quyết định An toàn Cờ đỏ (`Pareto Cost-Sensitive Safety Decision`):**
   - Trong bài toán đau thắt lưng, **2 nhóm Cờ đỏ (`CRITICAL = {NEOPLASTIC, INFECTIOUS}`)** là các nguyên nhân tối khẩn cấp (ung thư/u cột sống và nhiễm trùng/áp-xe cột sống) có thể gây liệt vĩnh viễn hoặc tử vong nếu bỏ sót thành đau lưng cơ học.
   - Do **chi phí sai lầm bất đối xứng** (bỏ sót ca cờ đỏ nguy hiểm hơn nhiều so với chỉ định thêm MRI cho đau cơ học), hệ thống nâng cảnh báo các ca `MECHANICAL` vùng biên có xác suất $p_{\text{NEO}} \ge \tau_{\text{NEO}}$, $p_{\text{INF}} \ge \tau_{\text{INF}}$, hoặc $p_{\text{NEO}} + p_{\text{INF}} \ge \tau_{\text{redflag}}$ sang nhóm cờ đỏ tương ứng, đồng thời **khóa bảo vệ các ca dự đoán thuộc 3 lớp hiếm** (`INFLAMMATORY`, `METABOLIC`, `REFERRED_PAIN`).

---

## 2. Ví dụ Thực tế trên Ca Bệnh Tự tin Nhất (`PMC9631603`)

- **Mã tài liệu:** `PMC9631603` (*"Noncontiguous multifocal Brucella spondylodiscitis with paravertebral abscess"*)
- **Nhóm bệnh chuẩn bác sĩ (Ground Truth):** `INFECTIOUS`
- **Dự đoán của `Tier_4`:** **`INFECTIOUS`** — độ tự tin sau hiệu chuẩn **`99.69%`** (**Cảnh báo Cờ đỏ: `RED-FLAG = TRUE`**)

### 2.1. Văn bản Đầu vào (đã qua Bước 1 cắt hậu chẩn đoán)
> *"A 67-year-old Lebanese woman presented to Notre Dame des Secours University Hospital (Jbeil, Lebanon) on 8 July 2021, with a 3-week history of acute severe lumbar back pain, radiating to the lower extremities and associated with impaired mobility and lower extremity weakness. It is noteworthy that the patient reported having chronic lumbar pain for the past 3 months, yet the last few weeks were marked by hyperalgesia without a history of trauma. She complained of night sweating but had no fever, chills, cough, or dyspnea. However, the patient recalled a 1-week history of fever 1 month ago, after taking the second dose of the Pfizer–BioNTech coronavirus disease 2019 (COVID-19) vaccine. She was admitted to the hospital on the same day, and was referred to the Department of Infectious Diseases for adequate investigation and management. She also had a history of lumbar L4–L5 disc herniation, for which arthrodesis was performed 4 years ago. She reported a history of unpasteurized dairy product consumption. Owing to the fact that Lebanon is an endemic area for brucellosis..."*

### 2.2. Kết quả Phân đoạn Section (Bước 2)

| Câu / Mệnh đề (`clause_uid`) | Trích đoạn văn bản | Nhãn Section dự đoán |
|:---|:---|:---|
| `PMC9631603:0` | *"A 67-year-old Lebanese woman presented... acute severe lumbar back pain..."* | `PRESENTING_SYMPTOMS` |
| `PMC9631603:1` | *"chronic lumbar pain for the past 3 months... without a history of trauma."* | `PAST_MEDICAL_HISTORY` |
| `PMC9631603:2` | *"She complained of night sweating but had no fever, chills, cough, or dyspnea."* | `PRESENTING_SYMPTOMS` |
| `PMC9631603:3` | *"However, the patient recalled a 1-week history of fever 1 month ago..."* | `PAST_MEDICAL_HISTORY` |
| `PMC9631603:5` | *"She also had a history of lumbar L4–L5 disc herniation, for which arthrodesis was performed 4 years ago."* | `PAST_MEDICAL_HISTORY` |

### 2.3. Bằng chứng Lâm sàng & Đồ thị Tri thức được Trích xuất (Bước 3)

Ca bệnh này minh họa rất rõ sức mạnh xử lý **ngữ cảnh thời gian, phủ định và bẫy nhiễu cơ học** của CASEKG:

- **Vượt qua "bẫy nhiễu" cơ học (Temporal Disambiguation):**
  - Cụm *"lumbar L4–L5 disc herniation"* kèm *"4 years ago"* được gắn chính xác vào kênh quá khứ **`OBS::disc_structural::HISTORY`** (`PAST_MEDICAL_HISTORY`) thay vì triệu chứng cấp hiện tại $\rightarrow$ hệ thống **không bị lừa đoán nhầm sang `MECHANICAL`**.
- **Tách rạch ròi Phủ định và Hiện hữu (Assertion Channels):**
  - *"without a history of trauma"* $\rightarrow$ **`OBS::trauma::DENIED`**
  - *"had no fever, chills"* $\rightarrow$ **`OBS::fever::DENIED`** (hiện tại không sốt)
  - *"1-week history of fever 1 month ago"* $\rightarrow$ **`OBS::fever::OBSERVED`** (có đợt sốt 1 tháng trước)
- **Bắt trúng tín hiệu dịch tễ & nguy cơ đặc hiệu của nhiễm trùng (`FACTS` & `OBSERVATIONS`):**
  - *"unpasteurized dairy product consumption"* $\rightarrow$ **`RISK::unpasteurized_exposure::OBSERVED`**
  - *"brucellosis"* $\rightarrow$ **`OBS::infection_history::OBSERVED`**
  - 67 tuổi $\rightarrow$ **`AGE::GE65`**
- **Đường dẫn Đồ thị Tri thức (`HPO -> MONDO`):**
  - `"lower extremity weakness"` $\rightarrow$ `HP:0007340` $\xrightarrow{\text{ancestor}}$ `HP:0001324` $\xrightarrow{\text{has\_phenotype}}$ `MONDO:0000336`, `MONDO:0005812`, `MONDO:0005971`, `MONDO:0015804` (tập bệnh lý thuộc nhóm **`INFECTIOUS`**).

### 2.4. Phân phối Xác suất Hậu nghiệm & Quyết định Cuối cùng (Bước 4–6)

| Nhóm nguyên nhân đau thắt lưng | Cờ khẩn cấp | Xác suất sau hiệu chuẩn (`Tier_4`) |
|:---|:---:|:---:|
| **`INFECTIOUS`** *(Nhiễm trùng cột sống)* | **RED-FLAG** | **`99.69%`** (`0.996913`) |
| `MECHANICAL` *(Cơ học / Thoát vị)* | Non-Critical | `0.15%` (`0.001472`) |
| `NEOPLASTIC` *(Ung thư / U cột sống)* | **RED-FLAG** | `0.06%` (`0.000583`) |
| `INFLAMMATORY` *(Viêm cột sống khớp)* | Non-Critical | `0.06%` (`0.000550`) |
| `METABOLIC` *(Chuyển hóa / Loãng xương)* | Non-Critical | `0.03%` (`0.000325`) |
| `REFERRED_PAIN` *(Đau quy chiếu)* | Non-Critical | `0.02%` (`0.000157`) |

- **Kết luận trả về cho bác sĩ:**
  - **Chẩn đoán nhóm nguyên nhân:** `INFECTIOUS` (**RED-FLAG ALERT** — cần cấy máu, xét nghiệm viêm/huyết thanh học và chụp MRI cột sống khẩn cấp, không điều trị bảo tồn như đau cơ học).
  - **Giải thích có kiểm toán:** Mọi tín hiệu quyết định đều liên kết ngược về đúng `clause_uid` và vị trí ký tự (`span`) trong bệnh án gốc.
