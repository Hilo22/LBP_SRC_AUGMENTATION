# BÁO CÁO TỔNG KẾT ĐỒ ÁN ĐA NGÀNH

## ĐỀ TÀI: XÂY DỰNG VÀ ĐÁNH GIÁ HỆ THỐNG HỖ TRỢ SÀNG LỌC NGUYÊN NHÂN ĐAU THẮT LƯNG KẾT HỢP ĐỒ THỊ TRI THỨC Y KHOA, TĂNG CƯỜNG DỮ LIỆU CHUẨN ONTOLOGY VÀ HIỆU CHUẨN AN TOÀN LÂM SÀNG (CASEKG)

---

- **Phiên bản đóng băng (Freeze Milestone):** `CASEKG Gold-349 v1.1 + Augmentation v1.1 + 5-Fold 4-Tier Benchmark`
- **Ngày chốt báo cáo:** 13/12/2026
- **Trạng thái kiểm chứng mã nguồn gốc:** `479/479` tệp lõi nguyên vẹn (`seal_code_layout.py`: `0 mismatches`)
- **Phạm vi đa ngành:** Trí tuệ Nhân tạo / Xử lý Ngôn ngữ Tự nhiên Y sinh (Clinical NLP) + Kỹ thuật Đồ thị Tri thức (Biomedical Knowledge Graph) + Thẩm định Chuyên môn Y khoa (Team Y).

---

## TÓM TẮT (ABSTRACT)

Đau thắt lưng (*Low Back Pain — LBP*) là một trong những nguyên nhân phổ biến nhất dẫn đến thăm khám lâm sàng, tuy nhiên việc phân biệt sớm giữa nhóm nguyên nhân cơ học lành tính (`MECHANICAL`) với các nhóm nguyên nhân **"cờ đỏ" tối khẩn cấp** (`NEOPLASTIC` — u/ung thư cột sống, `INFECTIOUS` — nhiễm trùng/áp-xe cột sống) cũng như các nhóm nguyên nhân hiếm (`INFLAMMATORY`, `METABOLIC`, `REFERRED_PAIN`) trước khi có kết quả giải phẫu bệnh gặp nhiều thách thức do mất cân bằng dữ liệu cực đoan và độ phức tạp ngữ nghĩa của bệnh án tự do.

Trong đồ án đa ngành này, nhóm nghiên cứu triển khai và đánh giá toàn diện hệ thống **CASEKG** trên tập **349 ca bệnh án lâm sàng đã được bác sĩ thẩm định tường minh (Clinician-Adjudicated Gold v1.1)** với cơ chế chống rò rỉ hậu chẩn đoán nghiêm ngặt (`stage_two_scope.assert_scope`) và phân tách cụm bệnh nhân/công bố (`348` cụm `lineage_group_id` độc lập qua 5-Fold `StratifiedGroupKFold`). Kiến trúc hệ thống gồm 4 tầng: (1) Định tuyến phân đoạn lâm sàng không cần tiêu đề (`ContentSectionRouter`, 8 sections), (2) Khai thác bằng chứng có cấu trúc kết hợp Đồ thị Tri thức DuckDB (`8` bảng từ `HP/MONDO/SYMP/UBERON/MAXO`), mô hình `SapBERT-ORBIT` và chỉ mục FAISS, (3) Tăng cường dữ liệu bảo toàn 100% tọa độ thực thể và chống rò rỉ nhãn theo từng mã `CURIE` đơn trị (`src/casekg/augmentation/`), và (4) Hội đồng mô hình lai `ObservationEvidenceDiagnosis` kết hợp hiệu chuẩn xác suất bảo toàn thứ hạng (*Temperature Scaling*) và ngưỡng an toàn cờ đỏ tối ưu Pareto.

Kết quả thực nghiệm 4 bậc Ablation trên toàn bộ 349 ca Out-of-Fold chứng minh hiệu quả vượt trội có ý nghĩa thống kê ($p = 0.0010$, OOF Paired Bootstrap 1.000 lần):
- **`Overall 6-Family Macro-F1`** tăng từ **`0.4080`** (`Tier 1: Frozen Text Only`) lên **`0.5435`** (`Tier 3b`) và **`0.5366`** (`Tier 4`, **+12.86%** so với Baseline).
- **`Rare-3 Macro-F1`** (`INFLAMMATORY`, `METABOLIC`, `REFERRED_PAIN`) tăng **gấp 8.9 lần**, từ **`0.0370`** lên **`0.3293`**, mở khóa hoàn toàn khả năng nhận diện hai lớp cực hiếm `METABOLIC` (`0.0000` $\rightarrow$ `0.3810`) và `REFERRED_PAIN` (`0.0000` $\rightarrow$ `0.2222`).
- **`Top-2 Accuracy`** đạt **`89.97%`** (`314/349` ca), phù hợp cho vai trò danh sách gợi ý chẩn đoán phân biệt hỗ trợ bác sĩ.
- **`Tier 4` đạt chuẩn Hiệu chuẩn & An toàn Lâm sàng:** Kéo sai số hiệu chuẩn **`Top-1 ECE`** từ `0.1656` xuống **`0.0249`** ($\le 0.05$, giảm **6.65 lần**), đẩy độ nhạy phát hiện cờ đỏ **`Red-Flag Critical Sensitivity`** lên **`93.33%`** (`196/210` ca nguy hiểm được cảnh báo kịp thời, giảm số ca bỏ sót xuống thấp nhất là `14` ca), đồng thời đạt độ đặc hiệu lớp không cờ đỏ **`97.22%`**.
- **Hiệu năng vận hành thực tế:** Suy luận thuần CPU trung bình chỉ **`30.69 ms/bệnh án`** với bộ nhớ đỉnh **`148.89 MB RAM`**, sẵn sàng triển khai nội bộ (*on-premise*) tại bệnh viện mà không cần GPU đắt tiền hay gửi dữ liệu bệnh nhân ra đám mây.

---

## CHƯƠNG 1. GIỚI THIỆU VÀ ĐẶT VẤN ĐỀ

### 1.1. Bối cảnh Lâm sàng & Bài toán Nghiên cứu
Trong thực hành y khoa, đau thắt lưng có thể bắt nguồn từ **6 nhóm bệnh nguyên (Etiology Families)** chính với mức độ khẩn cấp hoàn toàn khác nhau:
1. **`NEOPLASTIC` *(Cờ đỏ — Red-Flag)*:** U/ung thư cột sống, di căn cột sống, đa u tủy xương. Bỏ sót có thể gây chèn ép tủy dẫn đến liệt vĩnh viễn.
2. **`INFECTIOUS` *(Cờ đỏ — Red-Flag)*:** Viêm đĩa đệm đốt sống (*spondylodiscitis*), áp-xe ngoài màng cứng, lao cột sống (*Pott's disease*). Bỏ sót có thể gây nhiễm trùng huyết hoặc liệt nhanh.
3. **`MECHANICAL` *(Không cờ đỏ)*:** Thoát vị đĩa đệm, hẹp ống sống, trượt đốt sống, thoái hóa cơ học.
4. **`INFLAMMATORY` *(Lớp hiếm)*:** Viêm cột sống dính khớp, viêm khớp cột sống thể trục, gout/pseudogout cột sống.
5. **`METABOLIC` *(Lớp hiếm)*:** Loãng xương gãy xẹp đốt sống, nhuyễn xương, cường cận giáp, bệnh xương chuyển hóa.
6. **`REFERRED_PAIN` *(Lớp hiếm)*:** Đau quy chiếu từ cơ quan nội tạng/mạch máu ngoài cột sống (phình tách động mạch chủ bụng, tắc/sỏi niệu quản, hội chứng May-Thurner, nang giả tụy...).

### 1.2. Bốn Thách thức Kỹ thuật Cốt lõi
1. **Rò rỉ thông tin hậu chẩn đoán (Post-Diagnosis Leakage):** Báo cáo ca bệnh y khoa thường chứa kết quả sinh thiết mô bệnh học, phẫu thuật hoặc tên chẩn đoán cuối ở đoạn sau. Nếu không cắt lọc nghiêm ngặt về mốc *tiền chẩn đoán* (*prediction-time*), mô hình sẽ "ăn gian" từ khóa kết luận.
2. **Mất cân bằng lớp cực đoan (Extreme Long-Tail Imbalance):** Trên tập dữ liệu lâm sàng thật, tỷ lệ giữa lớp đa số (`NEOPLASTIC: 125`, `MECHANICAL: 102`, `INFECTIOUS: 85`) và lớp hiếm (`METABOLIC: 10`, `REFERRED_PAIN: 10`, `INFLAMMATORY: 17`) lên tới **12.5 : 1**, khiến các mô hình học máy thuần văn bản bị "mù hoàn toàn" trên lớp hiếm (`F1 = 0.0000`).
3. **Méo phân phối xác suất khi xử lý mất cân bằng (*Double-Weighting Distortion*):** Khi kết hợp tăng cường dữ liệu với đánh trọng số lớp (`class_weight="balanced"`), mô hình cải thiện độ phủ lớp hiếm nhưng xác suất dự đoán bị lệch nghiêm trọng (`Top-1 ECE > 0.16`), gây mất độ tin cậy cho bác sĩ.
4. **Chi phí sai lầm bất đối xứng (Asymmetric Clinical Cost):** Bỏ sót 1 ca ung thư/nhiễm trùng cột sống (`False Negative`) nguy hiểm hơn gấp nhiều lần so với báo động nhầm 1 ca đau cơ học (`False Positive`).

### 1.3. Mục tiêu và Đóng góp Chính của Đồ án
1. **Chuẩn hóa tập dữ liệu Vàng thẩm định đa ngành (`Gold-349 v1.1`):** Hợp nhất đối chiếu 3 biên bản thẩm định y khoa của Team Y với 519 ca bệnh, thiết lập cổng kiểm định chống lệch hàng (*Row-Drift Guard*) và đồng bộ lọc thời gian tiền chẩn đoán (`stage_two_scope.assert_scope`).
2. **Xây dựng gói Tăng cường Dữ liệu Lâm sàng chuẩn Ontology (`src/casekg/augmentation/`):** Thay thế đồng nghĩa đơn trị 1-1 theo mã `CURIE` (`HP/SYMP/UBERON/MAXO`), khóa 100% mã bệnh `MONDO` và 674 tên chẩn đoán đích, bảo toàn 100% tọa độ thực thể (`Zero-Drift`) và tái mã hóa đặc trưng thật cô lập theo từng fold.
3. **Thiết kế & Thực nghiệm 4 bậc Ablation chuẩn hóa (`5-Fold StratifiedGroupKFold`):** Chứng minh định lượng vai trò từng tầng (Text Only $\rightarrow$ CASEKG $\rightarrow$ +Ontology Aug $\rightarrow$ +Inner-CV Calibration & Pareto Red-Flag Safety) kèm kiểm định thống kê Bootstrap 1.000 lần và 5 ca phân tích giải thích có truy vết.
4. **Đảm bảo tính toàn vẹn & tái lập kỹ thuật:** Giữ nguyên 100% **479/479 tệp mã lõi gốc** (`seal_code_layout.py` = `0 mismatches`), đóng gói đầy đủ bộ unit tests và tài liệu bàn giao trên Git.

---

## CHƯƠNG 2. DỮ LIỆU VÀ QUY TRÌNH THẨM ĐỊNH Y KHOA (TEAM Y)

### 2.1. Quy trình Hợp nhất và Lọc Nhãn Vàng (`CLINICIAN_GOLD_MAPPING.jsonl` v1.1)
Từ tổng số **519 ca bệnh** trong kho dữ liệu tổng hợp (`CASEKG_DATA_AND_DISEASE_MAPPING.xlsx` gồm nguồn PMC Open Access và CUPCASE), đội ngũ Y khoa (Team Y) đã tiến hành rà soát lâm sàng qua 3 biên bản (`TEAM Y.pdf`, `TEAM Y (1).pdf`, `TEAM Y (2).pdf`). Hệ thống ánh xạ nhãn (`tools/ground_truth/export_clinician_gold_mapping.py`) áp dụng 5 quy tắc kiểm định chặt chẽ:

1. **Khóa kiểm tra tiêu đề chống lệch hàng (*Strict Title-Verification Gate*):** Phát hiện và cô lập 19 ca bị lệch chỉ số hàng trong `TEAM Y (2).pdf` sang phân tầng `IMPLICIT_KEEP_UNVERIFIED_461` (tuyệt đối không ghi đè nhãn sai theo số thứ tự).
2. **Quy tắc Gout/Pseudogout (Phụ lục 1 Team Y):** 4 ca bệnh tinh thể cột sống (`328, 329, 331, 342`) được chốt nhãn chính `INFLAMMATORY` kèm nhãn phụ chấp nhận được về mặt lâm sàng `secondary_acceptable_labels = ["MECHANICAL", "METABOLIC"]`.
3. **Loại bỏ tuyệt đối các ca nhiễu/xung đột:** Loại `13` ca đa cơ chế chưa ngã ngũ (`PENDING_CONFLICT`), `14` ca `NON_MSK`, `16` ca `NO_LBP`, `1` ca thiếu dữ liệu, và chặn `PMC11915062` do phát hiện rò rỉ tên bệnh đích (*"Stanford type A aortic dissection"*) ngay trong đoạn tiền chẩn đoán.
4. **Cổng lọc độ dài & rò rỉ thời gian:** Loại bỏ 37 ca quá ngắn (`< 100` từ) và loại bỏ hoàn toàn 46 ca `IMPLICIT_461` chưa thẩm định tường minh; đồng thời chạy bộ cắt tiền chẩn đoán `stage_two_scope.assert_scope` (cắt sạch dấu vết sinh thiết/phẫu thuật trên 36 ca bổ sung) để đảm bảo **349/349 ca đạt 0% temporal drift**.
5. **Chống rò rỉ theo cụm bệnh nhân/công bố:** Toàn bộ 349 ca được gom thành **348 cụm `lineage_group_id` độc lập** (`336` ca PMC + `13` ca CUPCASE).

### 2.2. Phân bố Tập Dữ liệu Chuẩn Cuối cùng (`Gold-349 v1.1`)

| Nhóm Bệnh Nguyên (Etiology Family) | Vai trò Lâm sàng | Số ca Gold ($\ge 100$ từ) | Tỷ lệ (%) | Số cụm `lineage_group_id` | Số ca/Validation Fold (5-Fold CV) |
|:---|:---|:---:|:---:|:---:|:---:|
| **`NEOPLASTIC`** | **Cờ đỏ (Red-Flag)** | **125** | 35.8% | 125 | 25 |
| **`MECHANICAL`** | Không cờ đỏ (Đa số) | **102** | 29.2% | 101 | 20–21 |
| **`INFECTIOUS`** | **Cờ đỏ (Red-Flag)** | **85** | 24.4% | 85 | 17 |
| **`INFLAMMATORY`** | Lớp hiếm (Rare-3) | **17** | 4.9% | 17 | 3–4 |
| **`METABOLIC`** | Lớp hiếm (Rare-3) | **10** | 2.9% | 10 | 2 |
| **`REFERRED_PAIN`** | Lớp hiếm (Rare-3) | **10** | 2.9% | 10 | 2 |
| **Tổng cộng** | **6 nhóm bệnh** | **349** | **100.0%** | **348** | **69–71 ca/fold** |

---

## CHƯƠNG 3. KIẾN TRÚC HỆ THỐNG VÀ PHƯƠNG PHÁP LUẬN (CASEKG)

### 3.1. Sơ đồ Kiến trúc Tổng thể End-to-End

```mermaid
flowchart TD
    A["Raw Clinical Case Report"] -->|"Temporal Scope Gate\n(stage_two_scope.assert_scope)"| B["Pre-Diagnosis Text\n(0% Post-Biopsy Leakage)"]
    B --> C["Stage 1: ContentSectionRouter\n(8 Clinical Sections, no headings)"]

    C --> D1["Stage 2A: Structured Clinical Evidence\nBASE (86d) + FACTS (167d)\n+ OBSERVATIONS (123d) + KNOWLEDGE (6d)"]
    C --> D2["Stage 2B: Orbit KG (DuckDB 8 Tables)\n& Dual FAISS + SapBERT-ORBIT\n-> SEMANTIC_POOLED (4,608d) + OBS_EV (664d)"]
    B --> D3["Stage 2C: Frozen Biomedical Encoders\nsapbert_base (768d) + sapbert_ontology (768d)\n+ Fold-local TF-IDF (2,000d)"]

    B --> E["5-Fold StratifiedGroupKFold\n(Grouped by lineage_group_id)"]
    E -->|"Train Fold Only (80%)"| F["Stage 3: CURIE SynonymSwapper\nRare-3 (INFL x2, META x3, REF x3)\n91 Variants -> Genuine Re-Extraction"]
    F --> G["Stage 4A: ObservationEvidenceDiagnosis\nLR + ShrinkageLDA/Centroid + HGB\n+ observation_mix(KNOWLEDGE)"]
    D1 --> G
    D2 --> G
    D3 --> G

    G -->|"Inner 4-Fold OOF"| H["Stage 4B: Tier 4 Post-Processing\n1. Rank-Preserving Temperature Scaling\n2. Pareto Red-Flag Safety Thresholds"]
    E -->|"Val Fold (20%, 100% Real)"| I["Auditable Output:\n6-Family Calib Probs + Red-Flag Alert\n+ Clause & HPO-MONDO Trace"]
    H --> I
```

### 3.2. Nhánh Hạ tầng Đồ thị Tri thức Offline: DuckDB $\rightarrow$ SapBERT-ORBIT $\rightarrow$ Dual FAISS
Hạ tầng tri thức của CASEKG (`src/casekg/scripts/knowledge/`) được xây dựng qua 3 tầng liên kết chặt chẽ:
1. **Đồ thị Tri thức Chuẩn hóa (`resources/kg/casekg_orbit.duckdb` — 8 bảng):** Tổng hợp 5 ontology y sinh (`HP`, `MONDO`, `SYMP`, `UBERON`, `MAXO`) gồm `kg_nodes` (**79.892** khái niệm `CURIE`), `kg_aliases` (**322.017** cụm đồng nghĩa bề mặt), `kg_edges` (**400.154** cạnh quan hệ như `has_phenotype`/`lacks_phenotype`), `kg_ancestor_paths` (**820.751** đường dẫn phân cấp cha–con), `kg_xrefs` (**216.432** mã tham chiếu chéo), `kg_root_traces` (**80.188**), `kg_clinical_family_seeds` (**42**) và `kg_clinical_family_memberships` (**9.247** ánh xạ mã bệnh `MONDO` về 6 nhóm bệnh LBP).
2. **Fine-tune `SapBERT-ORBIT` (`models/sapbert_ontology`):** Script `finetune_sapbert.py` trích xuất các cặp đồng nghĩa (`sapbert_synonym_train.jsonl`) và cặp quan hệ cạnh (`sapbert_relation_train.jsonl`) từ DuckDB để tinh chỉnh mô hình nền `models/sapbert_base` với 3 hàm mất mát kết hợp (*Synonym Contrastive + Hard-Negative + KG Relation Loss*).
3. **Chỉ mục Vector Kép FAISS (`resources/vector_database/`):** Dùng `models/sapbert_ontology` mã hóa tạo 2 chỉ mục `surface_index.faiss` (322k cụm đồng nghĩa) và `concept_index.faiss` (79.9k tâm cụm khái niệm), phục vụ `OrbitLinker` ánh xạ chính xác các cụm từ lâm sàng ngắn sang mã `CURIE` và dựng bằng chứng truy vết. *(Trên 41 ca bổ sung và 91 biến thể tăng cường mới trích xuất trong môi trường Windows Python 3.12 không có `faiss-cpu`, hệ thống sử dụng `DuckDBOntologyExtractor` tra khớp trực tiếp 8 bảng DuckDB kết hợp nhúng ngữ nghĩa đầy đủ qua `models/sapbert_ontology` và `models/sapbert_base`).*

### 3.3. Chi tiết 4 Giai đoạn của Pipeline Chẩn đoán
1. **Stage 1 — Phân đoạn Lâm sàng (`ContentSectionRouter`):** Tách bệnh án thành mệnh đề (`units`) và phân loại vào **8 nhãn section chuẩn** (`ADMINISTRATIVE_DEMOGRAPHIC`, `PAST_MEDICAL_HISTORY`, `PRESENTING_SYMPTOMS`, `EXAMINATION_INVESTIGATION`, `DIAGNOSTIC_ASSESSMENT`, `TREATMENT_MEDICATION`, `FOLLOW_UP_OUTCOME`, `OTHER_REVIEW`) bằng đặc trưng từ vựng + diễn ngôn + vai trò ontology mà không phụ thuộc tiêu đề mục.
2. **Stage 2 — Khai thác 7 Khối Đặc trưng Có Cấu trúc & Ngữ nghĩa (`GOLD_349_FEATURE_BANKS.npz`):**
   - `BASE (86d)`: Phân bố 8 section + tóm tắt trạng thái **90 câu hỏi bằng chứng lâm sàng** (`config/lbp_evidence_questions.json`) theo 6 nhóm bệnh.
   - `FACTS (167d)`: `55` triệu chứng lâm sàng (`OBSERVED/DENIED`), `13` yếu tố nguy cơ (`OBSERVED/DENIED`), `9` xét nghiệm theo khoảng tham chiếu (`CRP, ESR, WBC, URATE, CREATININE, CALCIUM, PHOSPHATE, VITAMIN_D, PTH` ở 3 mức `HIGH/LOW/NORMAL`), và `4` cờ tuổi.
   - `OBSERVATIONS (123d)` & `KNOWLEDGE (6d)`: `27` quan sát lâm sàng × `4` kênh khẳng định (`OBSERVED, DENIED, HISTORY, UNCERTAIN`), `5` cờ số học/tuổi, `10` quan hệ đồng xuất hiện (`REL::spinal_mass`, `REL::destructive_mass`, `REL::fracture_with_fragility`...) cùng vector điểm hỗ trợ phân biệt `KNOWLEDGE (6d)`.
   - `SEMANTIC_POOLED (4.608d)` & `OBSERVED_EVIDENCE (664d)`: 6 kênh pooling SapBERT đồ thị ngữ nghĩa và bằng chứng đường dẫn KG.
   - **Frozen Biomedical Document Embeddings (`2 × 768d`) + Fold-local `TF-IDF (2.000d)`:** Sử dụng 2 encoder đóng băng định dạng `safetensors` là **`models/sapbert_base`** (PubMedBERT-fulltext SapBERT) và **`models/sapbert_ontology`** (Orbit-SapBERT).
3. **Stage 3 — Tăng cường Dữ liệu Chuẩn Khái niệm (`src/casekg/augmentation/`):**
   - Xây dựng từ điển `lbp_synonym_dictionary.json` (v2.0: **1.110 khái niệm**, **4.702 lookup keys đơn trị**, chỉ thuộc `HP/SYMP/UBERON/MAXO`, loại 100% `MONDO` và 674 tên bệnh đích).
   - `SpanHydrator` quy đổi tọa độ về toàn văn bản (khớp 100%), khóa bảo vệ thực thể nhạy cảm; `SynonymSwapper` (`swap_prob=0.55`, tối đa 8 cụm/ca) áp dụng bộ lọc chống mã hệ thống/tiền tố Latin và cập nhật **Delta Offset Tracking** đảm bảo `Zero-Drift` (pass 6/6 unit tests bất biến).
   - Chỉ tăng cường **3 lớp hiếm trong tập Train** (`INFLAMMATORY ×2`, `METABOLIC ×3`, `REFERRED_PAIN ×3` $\rightarrow$ **91 biến thể độc nhất**), **tái mã hóa đặc trưng thật 100%** (`min SapBERT L2 diff = 0.0043 > 0`), và khóa cô lập theo fold bằng `select_fold_variants()`.
4. **Stage 4 — Hội đồng `ObservationEvidenceDiagnosis`, Hiệu chuẩn & Ngưỡng An toàn Cờ đỏ:**
   - Chuẩn hóa đặc trưng cấu trúc bằng **Max-Abs Floor Scaling** (`scale = max(|x|, 0.05)`) và chọn lọc cột bằng **Fisher F-ratio (`select_extra`)** hoàn toàn bên trong từng Train fold.
   - Tổ hợp 3 chuyên gia: **`LogisticRegression` (L2)** + **Native CASEKG Gaussian Ensemble** (`3 ShrinkageLDA + 2 ShrunkenCentroid` trên 150 đặc trưng cấu trúc) + **`HistGradientBoosting`**, sau đó trộn tuyến tính với tiên nghiệm tri thức `KNOWLEDGE (6d)` qua `observation_mix`.
   - **`Tier 4` (Hậu xử lý chỉ fit trên Inner 4-Fold OOF của tập Train):**
     - *Rank-Preserving Temperature Scaling:* Tối ưu $T \in [0.40, 2.80]$ (kết quả $T \in [0.51, 0.68]$) giúp kéo `Top-1 ECE <= 0.05` mà **bảo toàn 100% `argmax` và `Rare-3 F1`**.
     - *Pareto Cost-Sensitive Safety Thresholds:* Nâng cảnh báo các ca `MECHANICAL` vùng biên có nguy cơ cờ đỏ cao ($p_{\text{NEO}} \ge \tau_{\text{NEO}}$, $p_{\text{INF}} \ge \tau_{\text{INF}}$, hoặc $p_{\text{NEO}} + p_{\text{INF}} \ge \tau_{\text{redflag}}$) sang `NEOPLASTIC`/`INFECTIOUS`, đồng thời khóa bảo vệ các ca thuộc 3 lớp hiếm để không làm giảm `Rare-3 F1`.

---

## CHƯƠNG 4. THỰC NGHIỆM VÀ KẾT QUẢ ĐÁNH GIÁ

### 4.1. Thiết kế Thực nghiệm & Bộ Chỉ số Chuẩn
- **Giao thức kiểm định:** 5-Fold `StratifiedGroupKFold` gom nhóm tuyệt đối theo `lineage_group_id` (0% rò rỉ dữ liệu xuyên fold). Mọi bước chuẩn hóa, chọn lọc đặc trưng, tăng cường, hiệu chuẩn và tinh chỉnh ngưỡng đều nằm hoàn toàn bên trong Train fold (thông qua Inner 4-Fold `StratifiedGroupKFold`).
- **Ước lượng khoảng tin cậy & Kiểm định giả thuyết:** 95% CI qua **Stratified Non-parametric Bootstrap (1.000 lần)**; kiểm định ý nghĩa thống kê bằng **Two-Sided OOF Paired Stratified Bootstrap Difference Test (1.000 lần)** trên toàn bộ 349 ca so với `Tier 1`.

### 4.2. Bảng Kết quả Tổng hợp 4-Tier Ablation (Bảng Chính Báo cáo)

#### Bảng 4.1: So sánh Hiệu năng Tổng thể, Hiệu chuẩn và An toàn Lâm sàng (`Mean [95% CI]`)

| Bậc Mô hình (Model Tier) | Overall Macro-F1 [95% CI] | Rare-3 Macro-F1 [95% CI] | Top-1 Acc | Top-2 Acc | Balanced Acc | Multi-class MCC | Macro-AP | Top-1 ECE $\downarrow$ | Brier $\downarrow$ | Red-Flag Sens ($N=210$) | Red-Flag FN $\downarrow$ | $p$-value (vs T1) | CPU Latency |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Tier 1: Frozen Text Only** | 0.4080 [0.3748, 0.4497] | 0.0370 [0.0000, 0.1000] | **0.7393** | 0.8596 | 0.4210 | **0.6287** | **0.6557** | 0.0912 | 0.4006 | 0.9286 | 15 | Baseline | 2.46 ms |
| **Tier 2: CASEKG Core** | 0.5012 [0.4303, 0.5675] | 0.2459 [0.1150, 0.3667] | 0.7221 | 0.8911 | 0.4883 | 0.6078 | 0.6029 | 0.0938 | 0.3935 | 0.9000 | 21 | **0.0270** | 28.43 ms |
| **Tier 3a: + Aug (Unweighted)** | 0.5265 [0.4430, 0.6050] | 0.2971 [0.1436, 0.4395] | 0.7221 | 0.8825 | 0.5039 | 0.6087 | 0.6170 | 0.0846 | 0.4003 | 0.9000 | 21 | **0.0070** | 34.40 ms |
| **Tier 3b: + Aug (`balanced`)** | **0.5435** [0.4631, 0.6168] | **0.3293** [0.1757, 0.4658] | 0.7192 | **0.8997** | **0.5336** | 0.6088 | 0.6168 | 0.1656 | 0.4278 | 0.8857 | 24 | **0.0010** | 30.64 ms |
| **Tier 4: + Calib & Pareto Safe *(Đề xuất)*** | 0.5366 [0.4534, 0.6117] | **0.3293** [0.1757, 0.4658] | 0.7077 | **0.8997** | 0.5268 | 0.5948 | 0.6207 | **0.0249** | **0.3884** | **0.9333** | **14** | **0.0010** | 30.69 ms |

#### Bảng 4.2: Phân rã F1-Score theo Từng Nhóm Bệnh Nguyên (6 Families)

| Bậc Mô hình | `MECHANICAL` ($n=102$) | `NEOPLASTIC` ($n=125$) | `INFECTIOUS` ($n=85$) | `INFLAMMATORY` ($n=17$) | `METABOLIC` ($n=10$) | `REFERRED_PAIN` ($n=10$) | Non-Critical Specificity | Exact Critical Sens (FN) |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Tier 1: Frozen Text Only** | **0.7926** | 0.7715 | **0.7727** | 0.1111 | 0.0000 | 0.0000 | 0.9706 | **0.8143** (39) |
| **Tier 2: CASEKG Core** | 0.7440 | 0.7698 | 0.7558 | **0.3846** | 0.3529 | 0.0000 | 0.9650 | 0.7952 (43) |
| **Tier 3a: + Aug (Unweighted)** | 0.7393 | 0.7722 | 0.7558 | **0.3846** | 0.3529 | 0.1538 | 0.9612 | 0.7857 (45) |
| **Tier 3b: + Aug (`balanced`)** | 0.7299 | **0.7760** | 0.7674 | **0.3846** | **0.3810** | **0.2222** | 0.9550 | 0.7762 (47) |
| **Tier 4: + Calib & Pareto Safe** | 0.7213 | 0.7566 | 0.7541 | **0.3846** | **0.3810** | **0.2222** | **0.9722** | 0.8095 (40) |

### 4.3. Phân tích Chuyên sâu Các Phát hiện Thực nghiệm
1. **Đóng góp tịnh tiến có ý nghĩa thống kê ($p = 0.027 \rightarrow 0.007 \rightarrow 0.001$):**
   - `Tier 1` tuy đạt `Top-1 Accuracy = 73.93%` nhưng thực chất bị chi phối bởi lớp đa số (*majority-class dominance*), dẫn đến **sai trắng 0%** trên `METABOLIC` và `REFERRED_PAIN` (`Rare-3 F1 = 0.0370`).
   - Đưa Đồ thị Quan sát & Tri thức (`Tier 2`) kéo `INFLAMMATORY` lên `0.3846` và `METABOLIC` lên `0.3529` (`Rare-3 F1` tăng **6.6 lần** lên `0.2459`).
   - Bổ sung Ontology Synonym Swapping tái mã hóa thật (`Tier 3a/3b`) phá vỡ ngưỡng sụp đổ mẫu ở **`REFERRED_PAIN` (`0.0000` $\rightarrow$ `0.2222`)**, đưa `Rare-3 F1` lên **`0.3293`** (gấp **8.9 lần** Baseline) và `Top-2 Accuracy` lên **`89.97%`**.
2. **Phát hiện định lượng về *Double-Weighting Calibration Distortion* (`Tier 3a` vs `Tier 3b`) và giải pháp `Tier 4`:**
   - Kết hợp Augmentation với `class_weight="balanced"` (`Tier 3b`) đạt đỉnh `Overall Macro-F1 = 0.5435`, nhưng làm **`Top-1 ECE` phình gần gấp đôi** (`0.0846` $\rightarrow$ `0.1656`) và số ca bỏ lọt cờ đỏ tăng lên `24`.
   - **`Tier 4`** giải quyết triệt để: Temperature Scaling kéo `Top-1 ECE` giảm **6.65 lần** xuống **`0.0249`** (và `Brier = 0.3884` tốt nhất toàn bảng), còn Pareto Safety Threshold cắt giảm `Red-Flag FN` từ `24` xuống **`14/210` (`Red-Flag Sens = 93.33%`)** mà **không mất 0.0000 điểm nào trên `Rare-3 F1 = 0.3293`**.

---

## CHƯƠNG 5. PHÂN TÍCH ĐỊNH TÍNH VÀ KHẢ NĂNG GIẢI THÍCH LÂM SÀNG

### 5.1. Ca Bệnh Minh họa Toàn trình (`PMC9631603` — Độ tự tin cao nhất `99.69%`)
- **Bệnh án:** Nữ 67 tuổi (Lebanon), đau thắt lưng cấp 3 tuần lan xuống chân, yếu chi dưới, ra mồ hôi đêm, không sốt hiện tại nhưng có đợt sốt 1 tháng trước, không chấn thương, tiền sử mổ thoát vị đĩa đệm L4–L5 4 năm trước, có sử dụng sữa chưa tiệt trùng (vùng dịch tễ *Brucella*).
- **Xử lý thông minh của CASEKG `Tier 4`:**
  - *Vượt bẫy nhiễu cơ học:* Gắn *"disc herniation ... 4 years ago"* vào kênh quá khứ **`OBS::disc_structural::HISTORY`** (`PAST_MEDICAL_HISTORY`) $\rightarrow$ **không đoán nhầm `MECHANICAL`**.
  - *Tách phủ định & hiện hữu:* **`OBS::trauma::DENIED`**, **`OBS::fever::DENIED`** (hiện tại) vs **`OBS::fever::OBSERVED`** (1 tháng trước).
  - *Bắt tín hiệu dịch tễ & đường dẫn KG:* **`RISK::unpasteurized_exposure::OBSERVED`**, **`OBS::infection_history::OBSERVED`**, `AGE::GE65`, và đường dẫn `HP:0007340 (lower extremity weakness) -> HP:0001324 -> MONDO:0000336 / MONDO:0005812` (`INFECTIOUS`).
- **Kết quả:** Dự đoán **`INFECTIOUS` (`99.69%`, RED-FLAG = TRUE)** khớp 100% với chẩn đoán thật (*Noncontiguous multifocal Brucella spondylodiscitis with paravertebral abscess*).

### 5.2. Tổng hợp 5 Ca Cứu nguy Tiêu biểu (`Tier 1` sai $\rightarrow$ `Tier 4` đúng)
Trích xuất tự động từ [qualitative_case_studies.json](file:///c:/Users/LEGION/Desktop/BKUni/NCKH/results/gold_5fold_retrain/qualitative_case_studies.json):

| Mã ca (PMID) | Chẩn đoán thật | `Tier 1` đoán sai | `Tier 4` đoán đúng (Xác suất) | Bằng chứng Truy vết Quyết định của CASEKG |
|:---|:---|:---|:---|:---|
| `PMC8675570` (`34956761`) | **`REFERRED_PAIN`** *(Tắc niệu quản 2 bên)* | `INFECTIOUS` (0.34) | **`REFERRED_PAIN` (0.6229)** | `OBS::urinary_abdominal::OBSERVED` (*hydronephrosis*), `OBS::extraspinal_site::OBSERVED` (*pelvis*), `Q2.1` (*non-radiating lumbar back pain*). |
| `PMC7676963` (`33274090`) | **`METABOLIC`** *(Loãng xương thai kỳ PLO)* | `MECHANICAL` (0.59) | **`METABOLIC` (0.8573)** | `OBS::postpartum_lactation::OBSERVED`, `OBS::bone_fragility::OBSERVED`, `OBS::fracture_collapse::OBSERVED`, đường dẫn HPOA `MONDO` chuyển hóa. |
| `PMC7145379` (`32280574`) | **`NEOPLASTIC`** *(U chóp tủy sống)* | `MECHANICAL` (0.61 — *bỏ sót cờ đỏ!*) | **`NEOPLASTIC` (0.8800)** | `OBS::space_occupying::OBSERVED` (*tumor*), `OBS::progression::OBSERVED`, `REL::spinal_mass`, đường dẫn `HP:0003676 -> MONDO` ung thư. |
| `PMC5771369` (`29387328`) | **`INFLAMMATORY`** *(Sarcoidosis & SpA)* | `INFECTIOUS` (0.36) | **`INFLAMMATORY` (0.9134)** | `OBS::axial_inflammatory::OBSERVED` (*morning stiffness*), `OBS::immune_manifestation::OBSERVED` (*uveitis*), `Q13.3` (*bilateral sacroiliitis*). |
| `PMC11870242` (`39946936`) | **`INFECTIOUS`** *(Lao cột sống Pott)* | `NEOPLASTIC` (0.65) | **`INFECTIOUS` (0.6708)** | Đường dẫn `HP:0003419 -> MONDO:0001972 / MONDO:0020501` (`INFECTIOUS`), `OBS::urinary_abdominal`, `Q2.1/Q5.6/Q10.3`. |

---

## CHƯƠNG 6. HẠN CHẾ VÀ HƯỚNG PHÁT TRIỂN

### 6.1. Các Hạn chế Hiện tại (Đánh giá Trung thực)
1. **Độ phủ KG còn thưa cho nhóm `REFERRED_PAIN`:** Đồ thị HPO/MONDO hiện thiên mạnh về bệnh lý cột sống nên khi trộn đồng nhất với nhánh văn bản, `Per_Class_AP` của `REFERRED_PAIN` giảm từ `0.6090` (`Tier 1`) xuống `0.1949` (`Tier 2`) và `0.2833` (`Tier 4`).
2. **Nhầm lẫn chéo giữa 2 nhóm cờ đỏ `NEOPLASTIC` $\leftrightarrow$ `INFECTIOUS`:** Chiếm **26/40 ca (65%)** tổng số lỗi `Exact Critical FN` ở `Tier 4`, phản ánh sự tương đồng thực tế giữa lao/viêm đĩa đệm cột sống và di căn cột sống trước khi có sinh thiết/cấy vi sinh.
3. **Cỡ mẫu lớp hiếm còn nhỏ và thiếu kiểm định ngoại suy EHR:** Hai lớp `METABOLIC` và `REFERRED_PAIN` mới có 10 ca (2 ca/Validation fold), và toàn bộ 349 ca đến từ báo cáo ca bệnh xuất bản (PMC/CUPCASE), chưa có tập kiểm định độc lập từ hồ sơ bệnh án điện tử (EHR) bệnh viện.
4. **Mới kích hoạt 1 kỹ thuật Augmentation & chưa đối chứng trực tiếp LLM:** Kết quả hiện tại mới dùng duy nhất `Single-CURIE Synonym Swapping` và chưa chạy bảng so sánh cùng tập 349 ca với các mô hình LLM y khoa (như `MedGemma-4B-IT`).

### 6.2. Hướng Phát triển Tiếp theo (Giai đoạn Mở rộng Bài báo Quốc tế)
1. **Class-Adaptive KG Gating & Rút gọn Ngưỡng An toàn 1 Tham số:** Học trọng số trộn KG riêng theo từng nhóm bệnh trên inner-CV để không làm loãng tín hiệu `REFERRED_PAIN`, đồng thời giảm độ dao động ngưỡng giữa các fold.
2. **Tăng cường Dữ liệu Đa kỹ thuật (Multi-Technique Augmentation v2.0):** Kết hợp `Synonym Swapping` + `Entity-Masked Clinical Paraphrasing` (`paraphrase_config.json`) + `Section-Aware Boilerplate Dropout` + `Train-Only Feature-Space Manifold Mixup` cho 3 lớp hiếm.
3. **Chạy Baseline Đối chứng LLM (`google/medgemma-4b-it` 4-bit trên RTX 4060):** Dùng kỹ thuật *Logit-Constrained 6-Way Scoring* trên đúng 349 ca Gold để đối chứng trực diện cả về `Macro-F1`, `Top-1 ECE`, `Red-Flag Sens`, tốc độ suy luận và chi phí triển khai.
4. **Hoàn thiện Thẩm định Lâm sàng 40 mẫu Audit & Mở rộng `REFERRED_PAIN`:** Tổng hợp điểm chấm 40 mẫu đối chiếu (`results/augmentation/v1/CLINICAL_AUDIT_40_SAMPLES.md`) và duyệt thêm 26 ca ứng viên `REFERRED_PAIN` (`results/ground_truth/TEAM_Y_REFERRED_PAIN_FAST_REVIEW.xlsx`).

---

## PHỤ LỤC: DANH MỤC TỆP KIỂM CHỨNG VÀ TÁI LẬP TRONG REPOSITORY

| Thành phần | Đường dẫn tệp trong Repository | Ghi chú kiểm chứng |
|:---|:---|:---|
| Kiểm chứng toàn vẹn mã lõi | `tools/maintenance/seal_code_layout.py` | `{"files": 479, "mismatches": []}` |
| Nhãn Vàng thẩm định Team Y | `results/ground_truth/CLINICIAN_GOLD_MAPPING.jsonl`, `MANIFEST.json` | Phiên bản `v1.1` (349 ca Gold sạch) |
| Gói Tăng cường Dữ liệu | `src/casekg/augmentation/`, `resources/augmentation/lbp_synonym_dictionary.json` | 6/6 unit tests pass (`test_casekg_augmentation.py`) |
| Script Trích xuất & Thực nghiệm | `tools/experiments/extract_gold_349_features.py`, `run_gold_5fold_retrain.py` | 5-Fold `StratifiedGroupKFold`, 1.000 Bootstrap |
| Kết quả Định lượng & Định tính | `results/gold_5fold_retrain/benchmark_summary.json`, `paper_results_table.md`, `qualitative_case_studies.json` | Đầy đủ OOF predictions, 95% CI, $p$-value, SHA-256 |
| Tài liệu Kỹ thuật & Ví dụ | `docs/PAPER_ARCHITECTURE_GUIDE.md`, `docs/CASEKG_INFERENCE_WALKTHROUGH_EXAMPLE.md` | Đã push lên nhánh `main` GitHub |
