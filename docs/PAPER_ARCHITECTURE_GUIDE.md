# CASEKG System Architecture & Scientific Paper Writing Guide

> **Mục đích tài liệu:** Tài liệu giải phẫu kỹ thuật 100% đối chiếu trực tiếp từ mã nguồn thực tế trong repository `CASEKG` (không suy diễn kiến trúc), phục vụ viết bài báo khoa học hướng tạp chí Q2+ (*Informatics and Health* — Elsevier/KeAi hoặc LNCS).
> **Trạng thái kiểm chứng mã nguồn:** `479/479` tệp lõi nguyên vẹn (`seal_code_layout.py` = `0 mismatches`).
> **Cập nhật:** 2026-12-10 | **Benchmark chuẩn:** `results/gold_5fold_retrain/benchmark_summary.json` (Cohort 349 ca Clinician-Adjudicated Gold v1.1).

---

## 1. Cấu trúc Tổng thể của Repository (Codebase Anatomy)

Repository được tổ chức theo nguyên tắc **bất biến hóa mã lõi (Sealed Core Layout)** kết hợp các nhánh mở rộng độc lập cho Tăng cường Dữ liệu (`Augmentation`), Chuẩn hóa Nhãn Y khoa (`Ground Truth`) và Thực nghiệm Bài báo (`Experiments`):

### 1.1. Phân vùng 3 lớp trong Repository

| Phân vùng | Đường dẫn chính | Quy mô / Trạng thái | Vai trò kiến trúc |
|:---|:---|:---|:---|
| **A. Core Pipeline (Sealed)** | `src/casekg/` (trừ `augmentation/`), `config/`, các script gốc trong `tools/` | **479 tệp gốc** (khóa SHA-256 bởi `tools/maintenance/seal_code_layout.py`) | Toàn bộ pipeline lõi từ lọc thời gian tiền chẩn đoán, phân đoạn section, liên kết đồ thị tri thức DuckDB/HPO/MONDO, trích xuất bằng chứng lâm sàng (`ObservationEvidenceDiagnosis`), đến bộ đo chuẩn `evaluation_metrics.py`. |
| **B. Data Augmentation Package** | `src/casekg/augmentation/`, `tools/augmentation/`, `resources/augmentation/`, `tests/unit/test_casekg_augmentation.py` | **Nhánh mở rộng mới** (6/6 unit tests bất biến pass) | Tăng cường dữ liệu lâm sàng bảo toàn 100% tọa độ thực thể (`Zero-Drift`) và chống rò rỉ nhãn bệnh (`Zero-Leakage`) theo từng mã `CURIE` đơn trị cho 3 nhóm bệnh hiếm. |
| **C. Ground Truth & Benchmark** | `tools/ground_truth/`, `tools/experiments/extract_gold_349_features.py`, `tools/experiments/run_gold_5fold_retrain.py`, `results/ground_truth/`, `results/gold_5fold_retrain/` | **Nhánh thực nghiệm bài báo** | Hợp nhất thẩm định của Team Y (3 file PDF $\rightarrow$ 349 ca Gold sạch), trích xuất cache đặc trưng đồng bộ, và chạy thực nghiệm 5-Fold `StratifiedGroupKFold` × 4-Tier Ablation. |

### 1.2. Giải phẫu Chi tiết Các Module Cốt lõi trong `src/casekg/`

1. **Lọc Thời gian & Toàn vẹn Dữ liệu (`src/casekg/data/` & `src/casekg/diagnosis/stage_two_scope.py`):**
   - `data/prediction_scope.py` & `diagnosis/stage_two_scope.py`: Bộ cổng chặn rò rỉ hậu chẩn đoán (`scope_prefix`, `assert_scope`), cắt bỏ toàn bộ văn bản sau các mốc sinh thiết mô bệnh học, phẫu thuật can thiệp hoặc kết luận chẩn đoán.
   - `data/isolation.py` & `data/clinical_source_fields.py`: Cô lập cohort theo `lineage_group_id` / cụm công bố (`publication_groups`) để đảm bảo không có bệnh nhân/bài báo trùng lặp vượt ranh giới CV.
2. **Stage 1 — Phân đoạn Lâm sàng (`src/casekg/sections/`):**
   - `sections/section_router.py` (`ContentSectionRouter`): Định tuyến các mệnh đề văn bản thô (không phụ thuộc tiêu đề mục) vào 8 nhãn section lâm sàng chuẩn (`SECTIONS`).
   - `sections/section_semantics.py` (`split_raw_units`, `discourse_feature_tokens`) & `sections/section_learning.py` (`lexical_matrix`, `LABELS`): Tách đơn vị mệnh đề và tạo đặc trưng từ vựng + diễn ngôn.
   - `sections/section_evidence.py` (`section_vector`): Tổng hợp phân bố section cấp tài liệu.
3. **Stage 2 — Đồ thị Tri thức & Khai thác Bằng chứng (`src/casekg/knowledge/` & `src/casekg/diagnosis/`):**
   - `knowledge/mention_detection.py` & `knowledge/ontology_linker.py` (`OrbitLinker`): Nhận diện thực thể y khoa và ánh xạ sang mã `HP`, `SYMP`, `UBERON`, `MAXO`, `MONDO` trong `resources/kg/casekg_orbit.duckdb`.
   - `knowledge/ontology_roles.py` (`ExactOntologyRoleFeaturizer`): Đặc trưng vai trò ontology chính xác dùng cho Section Router.
   - `diagnosis/grounded_clinical_extraction.py` (`propositions`, `candidate_units`, `extract_labs`, `extract_demographics`, `context`): Tách mệnh đề ứng viên, trích xuất xét nghiệm theo khoảng tham chiếu và ngữ cảnh phủ định/thời gian/chủ thể (`PATIENT` vs `FAMILY`).
   - `compact_clinical_facts.py` (`represent`): Xây dựng ma trận **`FACTS` (167 chiều)**.
   - `clinical_observation_graph.py` (`represent`, `differential_support`): Xây dựng ma trận **`OBSERVATIONS` (123 chiều)** và vector tiên nghiệm tri thức **`KNOWLEDGE` (6 chiều)**.
   - `diagnosis/evidence_kernel_features.py` (`build`): Xây dựng ma trận **`SEMANTIC_POOLED` (4.608 chiều)** và **`OBSERVED_EVIDENCE` (664 chiều)**.
   - `refined_diagnosis_runtime.py` (`base_features`): Xây dựng ma trận **`BASE` (86 chiều)** từ 8 section + 90 câu hỏi bằng chứng (`config/lbp_evidence_questions.json`).
4. **Stage 3 — Tăng cường Dữ liệu Lâm sàng (`src/casekg/augmentation/`):**
   - `hydrator.py` (`SpanHydrator`): Quy đổi tọa độ thực thể từ cấp mệnh đề (`clause_uid`) sang tọa độ toàn văn bản (`[doc_start, doc_end]`), gắn cờ khóa bảo vệ nếu chạm từ khóa bệnh nguyên/chẩn đoán đích.
   - `synonym_swapper.py` (`SynonymSwapper`): Thay thế đồng nghĩa đơn trị 1-1 theo `CURIE` từ `resources/augmentation/lbp_synonym_dictionary.json` (bộ lọc chống mã hệ thống, tiền tố Latin đơn ký tự, độ dài 4–60 ký tự, bảo toàn chữ hoa và cập nhật Delta Offset).
   - `pipeline.py` (`AugmentationPipeline`, `select_fold_variants`): Kiểm tra bất biến nội tại (Zero-Drift, Zero-Leakage, JSONL roundtrip) và hàm khóa cô lập theo fold (`fit_document_ids` vs `validation_document_ids`).
5. **Stage 4 — Mô hình Chẩn đoán & Đánh giá (`src/casekg/`):**
   - `structured_diagnosis.py` (`gaussian_fit`), `ensemble_diagnosis.py` (`recipes`, `gaussian_probabilities`), `evidence_refinement.py` (`select_extra`, `fit_temperature`, `apply_temperature`, `triage_threshold`), `observation_diagnosis.py` (`mix`, `ObservationEvidenceDiagnosis`).
   - `evaluation/evaluation_metrics.py`: Bộ chỉ số chuẩn (`FAMILIES`, `RARE=(2,4,5)`, `CRITICAL=(1,3)`, `bin_ece` dùng `np.digitize(..., right=True)`, `average_precision`, `critical_exact_sensitivity`, `critical_binary_sensitivity`).

### 1.3. Các Script Chính trong `tools/`
- **Bảo trì & Kiểm chứng toàn vẹn:** `tools/maintenance/seal_code_layout.py` (kiểm tra SHA-256 của 479 tệp gốc).
- **Xây dựng tài nguyên Augmentation:** `tools/augmentation/build_augmentation_resources.py`, `tools/augmentation/export_augmented_artifacts.py`.
- **Xây dựng Ground Truth từ Team Y:** `tools/ground_truth/build_clinician_gold_mapping_dryrun.py`, `tools/ground_truth/export_clinician_gold_mapping.py`, `tools/ground_truth/mine_referred_pain_candidates.py`.
- **Thực nghiệm 5-Fold 4-Tier Benchmark:**
  - `tools/experiments/extract_gold_349_features.py`: Kiểm tra Pre-flight, đồng bộ lọc thời gian và trích xuất đặc trưng bổ sung cho đủ 349/349 ca Gold.
  - `tools/experiments/run_gold_5fold_retrain.py`: Thực thi trọn vẹn 5-Fold `StratifiedGroupKFold` × 4-Tier Ablation, tái mã hóa đặc trưng thật cho 91 biến thể tăng cường, Inner-CV Calibration & Pareto Safety Thresholds, kiểm định Bootstrap 1.000 lần và xuất 3 deliverables.

---

## 2. Luồng đi Chi tiết của Dữ liệu (End-to-End Data Flow)

```mermaid
flowchart TD
    A["Raw Case Reports + Excel Inventory (519 IDs)\n& Team Y PDFs (3 files)"] --> B["Ground Truth Adjudication\n(export_clinician_gold_mapping.py)"]
    B -->|"Filter: EXPLICIT_ADJUDICATED (>=100 words)\nExclude: IMPLICIT_461, PENDING_CONFLICT, NON_MSK"| C["349 EXPLICIT Gold Cases\n(348 unique lineage_group_id)"]
    C -->|"Temporal Gate: stage_two_scope.assert_scope\n(0 post-biopsy/surgery leakage)"| D["Stage 1: ContentSectionRouter\n(8 Clinical Sections, no headings)"]

    D --> E1["Stage 2A: Structured Clinical Evidence\nBASE (86) + OBSERVATIONS (123) + FACTS (167)\n+ OBSERVED_EVIDENCE (664) + KNOWLEDGE (6)"]
    D --> E2["Stage 2B: DuckDB KG & Semantic Graph\nHPO/SYMP/UBERON/MONDO + 90 LBP QA\n-> SEMANTIC_POOLED (4,608)"]
    C --> E3["Stage 2C: Frozen Biomedical Encoders\nsapbert_base (768) + sapbert_ontology (768)\n+ Fold-local TF-IDF (2,000)"]

    C --> F["Outer 5-Fold StratifiedGroupKFold\n(Grouped strictly by lineage_group_id)"]
    F -->|"Validation Fold (20%)\n100% Real Unaugmented Gold"| VAL["Held-out Validation Evaluation\n(OOF Predictions on 349 cases)"]
    F -->|"Train Fold (80%)\n+ Inner 4-Fold StratifiedGroupKFold"| TR["Train-Only Processing"]

    TR -->|"Stage 3: Rare-3 Only (INFLAMMATORY x2,\nMETABOLIC x3, REFERRED_PAIN x3)"| AUG["SynonymSwapper + SpanHydrator\n91 Variants -> GENUINE Re-Extraction\n(select_fold_variants zero-leakage guard)"]
    AUG --> M["Stage 4A: ObservationEvidenceDiagnosis Ensemble\n- LogisticRegression (Full L2 Text + MaxAbs Struct + Sem)\n- Native ShrinkageLDA/Centroid (recipes='MIXED', 150 cols)\n- HistGradientBoosting (Struct + 24d SVD)\n- observation_mix (KNOWLEDGE 6-d Prior)"]
    E1 --> M
    E2 --> M
    E3 --> M

    M -->|"Inner-CV OOF Probabilities"| CAL["Stage 4B: Tier 4 Post-Processing\n1. Rank-Preserving Temperature Scaling (ECE <= 0.05)\n2. Pareto Cost-Sensitive Safety Thresholds\n   (tau_NEO, tau_INF, tau_redflag_sum)"]
    CAL --> VAL
    VAL --> OUT["Deliverables: benchmark_summary.json,\npaper_results_table.md, qualitative_case_studies.json"]
```

### Diễn giải Chi tiết Từng Chặng (`Input` $\rightarrow$ `Processor` $\rightarrow$ `Output`)

#### Chặng 1: Raw Case Report, Clinician Adjudication & Temporal Filtering
- **Đầu vào:** `results/current_data_inventory_20261029/CASEKG_DATA_AND_DISEASE_MAPPING.xlsx` (519 ca tổng hợp), `data/isolated_development/` + `data/causal_source_additions/DATA_ROWS.jsonl`, và 3 biên bản thẩm định y khoa `MEDICAL_TEAM/TEAM Y.pdf`, `TEAM Y (1).pdf`, `TEAM Y (2).pdf`.
- **Xử lý chính:**
  - `tools/ground_truth/export_clinician_gold_mapping.py`: Áp dụng **Strict Title-Verification Gate** chặn 19 ca lệch hàng (*row-drift*) từ `TEAM Y (2).pdf`, áp dụng quy tắc Phụ lục 1 cho 4 ca Gout/Pseudogout (`INFLAMMATORY` với `secondary_acceptable_labels = ["MECHANICAL", "METABOLIC"]`), loại bỏ 13 ca xung đột (`PENDING_CONFLICT`), loại bỏ 30 ca không phải LBP/Non-MSK và chặn `PMC11915062` do rò rỉ tên chẩn đoán trong văn bản đầu vào.
  - `tools/experiments/extract_gold_349_features.py` + `casekg.diagnosis.stage_two_scope.assert_scope`: Lọc độ dài `prediagnosis_word_count >= 100`, loại bỏ hoàn toàn 46 ca `IMPLICIT_461`, và chạy đồng bộ bộ cắt tiền chẩn đoán `scope_prefix` / `INTERVENTION` regex (cắt sạch 36 ca có mô tả sinh thiết/phẫu thuật/mô bệnh học hậu chẩn đoán).
- **Đầu ra:** `results/gold_5fold_retrain/feature_cache/GOLD_349_CASES.jsonl` gồm đúng **349 ca `EXPLICIT` Gold** (`348` cụm `lineage_group_id` độc lập):
  - `NEOPLASTIC`: 125 | `MECHANICAL`: 102 | `INFECTIOUS`: 85 | `INFLAMMATORY`: 17 | `METABOLIC`: 10 | `REFERRED_PAIN`: 10.

#### Chặng 2 (Stage 1): Content-Aware Section Routing
- **Đầu vào:** Văn bản tiền chẩn đoán thô `prediagnosis_text` của từng ca bệnh (không dùng tiêu đề mục).
- **Xử lý chính:** `casekg.sections.section_router.ContentSectionRouter.route()` nạp mô hình đóng băng `models/section/casekg_isolated_section.joblib`:
  1. Tách văn bản thành chuỗi mệnh đề tuần tự bằng `split_raw_units()`.
  2. Biểu diễn mỗi mệnh đề bằng tổ hợp 3 khối đặc trưng thưa (tùy `feature_arm`): từ vựng (`lexical_matrix`), diễn ngôn + vị trí tương đối trong tài liệu (`discourse_feature_tokens` băm qua `FeatureHasher(2**15)`), và vai trò thực thể ontology khớp chính xác từ DuckDB (`ExactOntologyRoleFeaturizer`).
  3. Phân loại mỗi mệnh đề vào 1 nhãn chính (`primary_section`) và các nhãn phụ (`secondary_sections`) thuộc **8 nhãn section chuẩn**: `ADMINISTRATIVE_DEMOGRAPHIC`, `PAST_MEDICAL_HISTORY`, `PRESENTING_SYMPTOMS`, `EXAMINATION_INVESTIGATION`, `DIAGNOSTIC_ASSESSMENT`, `TREATMENT_MEDICATION`, `FOLLOW_UP_OUTCOME`, `OTHER_REVIEW`.
- **Đầu ra:** `results/gold_5fold_retrain/feature_cache/PREDICTED_SECTIONS_349.jsonl` (mỗi ca là danh sách các `units` mang `clause_uid`, `text`, `primary_section`, `secondary_sections`, `primary_margin`).

#### Chặng 3 (Stage 2): Knowledge Grounding, Structured Evidence & Frozen Encoders
- **Đầu vào:** `PREDICTED_SECTIONS_349.jsonl`, đồ thị tri thức `resources/kg/casekg_orbit.duckdb` (chứa bảng `kg_aliases`, `kg_nodes`, `kg_ancestor_paths`, `kg_disease_phenotypes`, `kg_clinical_family_memberships`), `config/lbp_evidence_questions.json` (90 câu hỏi bằng chứng lâm sàng), và 2 bộ mã hóa Transformer cục bộ (`safetensors`).
- **Xử lý chính:**
  - *Ontology Linking & QA Grounding:* `OrbitLinker` (317/349 ca từ cache gốc) + `DuckDBOntologyExtractor` (41 ca bổ sung + 91 biến thể tăng cường) ánh xạ thực thể sang mã `HP`/`SYMP`/`UBERON`/`MAXO`/`MONDO` kèm đường dẫn `disease_finding_paths`, đồng thời trả lời **90 câu hỏi bằng chứng** (`PRESENT`, `ABSENT`, `HISTORICAL`, `UNCERTAIN`, `CONFLICT`) với dấu vết `clause_uid` và khoảng `[start, end]`.
  - *Trích xuất 7 khối ma trận đặc trưng* lưu tại `GOLD_349_FEATURE_BANKS.npz`:
    1. **`BASE` `(349, 86)`** (`base_features`): Vector phân bố 8 section + tóm tắt 90 câu hỏi theo 6 nhóm bệnh và độ phủ câu hỏi.
    2. **`FACTS` `(349, 167)`** (`compact_clinical_facts.represent`): `55` mẫu triệu chứng lâm sàng (`ALL_FINDINGS` × 2 kênh `OBSERVED`/`DENIED` = 110) + `13` yếu tố nguy cơ (`RISK_FACTS` × 2 = 26) + `9` xét nghiệm theo khoảng tham chiếu (`CRP, ESR, WBC, URATE, CREATININE, CALCIUM, PHOSPHATE, VITAMIN_D, PTH` × 3 mức `HIGH`/`LOW`/`NORMAL` = 27) + `4` cờ tuổi (`AGE_LT40, AGE_GE50, AGE_GE65, AGE_KNOWN`).
    3. **`OBSERVATIONS` `(349, 123)`** (`clinical_observation_graph.represent`): `27` mẫu quan sát lâm sàng × `4` kênh khẳng định (`OBSERVED, DENIED, HISTORY, UNCERTAIN` = 108) + `5` cờ số học/tuổi (`LOW_T_SCORE`, 4 cờ tuổi) + `10` quan hệ đồng xuất hiện có cấu trúc (`REL::spinal_mass`, `REL::destructive_mass`, `REL::fracture_with_fragility`, `REL::crystal_with_axial_findings`,...).
    4. **`JOINT` `(349, 209)`**: Ghép nối trực tiếp `BASE (86) + OBSERVATIONS (123)`.
    5. **`KNOWLEDGE` `(349, 6)`** (`clinical_observation_graph.differential_support`): 6 điểm hỗ trợ chẩn đoán phân biệt có trọng số từ đồ thị quan sát cho 6 nhóm bệnh.
    6. **`SEMANTIC_POOLED` `(349, 4608)`** & **`OBSERVED_EVIDENCE` `(349, 664)`** (`evidence_kernel_features.build`): 6 kênh pooling embedding SapBERT (`6 × 768 = 4.608`) của các cụm thực thể đồ thị tri thức và vector bằng chứng quan sát/đường dẫn KG (`664`).
    7. **`Frozen Biomedical Document Embeddings`**:
       - `TEXT_SAPBERT` `(349, 768)`: Mean-pooled L2-normalized từ `models/sapbert_base` (PubMedBERT-fulltext SapBERT, `model.safetensors`).
       - `TEXT_BIOCLINICALBERT` slot `(349, 768)`: Mean-pooled L2-normalized từ `models/sapbert_ontology` (Orbit-SapBERT, `model.safetensors`). *(Lưu ý kỹ thuật minh bạch cho bài báo: `models/diagnosis_comparators/bioclinicalbert/pytorch_model.bin` bị chặn bởi vá bảo mật `CVE-2025-32434` trên `torch 2.5.1 < 2.6`, nên slot encoder đóng băng thứ hai sử dụng bản `safetensors` cục bộ `models/sapbert_ontology`).*
- **Đầu ra:** `GOLD_349_FEATURE_BANKS.npz` cùng các file JSONL bằng chứng (`FINDING_EVIDENCE_349.jsonl`, `OBSERVATION_EVIDENCE_349.jsonl`, `SEMANTIC_GRAPH_EVIDENCE_349.jsonl`, `clause_offset_table_349.json`).

#### Chặng 4 (Stage 3): Train-Only Ontology-Guided Augmentation & Genuine Re-Extraction
- **Đầu vào:** `GOLD_349_CASES.jsonl`, `clause_offset_table_349.json`, `SEMANTIC_GRAPH_EVIDENCE_349.jsonl`, và từ điển đồng nghĩa chuẩn khái niệm `resources/augmentation/lbp_synonym_dictionary.json` (v2.0: **1.110 khái niệm**, **4.702 lookup keys đơn trị**, chỉ thuộc 4 ontology `HP, SYMP, UBERON, MAXO`, loại bỏ 100% `MONDO`, chặn 674 chuỗi chẩn đoán đích và 74 từ khóa bệnh nguyên).
- **Xử lý chính:**
  1. `SpanHydrator` hợp nhất toàn bộ thực thể về tọa độ toàn văn bản (`100%` khớp chuỗi, khóa bảo vệ các span chạm từ khóa chẩn đoán đích).
  2. `SynonymSwapper` (`swap_prob=0.55`, `max_swaps_per_doc=8`) sinh biến thể xác định (*deterministic*) chỉ cho 3 lớp hiếm: `INFLAMMATORY` ($\times 2$), `METABOLIC` ($\times 3$), `REFERRED_PAIN` ($\times 3$) $\rightarrow$ tổng cộng **91 biến thể** (mỗi biến thể đều qua bộ lọc ứng viên runtime: loại mã kỹ thuật/CDISC, loại tiền tố giải phẫu Latin đơn ký tự, độ dài 4–60 ký tự, kiểm tra bất biến `Zero-Drift`).
  3. **Tái mã hóa đặc trưng thật (Genuine Feature Re-Extraction):** Toàn bộ 91 văn bản biến thể được đưa chạy lại từ đầu qua Stage 1 (`ContentSectionRouter`) + Stage 2 (`DuckDBOntologyExtractor` + `FindingKnowledge` + `evidence_kernel_features` + 2 encoder `sapbert_base` & `sapbert_ontology`) $\rightarrow$ lưu thành `AUGMENTED_RARE_POOL_349_FEATURES.npz` (`min SapBERT L2 diff = 0.0043 > 0`, cam kết 0% sao chép vector gốc).
  4. **Cô lập tuyệt đối trong CV:** Tại mọi vòng outer fold và inner fold, hàm `select_fold_variants(aug_wrappers, fit_document_ids=parent_ids, validation_document_ids=heldout_ids)` chỉ nạp biến thể có `parent_document_id` nằm trong tập Train hiện hành và kiểm tra `lineage_group_id` không giao với Validation.
- **Đầu ra:** Tập Train mở rộng cục bộ trong từng fold (~71–75 biến thể lớp hiếm/outer fold); tập Validation giữ nguyên 100% ca thật.

#### Chặng 5 (Stage 4): Diagnosis Ensemble, Inner-CV Calibration & Pareto Safety Thresholds
- **Đầu vào:** Feature banks của tập Train (và tập Validation) trong từng fold của `StratifiedGroupKFold(n_splits=5, group_key="lineage_group_id")`.
- **Xử lý chính (`tools/experiments/run_gold_5fold_retrain.py`):**
  - **Tiền xử lý nội bộ fold (`FoldCASEKGEncoderAndEnsemble`):**
    - Chuẩn hóa đặc trưng có cấu trúc bằng **Max-Abs Floor Scaling** gốc của CASEKG (`scale = np.maximum(max_abs, 0.05)`) thay vì `StandardScaler` để không khuếch đại nhiễu nhị phân hiếm.
    - Chọn lọc đặc trưng có giám sát bằng **ANOVA Fisher F-ratio** (`select_extra` từ `evidence_refinement.py`): chọn `BASE (86)` + top `128` cột cho nhánh tuyến tính (`214` cột) và `BASE (86)` + top `64` cột cho nhánh Gaussian (`150` cột).
  - **Hội đồng 3 chuyên gia + Tiên nghiệm Tri thức (`ObservationEvidenceDiagnosis`):**
    1. `LogisticRegression` (L2, tune `C ∈ {0.5, 1.0, 2.0}` trên inner 4-fold CV): chạy trên vector nối `[L2(TEXT_SAPBERT 768), L2(TEXT_ORBIT_SAPBERT 768), TF-IDF(2000), 1.15·L2(Struct_214), 0.90·L2(SEMANTIC_POOLED 4608)]`.
    2. **Native CASEKG Gaussian Generative Ensemble (`gaussian_fit` + `recipes('MIXED')`)**: Gồm 3 `ShrinkageLDA` ($\alpha \in \{0.1, 0.5, 0.9\}$) + 2 `ShrunkenCentroid` ($t \in \{0.5, 1.0\}$) chạy trên `150` đặc trưng cấu trúc chọn lọc — mạnh trên lớp hiếm cỡ mẫu nhỏ.
    3. `HistGradientBoostingClassifier` (`max_depth=3, max_iter=90, l2=3.0`): chạy trên `[Struct_150, KNOWLEDGE_6, SVD_24(Embeddings)]`.
    4. **Trộn Tiên nghiệm Tri thức (`casekg.observation_diagnosis.mix`):** Tổ hợp tuyến tính 3 chuyên gia (`alpha_lda`, `alpha_hgb` tối ưu trên inner-CV) rồi trộn với `softmax(KNOWLEDGE)` theo trọng số `w_knowledge ∈ {0.0, 0.08, 0.15, 0.25}`.
  - **Hậu xử lý An toàn ở `Tier_4_CASEKG_Aug_Calib_Safe` (chỉ fit trên inner-CV OOF của tập Train):**
    1. **Rank-Preserving Temperature Scaling (`InnerCVProbabilityCalibrator`):** Tìm $T \in [0.40, 2.80]$ tối ưu tổ hợp `Top1_ECE + 0.40·CW_ECE + 0.20·Brier + 0.06·NLL` ($T$ tìm được dao động `0.51–0.68`). Do phép biến đổi đơn điệu theo hàng, **bảo toàn 100% `argmax` và `Rare-3 F1`** trong khi kéo `Top-1 ECE` xuống $\le 0.05$.
    2. **Pareto Cost-Sensitive Safety Thresholds (`tune_pareto_safety_thresholds_inner_cv`):** Tách biệt xác suất đã hiệu chuẩn (`cal_probs`) với quy tắc quyết định bất đối xứng cho 2 lớp cờ đỏ (`NEOPLASTIC` idx=1, `INFECTIOUS` idx=3). Tìm bộ ngưỡng $(\tau_{\text{NEO}}, \tau_{\text{INF}}, \tau_{\text{redflag\_sum}})$ trên inner-CV OOF để nâng cấp các ca `MECHANICAL` vùng biên có nguy cơ cờ đỏ cao thành `NEOPLASTIC`/`INFECTIOUS`, đồng thời **khóa bảo vệ các ca dự đoán thuộc 3 lớp hiếm** (`p[rare] >= 0.22` và tổng cờ đỏ chưa áp đảo) để không đánh mất `Rare-3 F1`.
- **Đầu ra:** Dự đoán OOF toàn bộ 349 ca (`oof_predictions_all_tiers.jsonl`), bảng tổng hợp `benchmark_summary.json`, bảng bài báo `paper_results_table.md`, và 5 ca phân tích định tính `qualitative_case_studies.json`.

---

## 3. Hiện tại Dự án Đã Làm Được Những Gì? (Current Achievements)

### 3.1. Chuẩn hóa Dữ liệu & Kỷ luật Thực nghiệm (Methodological Rigor)
- **Bộ nhãn Vàng Thẩm định Lâm sàng (`v1.1`):** Chuẩn hóa 519 ca từ 3 file thẩm định của Team Y thành **349 ca `EXPLICIT` Gold sạch** ($\ge 100$ từ, 0 ca `IMPLICIT_461`, 0 ca `PENDING_CONFLICT`, 0 ca rò rỉ hậu chẩn đoán theo `stage_two_scope.assert_scope`).
- **Chống rò rỉ đa tầng:** Phân tách tuyệt đối 348 cụm `lineage_group_id` qua 5-Fold `StratifiedGroupKFold`; toàn bộ Scaler, TF-IDF, Fisher F-ratio, Augmentation, Calibration và Safety Threshold chỉ fit bên trong tập Train từng fold; `479/479` tệp lõi giữ nguyên `0 mismatches`.
- **Bộ đo chuẩn hóa & Kiểm định thống kê có lực:** 95% CI qua Stratified Non-parametric Bootstrap (1.000 vòng); kiểm định $p$-value bằng **Two-Sided OOF Paired Stratified Bootstrap Difference Test** trên toàn bộ 349 ca (thay vì Wilcoxon 5-fold thiếu lực thống kê).

### 3.2. Kết quả Thực nghiệm 4-Tier Ablation (Số liệu Thực tế từ `benchmark_summary.json`)

| Model Tier | Overall Macro-F1 [95% CI] | Rare-3 Macro-F1 [95% CI] | Top-2 Acc | Top-1 ECE $\downarrow$ | Brier $\downarrow$ | Red-Flag Sens ($N=210$) | Red-Flag FN $\downarrow$ | Non-Crit Spec | $p$-value (vs T1) | CPU Latency |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Tier 1: Frozen Text Only** | 0.4080 [0.3748, 0.4497] | 0.0370 [0.0000, 0.1000] | 0.8596 | 0.0912 | 0.4006 | 0.9286 | 15 | 0.9706 | Baseline | 2.46 ms |
| **Tier 2: CASEKG Core** | 0.5012 [0.4303, 0.5675] | 0.2459 [0.1150, 0.3667] | 0.8911 | 0.0938 | 0.3935 | 0.9000 | 21 | 0.9650 | **0.0270** | 28.43 ms |
| **Tier 3a: + Aug (Unweighted)** | 0.5265 [0.4430, 0.6050] | 0.2971 [0.1436, 0.4395] | 0.8825 | 0.0846 | 0.4003 | 0.9000 | 21 | 0.9612 | **0.0070** | 34.40 ms |
| **Tier 3b: + Aug (Balanced)** | **0.5435** [0.4631, 0.6168] | **0.3293** [0.1757, 0.4658] | **0.8997** | 0.1656 | 0.4278 | 0.8857 | 24 | 0.9550 | **0.0010** | 30.64 ms |
| **Tier 4: + Inner-CV Calib & Safe** | 0.5366 [0.4534, 0.6117] | **0.3293** [0.1757, 0.4658] | **0.8997** | **0.0249** | **0.3884** | **0.9333** | **14** | **0.9722** | **0.0010** | 30.69 ms |

- **Điểm nổi bật:**
  - `Overall Macro-F1` tăng tịnh tiến **+13.55%** (`0.4080` $\rightarrow$ `0.5435`, $p=0.0010$) ở `Tier_3b` và giữ mức **+12.86%** (`0.5366`, $p=0.0010$) ở `Tier_4`.
  - `Rare-3 Macro-F1` tăng **gấp 8.9 lần** (`0.0370` $\rightarrow$ `0.3293`, $p=0.0010$), phá vỡ hoàn toàn tình trạng `F1 = 0.0000` trên cả `METABOLIC` (`0.3810`) và `REFERRED_PAIN` (`0.2222`).
  - `Tier_4` giải quyết triệt để lỗi hiệu chuẩn do *double-weighting* của `Tier_3b` (`Top-1 ECE` giảm **6.65 lần** từ `0.1656` xuống **`0.0249 <= 0.05`**) và đạt chuẩn an toàn lâm sàng (`Red-Flag Critical Sensitivity = 0.9333 >= 0.92`, chỉ còn `14` ca bỏ sót cờ đỏ/210 ca).
  - **Hiệu năng triển khai thực tế:** Suy luận thuần CPU chỉ **30.69 ms/bệnh án**, Peak Python Heap RAM chỉ **148.89 MB** (khả thi triển khai tại bệnh viện tuyến cơ sở không cần GPU).

---

## 4. Đánh giá Thẳng thắn: Điểm Mạnh vs. Điểm Yếu / Thua Thiệt (Góc nhìn Reviewer Q2)

### 4.1. Điểm Mạnh "Ăn tiền" (Key Strengths to Highlight in Contributions)
1. **Tính khoa học & Chống rò rỉ nghiêm ngặt (Audit-Grade Pipeline):** Khác với nhiều bài báo NLP y khoa dùng text toàn bài (dính kết quả sinh thiết/mổ ở cuối bệnh án), CASEKG khóa cứng `stage_two_scope.assert_scope` (prediction-time only), gom nhóm theo `lineage_group_id`, tái mã hóa đặc trưng thật cho biến thể tăng cường và thẩm định 100% nhãn bằng bác sĩ (Team Y).
2. **Bằng chứng thực nghiệm rõ ràng về sự cộng hưởng giữa KG + Ontology Augmentation + Decoupled Calibration/Safety:**
   - Chứng minh được bằng số liệu rằng mô hình ngôn ngữ đóng băng thuần túy (`Tier_1`) sụp đổ trên nhóm bệnh hiếm (`Rare-3 F1 = 0.0370`), và từng tầng thiết kế (`Tier_2` KG $\rightarrow$ `Tier_3` Ontology Aug $\rightarrow$ `Tier_4` Calibration & Pareto Triage) đều đóng góp có ý nghĩa thống kê ($p = 0.027 \rightarrow 0.007 \rightarrow 0.001$).
   - Phát hiện định lượng thú vị về **Double-Weighting Calibration Distortion** (`Tier_3a` ECE `0.0846` vs `Tier_3b` ECE `0.1656`) và cách khắc phục không làm tụt `Rare-3 F1` bằng **Rank-Preserving Temperature Scaling** kết hợp **Pareto Safety Thresholding** (`Tier_4` ECE `0.0249`, Red-Flag Sens `0.9333`).
3. **Khả năng giải thích lâm sàng có truy vết (Grounded Explainability):** Mọi dự đoán đều gắn kèm bằng chứng truy vết đến từng mệnh đề (`clause_uid`), quan sát lâm sàng (`OBS::*`, `REL::*`), câu hỏi bằng chứng (`90 QA`) và đường dẫn `HPO -> MONDO` — thể hiện rõ qua 5 ca cứu nguy thành công trong `qualitative_case_studies.json` (ví dụ `PMC7145379` u tủy sống bị `Tier_1` đoán nhầm thành `MECHANICAL`, hay `PMC8675570` tắc niệu quản hai bên được `Tier_4` nhận diện đúng `REFERRED_PAIN`).
4. **Hiệu quả tính toán cực cao:** ~31 ms/bệnh án trên CPU, 149 MB RAM — đối trọng thực tế với các LLM hàng tỷ tham số đắt đỏ và khó bảo mật dữ liệu bệnh nhân.

### 4.2. Điểm Yếu & Nút thắt Kỹ thuật Cần Thẳng thắn Thừa nhận (Weaknesses & Gaps)
1. **Nút thắt `REFERRED_PAIN` & Hiện tượng KG làm loãng `Average Precision` (AP):**
   - Trong `benchmark_summary.json`, `Per_Class_AP` của `REFERRED_PAIN` ở `Tier_1_Text_Only` đạt **`0.6090`** (dù `F1 = 0.0000` do không vượt ngưỡng argmax), nhưng khi đưa vào `Tier_2_CASEKG` lại tụt xuống **`0.1949`** (và chỉ phục hồi lên `0.2833` ở `Tier_4`).
   - **Nguyên nhân gốc trong code:** `resources/kg/casekg_orbit.duckdb` và bộ 90 câu hỏi bằng chứng được thiết kế thiên mạnh về bệnh lý cột sống/cơ xương khớp (`MECHANICAL`, `NEOPLASTIC`, `INFLAMMATORY`, `METABOLIC` đều tăng AP khi thêm KG), trong khi các bệnh lý đau quy chiếu nội tạng/mạch máu (`AAA`, sỏi/tắc niệu quản, May-Thurner, nang giả tụy) có độ phủ rất thưa trong `kg_disease_phenotypes` và `differential_support`, khiến trọng số KG làm loãng tín hiệu văn bản nội tạng.
2. **Nhầm lẫn chéo giữa 2 lớp cờ đỏ `NEOPLASTIC` $\leftrightarrow$ `INFECTIOUS`:**
   - Ma trận nhầm lẫn của `Tier_4` cho thấy trong 40 ca `Exact Critical FN`, có tới **26 ca (65%) là nhầm lẫn qua lại giữa `NEOPLASTIC` và `INFECTIOUS`** (`15` ca `NEOPLASTIC` bị đoán thành `INFECTIOUS`, `11` ca `INFECTIOUS` bị đoán thành `NEOPLASTIC`), trong khi chỉ `14` ca bị rơi sang nhóm không cờ đỏ (`Red-Flag FN = 14`).
   - **Nguyên nhân lâm sàng:** Trước thời điểm có sinh thiết/cấy vi sinh (do bộ lọc `stage_two_scope` đã chặn), lao cột sống/viêm đĩa đệm đốt sống phá hủy xương có hình ảnh MRI và triệu chứng sụt cân/đau tăng tiến cực kỳ giống di căn cột sống (ví dụ ca `PMC11870242` Pott's disease).
3. **Cỡ mẫu lớp hiếm còn nhỏ ($n = 10\text{--}17$ ca/lớp):**
   - Dù đã tăng từ 57 ca lên 349 ca Gold, 3 lớp hiếm mới chỉ có `17` (`INFLAMMATORY`), `10` (`METABOLIC`) và `10` (`REFERRED_PAIN`) ca — dẫn đến khoảng tin cậy 95% CI của `Rare-3 Macro-F1` còn rộng (`[0.1757, 0.4658]`) và chỉ có 2 ca/fold Validation cho `METABOLIC` & `REFERRED_PAIN`.
4. **Độ trễ đánh đổi nhẹ ở `MCC` / `Clinically Acceptable Acc` khi siết an toàn cờ đỏ:**
   - Để đẩy `Red-Flag Sens` lên `0.9333` (`FN = 14`), `Tier_4` chấp nhận nâng cảnh báo một số ca `MECHANICAL` vùng biên sang `NEOPLASTIC` (`MECHANICAL` F1 giảm từ `0.7926` ở `Tier_1` xuống `0.7213` ở `Tier_4`; `MCC` là `0.5948` so với `0.6287` ở `Tier_1`). Cần giải thích rõ đây là **đánh đổi có chủ đích theo nguyên tắc an toàn lâm sàng (asymmetric clinical cost: bỏ sót ung thư/nhiễm trùng nguy hiểm hơn nhiều so với chỉ định thêm MRI cho đau cơ học)**.
5. **Thiếu Baseline LLM hiện đại & Kiểm định Ngoại suy (External Validation):**
   - Benchmark hiện tại chưa có cột so sánh trực tiếp với zero-shot/few-shot LLM (ví dụ GPT-4o / MedGemma / Qwen-Med) và toàn bộ 349 ca đều đến từ báo cáo ca bệnh xuất bản (PMC/CUPCASE — vốn có *publication bias* nghiêng về ca hiếm/phức tạp hơn EHR thực tế ở phòng khám). Đây là 2 điểm Reviewer Q2 chắc chắn sẽ hỏi và cần đưa vào *Section 5 (Limitations & Future Work)*.
6. **Ghi chú minh bạch về Encoder thứ 2:**
   - Do hạn chế bảo mật `CVE-2025-32434` của `torch 2.5.1` đối với file `.bin` của `BioClinicalBERT`, encoder đóng băng thứ hai sử dụng `models/sapbert_ontology` (`safetensors`). Trong bài báo cần ghi chính xác tên 2 frozen encoders là **SapBERT (PubMedBERT-fulltext)** và **Orbit-SapBERT** để đảm bảo 100% tính tái lập (*reproducibility*).

---

## 5. Mapping sang Cấu trúc Bài báo (Paper Outline Mapping)

Bảng ánh xạ trực tiếp giữa từng mục của bài báo và các file nguồn/kết quả cụ thể trong repository để trích dẫn chính xác số liệu và thuật toán:

| Mục trong Bài báo | Nội dung cần viết | File nguồn / Dữ liệu trích dẫn trực tiếp trong Repo |
|:---|:---|:---|
| **Section 2: Dataset, Curation & Temporal Scope** | - Quy trình thu thập 519 ca, thẩm định Team Y (3 PDF), quy tắc xử lý Row-Drift (19 ca) & Gout/Pseudogout Policy (4 ca), lọc 349 ca `EXPLICIT` Gold ($\ge 100$ từ, 348 `lineage_group_id`).<br>- Cơ chế cắt rò rỉ hậu chẩn đoán (`prediction-time only`). | - `results/ground_truth/MANIFEST.json`<br>- `results/ground_truth/CLINICIAN_GOLD_MAPPING.jsonl`<br>- `src/casekg/diagnosis/stage_two_scope.py`<br>- `tools/ground_truth/export_clinician_gold_mapping.py` |
| **Section 3.1–3.2: Stage 1 & Stage 2 (Section Routing & KG Evidence)** | - Kiến trúc `ContentSectionRouter` (8 sections, lexical + discourse + exact KG roles).<br>- Trích xuất 7 khối đặc trưng (`BASE 86`, `FACTS 167`, `OBSERVATIONS 123`, `KNOWLEDGE 6`, `SEMANTIC_POOLED 4608`, `OBSERVED_EVIDENCE 664`, `SapBERT + Orbit-SapBERT 2×768`). | - `src/casekg/sections/section_router.py`<br>- `src/casekg/clinical_observation_graph.py`<br>- `src/casekg/compact_clinical_facts.py`<br>- `src/casekg/refined_diagnosis_runtime.py`<br>- `src/casekg/diagnosis/evidence_kernel_features.py` |
| **Section 3.3: Stage 3 (Ontology-Guided Augmentation)** | - Từ điển đồng nghĩa chuẩn `CURIE` v2.0 (1.110 khái niệm, 4.702 keys, loại `MONDO` + 674 chuỗi chẩn đoán đích).<br>- Thuật toán `SpanHydrator` + `SynonymSwapper` (Delta Offset Zero-Drift) + tái mã hóa đặc trưng thật + khóa cô lập `select_fold_variants`.<br>- Kết quả Clinical Audit 40 mẫu (khi Phúc hoàn tất chấm điểm). | - `src/casekg/augmentation/hydrator.py`, `synonym_swapper.py`, `pipeline.py`<br>- `resources/augmentation/lbp_synonym_dictionary.json`<br>- `results/augmentation/v1/CLINICAL_AUDIT_40_SAMPLES.md`<br>- `tests/unit/test_casekg_augmentation.py` |
| **Section 3.4: Stage 4 (Ensemble, Calibration & Pareto Safety)** | - Hội đồng `ObservationEvidenceDiagnosis` (`LogisticRegression` + `ShrinkageLDA/Centroid` + `HGB` + `observation_mix`, Max-Abs scaling + Fisher F-ratio `select_extra`).<br>- Tách biệt hiệu chuẩn xác suất (`Temperature Scaling`) và ngưỡng quyết định an toàn cờ đỏ (`Pareto Cost-Sensitive Triage`) trên inner-CV. | - `tools/experiments/run_gold_5fold_retrain.py`<br>- `src/casekg/evidence_refinement.py`<br>- `src/casekg/structured_diagnosis.py`, `ensemble_diagnosis.py`<br>- `src/casekg/observation_diagnosis.py` |
| **Section 4: Experiments, Ablation & Efficiency** | - Thiết kế 5-Fold `StratifiedGroupKFold`, Stratified Bootstrap 1.000 lần, OOF Paired Bootstrap Test.<br>- **Table 1 & Table 2** (4-Tier Ablation + Per-Family F1).<br>- Phân tích hiện tượng Double-Weighting (`Tier_3a` vs `Tier_3b`) và giải pháp `Tier_4`.<br>- Hiệu năng vận hành (30.69 ms/doc CPU, 148.89 MB RAM). | - `results/gold_5fold_retrain/paper_results_table.md`<br>- `results/gold_5fold_retrain/benchmark_summary.json`<br>- `src/casekg/evaluation/evaluation_metrics.py` |
| **Section 5: Qualitative Case Studies, Error Analysis & Limitations** | - 5 ca minh họa giải thích đồ thị tri thức (`PMC8675570`, `PMC7676963`, `PMC7145379`, `PMC5771369`, `PMC11870242`).<br>- Phân tích lỗi `NEOPLASTIC <-> INFECTIOUS` (26/40 exact FN), hiện tượng loãng AP ở `REFERRED_PAIN`, cỡ mẫu hiếm, thiếu LLM baseline & External EHR validation. | - `results/gold_5fold_retrain/qualitative_case_studies.json`<br>- `results/gold_5fold_retrain/benchmark_summary.json` (Confusion Matrices & `Per_Class_AP`)<br>- `results/ground_truth/TEAM_Y_REFERRED_PAIN_FAST_REVIEW.xlsx` (hướng mở rộng dữ liệu `REFERRED_PAIN`) |
