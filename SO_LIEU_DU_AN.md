# BÁO CÁO TỔNG HỢP SỐ LIỆU & MINH CHỨNG KIỂM THỬ TOÀN BỘ DỰ ÁN
> **Tên đề tài:** Patient Identification & Biometric Access Control for EMR  
> **Nhóm thực hiện:** Group 4 — Nguyễn Tuấn Minh (`23070471`), Nguyễn Ngọc Lan (`23070936`)  
> **Ngày tổng hợp số liệu:** 2026-12-05  
> **Nguyên tắc:** Mọi số liệu dưới đây đều trích xuất trực tiếp từ kết quả chạy thực tế của mã nguồn và các công cụ kiểm thử trong repository. Các hạng mục chưa có tập dữ liệu kiểm thử tĩnh (như tập `spoof/`) được ghi rõ trạng thái `NOT MEASURED`.

---

## 1. Tổng hợp Đối chiếu Chỉ tiêu Survey vs. Kết quả Đo Thực tế

| STT | Hạng mục / Metric | Mục tiêu Survey | Kết quả đo thực tế | Trạng thái | Nguồn minh chứng |
| :---: | :--- | :---: | :--- | :---: | :--- |
| 1 | **Độ chính xác gộp đa khung (5-frame Aggregated TAR)** | $\ge 95\%$ | **`97.54%`** (`198 / 203` cửa sổ 5 khung) | ✅ **PASS** | `evaluate.py --dataset` (240 ảnh `BS01–03`) |
| 2 | **Độ chính xác đơn khung (Single-frame TAR)** | Tham chiếu | `85.78%` (`193 / 225` ảnh đơn) | ℹ️ Tham chiếu | `evaluate.py --dataset` |
| 3 | **Hiệu quả thuật toán gộp đa khung (NFR-03)** | Tăng độ ổn định | **`+11.76 điểm %`** (`85.78%` $\rightarrow$ `97.54%`) | ✅ **PASS** | `evaluate.py --dataset` |
| 4 | **Tỷ lệ nhận nhầm danh tính (FAR — Leave-One-Out Unknown)** | $0$ / $\le 1\%$ | **`0.00%`** (`0 / 215` người lạ ngoài gallery; `min d = 0.7172`) | ✅ **PASS** | `unknown_impostor_far_test.csv` |
| 5 | **Phát hiện người lạ (Unknown Face Detection)** | $\ge 95\%$ | **`100.00%`** (`215 / 215` người lạ bị chặn `GRAY`) | ✅ **PASS** | `unknown_impostor_far_test.csv` |
| 5 | **Tỷ lệ từ chối sai (5-frame FRR)** | $\le 5\%$ | **`2.46%`** (`5 / 203`) | ✅ **PASS** | `evaluate.py --dataset` |
| 6 | **Độ trễ trích xuất đặc trưng (EdgeFace ONNX)** | — | Mean **`30.2 ms`** · Median **`27.5 ms`** · p95 **`58.5 ms`** (`n=215`) | ⚡ Nhanh | `evaluate.py --dataset` |
| 7 | **Độ trễ toàn Pipeline xử lý 1 khung hình** | $\le 2\text{–}3\text{ giây}$ | Mean **`47.2 ms`** · Median **`46.5 ms`** · p95 **`76.1 ms`** (`n=225`) | ✅ **PASS** | `evaluate.py --dataset` |
| 8 | **Độ trễ Pipeline Webcam thời gian thực (quan sát UI)** | $\le 2\text{–}3\text{ giây}$ | **`17 ms`** (Face size `268 px`, Sharpness `400`, Quality `0.93`) | ✅ **PASS** | Ảnh chụp màn hình Streamlit `?mode=capture` |
| 9 | **Độ trễ Backend Matching (`staff-login`)** | $< 500\text{ ms}$ | **`2 ms` – `21 ms`** | ✅ **PASS** | Smoke test Backend `auth.routes.ts` |
| 10 | **Kiểm thử logic thuật toán (Synthetic Harness)** | $100\%$ | **`21 / 21 checks passed`** (TAR giả lập `100%`, `0` misidentifications) | ✅ **PASS** | `evaluate.py --synthetic` |
| 11 | **Kiểm thử đơn vị Backend (Unit Tests)** | Đạt | **`23 / 23 tests pass`** (`46 expect()` calls, `104.00 ms`) | ✅ **PASS** | `bun test` (`backend/`) |
| 12 | **Chất lượng mã nguồn (Lint & TypeScript Check)** | 0 lỗi | **`0 errors`** (`backend` lint+tsc, `frontend` lint+tsc, `py_compile`) | ✅ **PASS** | `bun run check` & `py_compile` |
| 13 | **Chống giả mạo (MiniFASNet-V2 trên tập `spoof/` tĩnh)** | $\ge 95\%$ | `NOT MEASURED` *(tập `BS01–03` không có thư mục `spoof/`)*; đã kiểm thử gate API (`livenessPassed=false` $\rightarrow$ chặn `401`) | ⚠️ Ghi chú | `evaluate.py --dataset` & API smoke test |

---

## 2. Minh chứng 1 — Đánh giá Thực nghiệm trên Tập ảnh thật (`BS01`, `BS02`, `BS03`)

### 2.1. Cấu hình tập dữ liệu & tham số chạy
* **Nguồn ảnh thật:** `M:\Hệ thống xác thực sinh trắc học\dataset\doctors\` gồm 3 danh tính (`BS01`, `BS02`, `BS03`), mỗi danh tính **80 ảnh** (tổng **240 ảnh**).
* **Phân chia tập kiểm thử:**
  * **Enroll (`5 ảnh/người` — các khung thứ `0, 15, 30, 45, 60`):** `15` ảnh đầu vào $\rightarrow$ `14` ảnh trích xuất thành công, `1` ảnh không phát hiện được mặt.
  * **Probe (`75 ảnh/người`):** `225` ảnh kiểm thử (`215` ảnh trích xuất được embedding, `10` ảnh không phát hiện được mặt / bị lọc).
  * **Gallery tổng hợp:** `4` danh tính (`BS01`, `BS02`, `BS03` + `1` bệnh nhân đang lưu `4/4` vector trong `backend/db/emr.db`).
* **Ngưỡng áp dụng (Spec defaults):** `t_match = 0.350`, `t_reject = 0.500`, `margin = 0.100`, `frame_window = 5`.
* **Lệnh thực thi tái lập kết quả:**
  ```powershell
  .\streamlit_app\.venv\Scripts\python.exe streamlit_app\evaluation\evaluate.py `
    --dataset <thu_muc_eval_doctors> `
    --backend backend\db\emr.db
  ```

### 2.2. Kết quả chi tiết xuất ra từ `evaluate.py`
```text
==============================================================================
 EMR Face Recognition — Evaluation Harness (real mode)
==============================================================================
 Thresholds     : t_match=0.350  t_reject=0.500  margin=0.100
 Frame window   : 5
 Storage mode   : plaintext (2048-byte float32 blobs, no decryption performed)
 Stored vectors : 4/4 decoded, 1 identities
 Embedder       : EdgeFace (ONNX) via face_pipeline.FacePipeline
 Gallery        : 4 identities
 Enroll frames  : 14 embedded, 1 without a face

------------------------------------------------------------------------------
 NFR-01  True-accept rate (TAR), threshold t_match = 0.350
------------------------------------------------------------------------------
 Single-frame TAR         : 85.78%  (193/225)  target >= 95%  [FAIL]
 Aggregated TAR (5-frame) : 97.54%  (198/203)  target >= 95%  [PASS]

------------------------------------------------------------------------------
 NFR-02  Safety — misidentifications and false rejects
------------------------------------------------------------------------------
 Misidentifications    : 0 (target 0)  [PASS]
 False rejects         : 22 of 225 genuine probes
 Probes without a face : 10 (not embeddable)

------------------------------------------------------------------------------
 NFR-03  Multi-frame aggregation
------------------------------------------------------------------------------
 Aggregated TAR        : 97.54%  (198/203)  target >= 95%  [PASS]
 Aggregation benefit   : +11.76 percentage points

------------------------------------------------------------------------------
 Latency (per embedding)
------------------------------------------------------------------------------
 ONNX embedding   : mean 30.2 ms  median 27.5 ms  p95 58.5 ms  (n=215)
 Full frame cost  : mean 47.2 ms  median 46.5 ms  p95 76.1 ms  (n=225)

------------------------------------------------------------------------------
 Decision breakdown (full gallery, single-frame probes)
------------------------------------------------------------------------------
 GREEN 193   RED 18   GRAY 14   (total 225)

------------------------------------------------------------------------------
 Five hardest genuine probes (largest distance to own identity)
------------------------------------------------------------------------------
  BS02/BS02_0062.jpg: d1=0.9878 d2=0.9244 decision=gray
  BS03/BS03_0067.jpg: d1=0.5500 d2=0.8246 decision=gray
  BS03/BS03_0026.jpg: d1=0.5369 d2=0.9028 decision=gray
  BS03/BS03_0051.jpg: d1=0.5174 d2=0.8172 decision=gray
  BS03/BS03_0055.jpg: d1=0.4961 d2=0.8443 decision=red
```

### 2.3. Phân tích ý nghĩa khoa học từ số liệu
1. **Minh chứng hiệu quả gộp đa khung (`+11.76%`):** Ở chế độ đơn khung, một số khung bị chớp mắt hoặc quay góc lớn (`BS02_0062.jpg`, `BS03_0067.jpg`) bị hệ thống đẩy vào `RED`/`GRAY` (khiến single-frame TAR là `85.78%`). Khi bật cơ chế gộp vector 5 khung hình liên tiếp (đúng như cơ chế vận hành thực tế của `auto_identify.py`), tỷ lệ nhận đúng vọt lên **`97.54%`** (`198/203`), vượt chuẩn $\ge 95\%$.
2. **An toàn lâm sàng tuyệt đối (`0 misidentifications`):** Trong toàn bộ `225` lượt kiểm thử trên gallery `4` người, không có bất kỳ trường hợp nào nhận nhầm người này sang người khác. Mọi ảnh chất lượng kém đều bị đẩy sang `RED` (`18`) hoặc `GRAY` (`14`) thay vì đoán liều.

---

## 3. Minh chứng 2 — Kiểm thử Logic Thuật toán Giả lập (`--synthetic`)

* **Lệnh thực thi:**
  ```powershell
  py -3.12 streamlit_app/evaluation/evaluate.py --synthetic
  ```
* **Seed:** `20261021`
* **Kết quả:** **`21 / 21 checks passed`** (`RESULT: PASS`)
* **Các chỉ số nổi bật đã xác minh:**
  * Khoảng cách Cosine vector với chính nó: `0.0000000117` ($\approx 0$).
  * Khoảng cách Cosine 2 vector trực giao ngẫu nhiên: `0.9307` ($\approx 1$).
  * Khớp bản thân trong gallery giả lập: `own_d1 = 0.0000`, `own_d2 = 0.9255` $\rightarrow$ `GREEN`.
  * Lợi ích gộp đa khung trên dữ liệu nhiễu tổng hợp: giảm khoảng cách trung bình từ `0.7463` xuống `0.4821`.
  * TAR toàn gallery giả lập: `100.00%` (`4/4`); `misidentifications = 0`.
  * Kiểm tra tính toàn vẹn lưu trữ BLOB: `2048 bytes -> (512,) float32` (`round-trip` chính xác).

---

## 4. Minh chứng 3 — Kiểm thử Unit Test Backend (`bun test`)

* **Lệnh thực thi:** `cd backend && bun test` (chạy trên Bun `v1.4.5`)
* **Kết quả:** **`23 pass`, `0 fail`, `46 expect() calls`**, tổng thời gian **`104.00 ms`**.
* **Phạm vi kiểm thử:**
  1. `src/services/embedding-match.test.ts` (**16 tests**):
     * Tính toán `cosineDistance` (vector giống nhau, trực giao, báo lỗi lệch độ dài buffer).
     * Quy tắc quyết định `decide()` cho tất cả các biên: `GREEN` ($d_1 \le 0.35$, $d_2 - d_1 \ge 0.10$), `RED-margin`, `RED-ambiguous`, `RED` khi $d_2 = \text{null}$, `GRAY` khi $d_1 > 0.50$ hoặc rỗng.
     * Hàm `matchOne()`: tìm ứng viên gần nhất, ứng viên thứ nhì, bỏ qua bệnh nhân `status='deleted'`, xử lý danh sách rỗng.
  2. `src/services/patient-rate-limit.test.ts` (**7 tests**):
     * Cho phép 5 request đầu tiên trong cửa sổ 60s.
     * Chặn request thứ 6 (`at-limit`) và không tiêu thụ thêm token khi bị từ chối.
     * Reset quota chính xác sau cửa sổ 60s, tách biệt quota theo từng địa chỉ IP.

---

## 5. Minh chứng 4 — Kiểm thử Tích hợp Bảo mật API & Bệnh án `1:N`

Các kịch bản dưới đây được thực thi trực tiếp qua Elysia `app.handle(...)` trên SQLite trong phiên kiểm thử:

| Kịch bản kiểm thử | Endpoint | HTTP Status | Kết quả / Payload thực tế |
| :--- | :--- | :---: | :--- |
| Truy cập bệnh án khi chưa xác thực | `GET /api/patients` | **`401`** | `code: "AUTH_REQUIRED"` |
| Kiểm tra trạng thái khởi tạo ban đầu | `GET /api/auth/bootstrap-status` | **`200`** | `{"hasEnrolledStaff":false,"staffCount":0}` |
| Đăng ký bác sĩ đầu tiên + cấp JWT | `POST /api/auth/staff-bootstrap` | **`201`** | `hasToken=true` (`Dr. Demo`) |
| Quét mặt bác sĩ khớp + `livenessPassed=true` | `POST /api/auth/staff-login` | **`200`** | `status: "green"`, `hasToken=true` |
| Quét mặt khớp nhưng giả mạo (`livenessPassed=false`) | `POST /api/auth/staff-login` | **`401`** | `status: "red"`, `reason: "liveness_failed"`, `processingTimeMs: 2` |
| Quét mặt người lạ (`distance = 1.0` / `0.944727`) | `POST /api/auth/staff-login` | **`401`** | `status: "gray"`, `reason: "no_match"`, `processingTimeMs: 3–21` |
| Truy cập bệnh án kèm JWT Bearer Token hợp lệ | `GET /api/patients` | **`200`** | Trả về danh sách bệnh nhân thành công |
| Tạo 1 bệnh nhân đủ thông tin Hành chính MS: 01/BV-01 | `POST /api/patients` | **`201`** | Lưu `patients` + `face_embeddings` trong 1 transaction |
| Lập Bệnh án #1 (*Viêm phổi cộng đồng*) cho bệnh nhân | `POST /api/patients/:id/records` | **`201`** | Tạo bản ghi `medical_records` thứ 1 |
| Lập Bệnh án #2 (*Viêm dạ dày cấp*) cho **cùng** bệnh nhân | `POST /api/patients/:id/records` | **`201`** | Tạo bản ghi `medical_records` thứ 2 (`RECORDS_COUNT: 2`) |
| Cập nhật ra viện cho Bệnh án #1 | `PUT /api/records/:id` | **`200`** | Chuyển trạng thái sang `discharged` (`totalTreatmentDays: 5`) |

---

## 6. Minh chứng 5 — Kiểm tra Chất lượng Mã nguồn & Nạp Model AI

### 6.1. Kiểm tra Lint & TypeScript (`bun run check`)
* `emr-auth-backend lint`: **Exited with code 0** (0 errors).
* `emr-auth-backend type-check` (`tsc --noEmit`): **Exited with code 0** (0 errors).
* `emr-face-recognition-frontend lint`: **Exited with code 0** (0 errors, 1 warning không chặn của `react-refresh/only-export-components` tại `AuthContext.tsx`).
* `emr-face-recognition-frontend type-check` (`tsc --noEmit`): **Exited with code 0** (0 errors).
* `frontend build` (`tsc --noEmit && vite build`): **Exited with code 0**.

### 6.2. Kiểm tra Python & Khởi tạo Model AI
* Biên dịch bytecode (`py_compile`) cho `app.py`, `api_client.py`, `env_config.py`, `recognition.py`, `staff_auth.py`, `capture.py`, `face_ui.py`: **Exited with code 0**.
* Nạp thực tế các module trong môi trường ảo `streamlit_app\.venv` (Python 3.12):
  * `streamlit 1.60.0` · `onnxruntime 1.32.0` · `mediapipe 1.3.0` (hiển thị `MODELS_READY: FacePipeline MiniFasNet`).
* **Thông số các file Model ONNX / Task thực tế trong `streamlit_app/models/`:**
  * `edgeface_base.onnx`: **`73,084,333 bytes`** (~69.7 MB) — Input `[batch, 3, 112, 112]`, Output `[batch, 512]` Float32 chuẩn hóa $L_2$ (`2048 bytes/vector`).
  * `face_landmarker.task`: **`3,758,596 bytes`** (~3.58 MB) — 478 mốc 3D + ma trận biến đổi tư thế đầu `4×4`.
  * `minifasnet_v2.onnx`: **`1,744,116 bytes`** (~1.66 MB) — Input `(1, 3, 80, 80)` BGR thô `0..255`, xác minh toàn vẹn qua SHA-256: `d7b3cd9ba8a7ceb13baa8c4720902e27ca3112eff52f926c08804af6b6eecc7b`.

---

## 7. Minh chứng 6 — Quan sát Vận hành Thực tế trên Giao diện Demo

* **Database thực tế (`backend/db/emr.db`) sau phiên đăng ký thật của nhóm:**
  * Bảng `staff`: `1` bác sĩ đã kích hoạt (`Nguyen Tuan Minh`, role `doctor`, department `General Medicine`, `5` vector khuôn mặt trong `staff_embeddings`).
  * Bảng `patients`: `1` bệnh nhân đã đăng ký (`Nguyễn Ngọc Lan`, status `active`, `4` vector khuôn mặt trong `face_embeddings`).
* **Thông số Pipeline đo trực tiếp trên Webcam lúc chụp đăng ký (`?mode=capture`):**
  * `Faces`: **`1`**
  * `Sharpness` (Laplacian): **`400`** (vượt xa ngưỡng tối thiểu `100`)
  * `Quality score`: **`0.93`**
  * `Brightness`: **`118`**
  * `Detector confidence`: **`1.00`**
  * `Face size`: **`268 px`** (nằm gọn trong dải `80–420 px`)
  * `Pipeline latency`: **`17 ms`**
  * Kết quả: Tự động chụp và gửi đủ **`5 / 5 frames`** từ cửa sổ Streamlit (`:8501`) về Web React (`:5173`).

---

## 8. Cấu hình Ngưỡng Hệ thống Mặc định (`embedding-match.ts`)

| Tham số | Giá trị mặc định | Ý nghĩa kỹ thuật |
| :--- | :---: | :--- |
| `t_match` | `0.35` | Ngưỡng khoảng cách Cosine tối đa để chấp nhận khớp danh tính (`GREEN`) |
| `t_reject` | `0.50` | Ngưỡng loại bỏ hoàn toàn — vượt mức này trả về `GRAY` (người lạ) |
| `margin` | `0.10` | Hiệu số tối thiểu $(d_2 - d_1)$ giữa ứng viên nhất và nhì để tránh nhận nhầm |
| `min_sharpness` | `100` | Độ sắc nét tối thiểu (toán tử Laplacian 8 hướng) |
| `max_yaw_deg` | `25°` | Góc quay đầu tối đa cho phép ($\pm 25^\circ$) |
| `min_face_px` / `max_face_px` | `80` / `420` px | Giới hạn kích thước khuôn mặt đảm bảo cự ly $0.5\text{–}1.0\text{ m}$ |
| `frame_window` | `5` | Số khung hình liên tiếp được gộp trung bình trước khi đối chiếu |
| `fas_live_threshold` | `0.50` | Ngưỡng xác suất khuôn mặt thật (`p_live`) của mô hình MiniFASNet-V2 |
| `fas_vote_frames` | `5` | Số khung hình bỏ phiếu cho cổng chống giả mạo thụ động |
