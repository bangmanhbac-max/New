# TÀI LIỆU THIẾT KẾ & ĐẶC TẢ MỞ RỘNG HỆ THỐNG
# XÁC THỰC SINH TRẮC HỌC CHO NGƯỜI CÓ THẨM QUYỀN TRUY CẬP HỒ SƠ BỆNH ÁN (EMR)

---

## 1. Bối cảnh & Phân tích yêu cầu

### 1.1. Hiện trạng ban đầu của dự án
Theo tài liệu đề tài gốc (`Patient_Identification_via_Face_Recognition_for_EMR.docx`) và đặc tả kỹ thuật `SPEC.md`:
* **Mục tiêu ban đầu**: Định danh bệnh nhân tự động bằng nhận diện khuôn mặt (**Patient Identification**) tại quầy tiếp đón để tự động mở hồ sơ khám bệnh, giảm thiểu nhầm lẫn danh tính người bệnh (*0 misidentifications*).
* **Hạn chế bảo mật**: Hệ thống ban đầu chủ động lược bỏ tầng kiểm soát truy cập (**Access Control**). Bất kỳ ai mở trình duyệt đều có thể xem toàn bộ danh sách bệnh nhân và thông tin bệnh án mà không cần đăng nhập.

### 1.2. Mục tiêu mở rộng (Target Goal)
Chuyển đổi và mở rộng hệ thống thành **Hệ thống Kiểm soát Truy cập Dựa trên Sinh trắc học (Biometric Zero-Trust Access Control)**:
* **Nguyên tắc cốt lõi**: Hồ sơ bệnh án điện tử (EMR) là dữ liệu nhạy cảm được bảo vệ nghiêm ngặt (theo tiêu chuẩn HIPAA/GDPR y tế).
* **Đầu vào bắt buộc**: Bác sĩ, Y tá hoặc Nhân viên y tế phải **quét khuôn mặt và vượt qua kiểm tra chống giả mạo (Anti-Spoofing / Liveness)** trước camera để chứng minh danh tính và thẩm quyền trước khi hệ thống cấp quyền xem hoặc chỉnh sửa bất kỳ hồ sơ bệnh án nào.

---

## 2. Kiến trúc Hệ thống Tổng thể (Overall Architecture)

```mermaid
flowchart TD
    subgraph ClientLayer["1. Client & Camera Input"]
        Cam["Webcam Feed / WebRTC"]
        Staff["Bác sĩ / Nhân viên y tế"]
        Staff --> Cam
    end

    subgraph AILayer["2. AI & Computer Vision Pipeline (Streamlit :8501)"]
        MP["MediaPipe Face Landmarker<br/>(478 mốc 3D, Head Pose)"]
        QG["Quality & Occlusion Gate<br/>(Độ nét, sáng, góc quay ±25°)"]
        FAS["MiniFASNet-V2 Anti-Spoofing<br/>(Chống ảnh in, màn hình, replay)"]
        Align["ArcFace 5-Point Alignment<br/>(112x112 px)"]
        EF["EdgeFace ONNX<br/>(512-d Float32 Embedding)"]
        
        Cam --> MP
        MP --> QG
        QG --> FAS
        FAS --> Align
        Align --> EF
    end

    subgraph BackendLayer["3. Backend Security & Auth (Elysia + Bun :3001)"]
        AuthAPI["POST /api/auth/staff-login"]
        MatchEngine["Cosine Dual-Threshold Engine<br/>(d1 <= 0.35, margin >= 0.10)"]
        AuthGuard["Auth Guard Middleware<br/>(Chặn request chưa xác thực)"]
        PatientAPI["GET /api/patients/*<br/>(Hồ sơ bệnh án)"]
        
        EF -- "Gửi Vector + Cờ Liveness" --> AuthAPI
        AuthAPI --> MatchEngine
        AuthGuard -. "Bảo vệ" .-> PatientAPI
    end

    subgraph DBLayer["4. Database (SQLite + Drizzle)"]
        StaffTable[("staff & staff_embeddings<br/>(Dữ liệu nhân viên được cấp phép)")]
        PatientTable[("patients & face_embeddings<br/>(Hồ sơ bệnh nhân EMR)")]
        MatchEngine <--> StaffTable
        PatientAPI <--> PatientTable
    end

    subgraph UILayer["5. Giao diện EMR Quản lý (React :5173)"]
        LoginGate["Màn hình Khóa Sinh trắc học<br/>(Biometric Login Gate)"]
        Dashboard["Dashboard Bác sĩ & Bệnh án"]
        
        AuthAPI -- "Cấp Auth Token (JWT/Session)" --> LoginGate
        LoginGate -- "Đã xác thực thẩm quyền" --> Dashboard
        Dashboard -- "Đính kèm Token" --> PatientAPI
    end
```

---

## 3. Quy trình Xác thực Sinh trắc học Tuần tự (Sequence Diagram)

```mermaid
sequenceDiagram
    autonumber
    actor Staff as Bác sĩ / Y tá
    participant Camera as Camera / WebRTC
    participant CV as AI Pipeline (Streamlit)
    participant BE as Backend (Elysia)
    participant UI as Frontend EMR (React)

    Note over UI: Trạng thái ban đầu: KHÓA TOÀN BỘ HỒ SƠ
    Staff->>UI: Truy cập hệ thống EMR
    UI->>Staff: Yêu cầu xác thực sinh trắc học người có thẩm quyền
    
    Staff->>Camera: Đứng trước camera (0.5 – 1.0 m)
    Camera->>CV: Stream các khung hình (Video frames)
    
    activate CV
    Note over CV: 1. Kiểm tra chất lượng (Quality Gate)<br/>2. Chống giả mạo thụ động (MiniFASNet-V2)<br/>3. Căn chỉnh mốc mặt (ArcFace Align)<br/>4. Trích xuất đặc trưng (EdgeFace 512-d)
    CV->>BE: POST /api/auth/staff-login { embedding, livenessPassed }
    deactivate CV

    activate BE
    Note over BE: 1. So khớp Cosine với bảng staff_embeddings<br/>2. Kiểm tra điều kiện: d1 <= 0.35, liveness == true<br/>3. Kiểm tra vai trò: Doctor / Nurse / Admin
    alt Khớp nhân viên hợp lệ
        BE-->>CV: 200 OK + Auth Token + Thông tin nhân viên
        CV-->>UI: window.postMessage({ type: 'emr:staff-authenticated', token, staff })
        activate UI
        UI->>UI: Lưu Token vào Storage, giải phóng màn hình khóa
        UI->>Staff: Mở khóa Dashboard Bệnh án (Hiển thị tên Bác sĩ & ca trực)
        deactivate UI
    else Thất bại / Giả mạo / Không thẩm quyền
        BE-->>CV: 401 Unauthorized { reason: 'ACCESS_DENIED' | 'SPOOF_DETECTED' }
        CV-->>UI: Hiển thị cảnh báo đỏ từ chối truy cập
        UI->>Staff: KHÓA HỆ THỐNG - Không có quyền truy cập hồ sơ
    end
    deactivate BE
```

---

## 4. Chi tiết Thiết kế Kỹ thuật theo Từng Tầng

### 4.1. Tầng AI & Computer Vision (`streamlit_app/`)

Quy trình xử lý khung hình đảm bảo bảo mật và chống tấn công giả mạo:

1. **MediaPipe Face Landmarker**:
   - Trích xuất 478 mốc khuôn mặt 3D theo thời gian thực.
   - Tính toán góc quay đầu (*Head Pose: Yaw, Pitch, Roll*). Chỉ chấp nhận khung hình quay thẳng ($\text{yaw} \le \pm 25^\circ$).
2. **Quality & Occlusion Gate**:
   - Chỉ chấp nhận khung hình có **duy nhất 1 khuôn mặt**.
   - Đo độ sắc nét bằng phương sai toán tử Laplacian (chống ảnh nhòe/mờ chuyển động).
   - Kiểm tra phơi sáng (chống tối quá hoặc lóa sáng).
   - Áp dụng bộ lọc hình học tỷ lệ mắt/mũi/miệng để ngăn chặn việc cố tình che khuất khuôn mặt.
3. **Passive Liveness / Anti-Spoofing (MiniFASNet-V2)**:
   - Cắt vùng mặt không căn chỉnh kích thước $80 \times 80$ pixel (raw BGR, dải giá trị $0..255$).
   - Phân tích vân da, tần số phản chiếu ánh sáng và cấu trúc điểm ảnh của màn hình/giấy in.
   - Nếu phát hiện dùng ảnh in hoặc điện thoại chiếu video người khác $\rightarrow$ đánh cờ `livenessPassed = false` (chặn ngay lập tức).
4. **Căn chỉnh ArcFace & Trích xuất EdgeFace**:
   - Biến đổi tương đồng 5 mốc chính (2 mắt, mũi, 2 khóe miệng) về kích thước chuẩn $112 \times 112$.
   - Trích xuất vector nhúng $\vec{v} \in \mathbb{R}^{512}$, chuẩn hóa $L_2$ ($\|\vec{v}\|_2 = 1$). Kích thước nhị phân đúng 2048 bytes (512 Float32).

---

### 4.2. Tầng Cơ sở dữ liệu (Database Schema)

Cập nhật tệp `backend/src/db/schema.ts` với các bảng phân quyền cho nhân viên y tế:

```sql
-- 1. Bảng nhân viên y tế có thẩm quyền
CREATE TABLE staff (
  id TEXT PRIMARY KEY,                       -- Mã nhân viên (VD: BS001, NV002 hoặc UUID)
  full_name TEXT NOT NULL,                  -- Họ và tên
  email TEXT UNIQUE,                        -- Email công tác
  role TEXT NOT NULL CHECK(role IN ('doctor', 'nurse', 'admin')), -- Vai trò
  department TEXT NOT NULL,                 -- Khoa/Phòng (VD: Khoa Cấp cứu, Khoa Nội)
  license_number TEXT,                      -- Số chứng chỉ hành nghề y
  status TEXT DEFAULT 'active' CHECK(status IN ('active', 'suspended')),
  created_at INTEGER DEFAULT (unixepoch()),
  updated_at INTEGER DEFAULT (unixepoch())
);

-- 2. Bảng lưu trữ vector khuôn mặt nhân viên
CREATE TABLE staff_embeddings (
  id TEXT PRIMARY KEY,
  staff_id TEXT NOT NULL REFERENCES staff(id) ON DELETE CASCADE,
  embedding_vector BLOB NOT NULL,           -- 2048 bytes Float32
  capture_quality REAL DEFAULT 0.0,
  created_at INTEGER DEFAULT (unixepoch())
);

-- 3. Bảng hồ sơ bệnh án (được bảo vệ)
CREATE TABLE patients (
  id TEXT PRIMARY KEY,
  full_name TEXT NOT NULL,
  dob TEXT NOT NULL,
  phone TEXT,
  sex TEXT NOT NULL CHECK(sex IN ('M','F','O')),
  blood_type TEXT,
  allergies TEXT,
  consent_timestamp INTEGER NOT NULL,
  status TEXT DEFAULT 'active' CHECK(status IN ('active','deleted')),
  created_at INTEGER DEFAULT (unixepoch()),
  updated_at INTEGER DEFAULT (unixepoch())
);
```

---

### 4.3. Tầng Backend Security & API (`backend/src/`)

#### A. Thuật toán so khớp Dual-Threshold cho Staff
Khoảng cách Cosine giữa vector quét được $A$ và vector nhân viên $B$:
$$d(A, B) = 1 - \frac{A \cdot B}{\|A\|_2 \|B\|_2}$$

* **GREEN (Hợp lệ & Cấp quyền)**:
  * Khoảng cách đến nhân viên gần nhất: $d_1 \le t_{\text{match}}$ (mặc định $0.35$).
  * Phân biệt rõ ràng so với người thứ nhì: $(d_2 - d_1) \ge \text{margin}$ (mặc định $0.10$).
  * Bắt buộc $\text{livenessPassed} = \text{true}$.
  * Trạng thái nhân viên phải là `active`.
* **RED / GRAY (Từ chối)**:
  * Khoảng cách $d > t_{\text{match}}$ hoặc rơi vào vùng nghi ngờ hoặc trượt kiểm tra liveness $\rightarrow$ Trả về mã lỗi HTTP `401 Unauthorized`.

#### B. Các Endpoints API Xác thực
| Phương thức | Đường dẫn | Chức năng | Phân quyền |
| :--- | :--- | :--- | :--- |
| `POST` | `/api/auth/staff-login` | Xác thực sinh trắc học khuôn mặt nhân viên y tế $\rightarrow$ Cấp Token | Công khai (có Rate-limit) |
| `POST` | `/api/auth/staff-enroll`| Đăng ký khuôn mặt cho Bác sĩ mới | Yêu cầu quyền Admin |
| `GET` | `/api/auth/me` | Lấy thông tin Bác sĩ / Ca trực hiện tại | Yêu cầu Token hợp lệ |
| `POST` | `/api/auth/logout` | Đăng xuất và vô hiệu hóa phiên | Yêu cầu Token hợp lệ |

#### C. Middleware Auth Guard (`auth-guard.plugin.ts`)
* Đặt làm chốt chặn bảo vệ trước toàn bộ các route `/api/patients/*` và `/api/patients/:id`.
* Kiểm tra Header `Authorization: Bearer <token>`.
* Nếu không có token hoặc token không hợp lệ $\rightarrow$ Trả về ngay lập tức:
```json
{
  "error": "Unauthorized",
  "code": "AUTH_REQUIRED",
  "message": "Cần xác thực sinh trắc học người có thẩm quyền trước khi xem hồ sơ bệnh án."
}
```

---

### 4.4. Tầng Giao diện Frontend (`frontend/src/`)

1. **Biometric Login Gate (Màn hình khóa đăng nhập)**:
   - Thay vì vào thẳng Dashboard, hệ thống mặc định đưa người dùng đến trang xác thực:
     * Nút: *"Bắt đầu Quét Khuôn mặt Xác thực"* $\rightarrow$ Bật camera hoặc mở popup Streamlit `?mode=staff_login`.
     * Khi hoàn tất, nhận tín hiệu `postMessage` chứa thông tin Bác sĩ và Token.
2. **Context Quản lý Phiên (`AuthContext.tsx`)**:
   - Lưu trữ `currentUser: { id, fullName, role, department }` và `authToken`.
   - Tự động đính kèm `Bearer <token>` vào mọi yêu cầu axios trong `api.ts`.
3. **Route Guard (`ProtectedRoute.tsx`)**:
   - Nếu `isAuthenticated === false` $\rightarrow$ Tự động chuyển hướng về trang Login Gate, không tải dữ liệu bệnh nhân.
4. **Giao diện làm việc của Bác sĩ**:
   - Thanh Header hiển thị: `👨‍⚕️ Bác sĩ: Dr. Nguyễn Văn A (Khoa Cấp cứu) | [Đăng xuất / Khóa màn hình]`.

---

## 5. Lộ trình Triển khai Kỹ thuật (Implementation Plan)

| Giai đoạn | Nội dung công việc | Kết quả bàn giao |
| :---: | :--- | :--- |
| **P1** | **Database & Migration** | Cập nhật `schema.ts`, tạo bảng `staff` & `staff_embeddings`. Tạo bản ghi seed mẫu Bác sĩ đầu tiên. |
| **P2** | **Backend Auth Services** | Viết service so khớp vector nhân viên `staff-match.ts`, endpoint `POST /api/auth/staff-login`, và `auth-guard.plugin.ts` bảo vệ route bệnh án. |
| **P3** | **AI Pipeline Integration** | Bổ sung `mode=staff_login` trong `streamlit_app/app.py` và `recognition.py` để gửi vector sang API xác thực nhân viên. |
| **P4** | **Frontend Login Gate** | Thêm trang `LoginPage.tsx`, bảo vệ các route bằng `ProtectedRoute.tsx`, lưu token và hiển thị trạng thái nhân viên y tế. |
| **P5** | **Kiểm thử Tích hợp (E2E)** | Thử nghiệm các ca: Bác sĩ quét mặt thành công $\rightarrow$ mở hồ sơ; người lạ quét mặt $\rightarrow$ từ chối; dùng ảnh giả mạo $\rightarrow$ cảnh báo đỏ. |
