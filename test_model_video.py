import cv2
import torch
import numpy as np
from insightface.app import FaceAnalysis
import torchvision.models as models
import time

# ================= CẤU HÌNH =================
VIDEO_SOURCE = 0  # 0 là Webcam, hoặc điền đường dẫn file video "test.mp4"
MODEL_PATH = "resnet50_epoch_14.pth" # Tên file model bạn đã tải về
THRESHOLD_RAW = 0.4  # Điểm neo quyết định (Raw Cosine)

# Cấu hình hiển thị
CONFIDENCE_PASS = 80.0  # Nếu quy đổi ra % mà trên 80% thì MỞ CỬA
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# ============================================

# --- 1. HÀM QUY ĐỔI ĐIỂM SỐ (Mapping Logic) ---
def map_score_to_percentage(score, threshold=0.36):
    """
    Quy đổi Raw Cosine sang % Tin cậy cho người dùng dễ hiểu.
    Neo: 0.36 tương đương 80% (Mức an toàn)
    """
    if score <= 0: return 0.0
    if score >= 1.0: return 100.0
    
    if score < threshold:
        # Vùng KHÁC NGƯỜI (0 -> 0.36 mapped về 0 -> 79%)
        percent = (score / threshold) * (CONFIDENCE_PASS - 1)
    else:
        # Vùng GIỐNG NGƯỜI (0.36 -> 1.0 mapped về 80 -> 100%)
        # Công thức nội suy tuyến tính
        percent = CONFIDENCE_PASS + ((score - threshold) / (1 - threshold)) * (100 - CONFIDENCE_PASS)
        
    return min(100.0, round(percent, 1))

# --- 2. KHỞI TẠO HỆ THỐNG ---
print(f"🚀 Đang khởi tạo trên thiết bị: {DEVICE}...")

# A. Load InsightFace (Bản NHẸ - buffalo_s để đỡ lag)
# Lần đầu chạy nó sẽ tải khoảng 200MB, đợi chút nhé
app = FaceAnalysis(name='buffalo_s', providers=['CPUExecutionProvider'])
app.prepare(ctx_id=0, det_size=(640, 640)) 

# B. Load Model ResNet50
class FaceResNet50(torch.nn.Module):
    def __init__(self, embedding_size=512):
        super(FaceResNet50, self).__init__()
        self.model = models.resnet50(weights=None)
        self.model.fc = torch.nn.Sequential(
            torch.nn.Linear(self.model.fc.in_features, embedding_size, bias=False),
            torch.nn.BatchNorm1d(embedding_size)
        )
    def forward(self, x): return self.model(x)

model = FaceResNet50(embedding_size=512).to(DEVICE)
try:
    if torch.cuda.is_available():
        checkpoint = torch.load(MODEL_PATH)
    else:
        checkpoint = torch.load(MODEL_PATH, map_location=torch.device('cpu'))
    model.load_state_dict(checkpoint)
    model.eval()
    print("✅ Đã load Model ResNet50 thành công!")
except Exception as e:
    print(f"❌ LỖI: Không tìm thấy file {MODEL_PATH}. Hãy kiểm tra lại tên file!")
    exit()

# C. Hàm lấy vector (Embedding)
def get_embedding(img):
    # InsightFace detect
    faces = app.get(img)
    if len(faces) == 0: return None
    # Lấy mặt to nhất
    face = sorted(faces, key=lambda x: (x.bbox[2]-x.bbox[0])*(x.bbox[3]-x.bbox[1]), reverse=True)[0]
    
    # Crop & Align
    bbox = face.bbox.astype(int)
    h, w = img.shape[:2]
    x1 = max(0, bbox[0]); y1 = max(0, bbox[1])
    x2 = min(w, bbox[2]); y2 = min(h, bbox[3])
    face_img = img[y1:y2, x1:x2]
    
    if face_img.size == 0: return None

    # Preprocess cho ResNet
    face_img = cv2.resize(face_img, (112, 112))
    face_img = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
    face_img = face_img / 255.0
    mean = np.array([0.485, 0.456, 0.406]); std = np.array([0.229, 0.224, 0.225])
    face_img = (face_img - mean) / std
    
    face_tensor = torch.FloatTensor(np.transpose(face_img, (2, 0, 1))).unsqueeze(0).to(DEVICE)
    
    with torch.no_grad():
        emb = model(face_tensor)
    return emb.cpu().numpy()[0]

# --- 3. ĐĂNG KÝ ẢNH MẪU ---
# Thay tên ảnh của bạn vào đây
IMG_MAU_NAME = "cam.jpg" 
print(f"📸 Đang tạo dữ liệu mẫu từ: {IMG_MAU_NAME}...")
img_mau = cv2.imread(IMG_MAU_NAME)

if img_mau is None:
    print(f"⚠️ Cảnh báo: Không đọc được ảnh {IMG_MAU_NAME}. Vui lòng kiểm tra lại!")
    vector_mau = None
else:
    vector_mau = get_embedding(img_mau)
    if vector_mau is None:
        print("⚠️ Ảnh mẫu không tìm thấy mặt! Hãy chọn ảnh rõ nét hơn.")
    else:
        print("✅ Dữ liệu mẫu đã sẵn sàng!")

# --- 4. CHẠY CAMERA ---
cap = cv2.VideoCapture(VIDEO_SOURCE)
# Giảm độ phân giải Camera xuống HD (720p) hoặc VGA (480p) để chạy nhanh hơn
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

print("\n🎥 BẮT ĐẦU CAMERA... (Bấm 'Q' để thoát)")

while True:
    ret, frame = cap.read()
    if not ret: break
    
    # Mẹo Tăng Tốc: Resize khung hình nhỏ lại để detect nhanh hơn
    # Xử lý trên bản nhỏ (frame_small), Vẽ lên bản gốc (frame)
    scale_factor = 0.5
    frame_small = cv2.resize(frame, (0,0), fx=scale_factor, fy=scale_factor)
    
    faces = app.get(frame_small)
    
    for face in faces:
        # Scale tọa độ về khung hình gốc
        bbox = (face.bbox / scale_factor).astype(int)
        x1, y1, x2, y2 = bbox
        
        # Cắt mặt từ bản gốc (cho nét) để nhận diện
        h, w = frame.shape[:2]
        x1 = max(0, x1); y1 = max(0, y1); x2 = min(w, x2); y2 = min(h, y2)
        face_crop = frame[y1:y2, x1:x2]
        
        if face_crop.size == 0: continue
        
        # Mặc định là Unknown
        name = "Unknown"
        color = (0, 0, 255) # Đỏ
        percent = 0.0
        
        # Nếu đã có vector mẫu thì so sánh
        if vector_mau is not None:
            try:
                # Xử lý ảnh crop để đưa vào ResNet
                face_input = cv2.resize(face_crop, (112, 112))
                face_input = cv2.cvtColor(face_input, cv2.COLOR_BGR2RGB)
                face_input = face_input / 255.0
                mean = np.array([0.485, 0.456, 0.406]); std = np.array([0.229, 0.224, 0.225])
                face_input = (face_input - mean) / std
                face_tensor = torch.FloatTensor(np.transpose(face_input, (2, 0, 1))).unsqueeze(0).to(DEVICE)
                
                with torch.no_grad():
                    emb_curr = model(face_tensor).cpu().numpy()[0]
                
                # Tính Cosine
                raw_score = np.dot(emb_curr, vector_mau) / (np.linalg.norm(emb_curr) * np.linalg.norm(vector_mau))
                
                # Quy đổi ra %
                percent = map_score_to_percentage(raw_score, threshold=THRESHOLD_RAW)
                
                # Logic hiển thị
                if percent >= CONFIDENCE_PASS:
                    name = f"BOSS ({percent}%)"
                    color = (0, 255, 0) # Xanh lá
                else:
                    name = f"Guest ({percent}%)"
                    color = (0, 0, 255) # Đỏ
                    
            except Exception as e:
                print(e)
                pass
        
        # Vẽ giao diện
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        # Vẽ nền chữ cho dễ đọc
        cv2.rectangle(frame, (x1, y1-30), (x1+200, y1), color, -1)
        cv2.putText(frame, name, (x1+5, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    cv2.imshow('Face Recognition System (ResNet50)', frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()