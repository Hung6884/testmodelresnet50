import torch
import torch.nn as nn
import torchvision.models as models
import cv2
import numpy as np
import os
from insightface.app import FaceAnalysis

# --- CẤU HÌNH ---
MODEL_PATH = "resnet50_epoch_10.pth"  # Đảm bảo tên file đúng
# Tự động chọn thiết bị (Ưu tiên CPU cho máy cá nhân để đỡ lỗi CUDA)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- 1. ĐỊNH NGHĨA LẠI KIẾN TRÚC MODEL (BẮT BUỘC) ---
# Phải giống hệt lúc train thì mới load được
class FaceResNet50(nn.Module):
    def __init__(self, embedding_size=512):
        super(FaceResNet50, self).__init__()
        # Load khung xương ResNet50 (Không cần weights ImageNet lúc test)
        self.model = models.resnet50(weights=None)
        
        # Sửa lớp cuối y hệt lúc train
        input_features_fc = self.model.fc.in_features
        self.model.fc = nn.Sequential(
            nn.Linear(input_features_fc, embedding_size, bias=False),
            nn.BatchNorm1d(embedding_size)
        )

    def forward(self, x):
        return self.model(x)

# --- 2. KHỞI TẠO CÔNG CỤ CẮT MẶT (INSIGHTFACE) ---
print("Dang khoi tao cong cu cat mat (InsightFace)...")
# providers=['CPUExecutionProvider'] để chạy mượt trên laptop thường
app = FaceAnalysis(name='buffalo_l', providers=['CPUExecutionProvider'])
app.prepare(ctx_id=0, det_size=(640, 640))

# --- 3. LOAD MODEL CỦA BẠN ---
print(f"Dang load model: {MODEL_PATH}")
model = FaceResNet50(embedding_size=512).to(DEVICE)

if os.path.exists(MODEL_PATH):
    # map_location=DEVICE là chìa khóa để load model train trên GPU về máy chạy CPU
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()
    print("✅ Load model thanh cong!")
else:
    print("❌ LOI: Khong tim thay file model!")
    exit()

# --- 4. CÁC HÀM XỬ LÝ ---
def get_embedding(img_path):
    # Đọc ảnh
    img = cv2.imread(img_path)
    if img is None:
        print(f"⚠️ Khong doc duoc anh: {img_path}")
        return None

    # BƯỚC 1: Cắt mặt bằng InsightFace
    faces = app.get(img)
    
    if len(faces) == 0:
        print(f"⚠️ Khong tim thay mat trong: {img_path}")
        return None
    
    # Lấy mặt to nhất
    faces = sorted(faces, key=lambda x: (x.bbox[2]-x.bbox[0])*(x.bbox[3]-x.bbox[1]), reverse=True)
    bbox = faces[0].bbox.astype(int)
    
    # Cắt ảnh (Crop)
    x1, y1, x2, y2 = bbox
    h, w = img.shape[:2]
    # Mở rộng vùng cắt tí xíu cho an toàn
    x1 = max(0, x1); y1 = max(0, y1); x2 = min(w, x2); y2 = min(h, y2)
    face_crop = img[y1:y2, x1:x2]
    
    # BƯỚC 2: Tiền xử lý cho ResNet
    # Resize về 112x112
    face_crop = cv2.resize(face_crop, (112, 112))
    face_crop = cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB)
    
    # Chuẩn hóa (Normalize) - Quan trọng cho ResNet
    face_crop = face_crop / 255.0 # Về [0, 1]
    # Mean & Std chuẩn của ImageNet
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    face_crop = (face_crop - mean) / std
    
    # Chuyển về Tensor (Channel first)
    face_crop = np.transpose(face_crop, (2, 0, 1)).astype(np.float32)
    img_tensor = torch.FloatTensor(face_crop).unsqueeze(0).to(DEVICE)
    
    # BƯỚC 3: Đưa vào Model lấy vector
    with torch.no_grad():
        emb = model(img_tensor)
    return emb.cpu().numpy()[0]

def cosine_sim(emb1, emb2):
    return np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2))

# --- 5. CHẠY THỬ NGHIỆM ---
if __name__ == "__main__":
    print("\n--- BAT DAU TEST ---")
    
    # Thay tên ảnh của bạn vào đây (để cùng thư mục)
    path_1 = "lanlee1.jpg"   # Ảnh nhìn thẳng
    path_2 = "lanlee2.jpg" # Ảnh nghiêng (Test cái này xem ResNet xịn ko)
    path_3 = "anhkien.jpg"        # Ảnh người khác
    
    emb1 = get_embedding(path_1)
    emb2 = get_embedding(path_2)
    emb3 = get_embedding(path_3)
    
    # So sánh
    if emb1 is not None and emb2 is not None:
        score = cosine_sim(emb1, emb2)
        print(f"👉 Chinh chu (Thang vs Nghieng): {score:.4f}")
        
    if emb1 is not None and emb3 is not None:
        score = cosine_sim(emb1, emb3)
        print(f"👉 Voi Nguoi La: {score:.4f}")

    print("\nBam Enter de thoat...")
    input()