import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
import random
import os

from ml_model import GomokuCNN

def generate_killer_puzzles(num_samples=20000):
    """
    Máy tự động đẻ ra các thế cờ "Sống còn" (Chân Mệnh Thiên Tử & Bẫy Sinh Tử)
    Bao gồm cả Tấn công (Mình đi) và Phòng thủ (Địch đi, mình phải chặn)
    """
    states = []
    targets = []
    directions = [(0, 1), (1, 0), (1, 1), (1, -1)] # Ngang, dọc, 2 chéo
    
    print(f"[*] Đang luyện {num_samples} viên Đan dược Sinh tử (Win, Chặn 4, Bẫy Đôi)...")

    for _ in range(num_samples):
        state = np.zeros((2, 15, 15), dtype=np.float32)
        target_r, target_c = -1, -1
        
        # Thêm nhiễu ngẫu nhiên (quân rác) để AI không học vẹt mảng trống
        for _ in range(random.randint(5, 12)):
            state[random.choice([0, 1]), random.randint(0, 14), random.randint(0, 14)] = 1.0

        # Rút thăm ngẫu nhiên 1 trong 4 loại bài tập chí mạng
        puzzle_type = random.choice(["WIN_5", "DEFEND_5", "OPEN_4", "DOUBLE_THREAT"])
        dr, dc = random.choice(directions)
        
        # Chọn tọa độ tâm an toàn để không tràn viền
        r = random.randint(4, 10)
        c = random.randint(4, 10)
        
        # Xóa sạch nhiễu ở khu vực chuẩn bị đặt bẫy (bán kính 3 ô)
        for i in range(-3, 4):
            for j in range(-3, 4):
                if 0 <= r+i < 15 and 0 <= c+j < 15:
                    state[0, r+i, c+j] = 0.0
                    state[1, r+i, c+j] = 0.0

        if puzzle_type == "WIN_5":
            # Mình có 4 quân bị khuyết 1 lỗ ở giữa hoặc 1 đầu -> Điểm Win
            missing_idx = random.randint(0, 4)
            for i in range(5):
                cr, cc = r + i*dr, c + i*dc
                if i == missing_idx:
                    target_r, target_c = cr, cc
                else:
                    state[0, cr, cc] = 1.0 # Cờ mình
                    
        elif puzzle_type == "DEFEND_5":
            # Địch có 4 quân (Blocked Four / Open Four) -> PHẢI CHẶN NGAY LẬP TỨC
            missing_idx = random.randint(0, 4)
            for i in range(5):
                cr, cc = r + i*dr, c + i*dc
                if i == missing_idx:
                    target_r, target_c = cr, cc
                else:
                    state[1, cr, cc] = 1.0 # Cờ địch

        elif puzzle_type == "OPEN_4":
            # Mình có 3 quân hở 2 đầu -> Đi 1 đầu để thành Open 4 (Bẫy chết người)
            # Dãy: [Trống] [X] [X] [X] [Trống]
            target_side = random.choice([0, 4]) # Đánh vào đầu nào cũng được, chọn 1
            for i in range(1, 4):
                state[0, r + i*dr, c + i*dc] = 1.0
            target_r, target_c = r + target_side*dr, c + target_side*dc

        elif puzzle_type == "DOUBLE_THREAT":
            # GÀI BẪY ĐÔI (Chữ thập tử thần): Giao điểm của 2 đường 
            # Đánh vào tâm sẽ tạo ra 2 đường OPEN_THREE cùng lúc
            dr2, dc2 = random.choice([d for d in directions if d != (dr, dc)])
            
            # Vẽ đường 1 (thiếu tâm)
            state[0, r + dr, c + dc] = 1.0
            state[0, r + 2*dr, c + 2*dc] = 1.0
            # Vẽ đường 2 (thiếu tâm)
            state[0, r - dr2, c - dc2] = 1.0
            state[0, r - 2*dr2, c - 2*dc2] = 1.0
            
            target_r, target_c = r, c # Điểm chốt hạ là ngay ngã tư

        # Lưu bài tập
        if 0 <= target_r < 15 and 0 <= target_c < 15:
            states.append(state)
            targets.append(target_r * 15 + target_c)

    return np.array(states), np.array(targets)
def generate_master_puzzles(num_samples=20000):
    """
    Giáo trình Cao học: Khai cuộc bám trung tâm & Đánh liên hoàn (VCF)
    """
    states, targets = [], []
    directions = [(0, 1), (1, 0), (1, 1), (1, -1)]
    
    print(f"[*] Đang luyện {num_samples} bài tập Khai cuộc & VCF...")

    for _ in range(num_samples):
        state = np.zeros((2, 15, 15), dtype=np.float32)
        puzzle_type = random.choice(["OPENING", "VCF_COMBO"])
        
        if puzzle_type == "OPENING":
            # BÀI TẬP KHAI CUỘC: Bàn cờ chỉ có 1-3 quân ở giữa. 
            # Dạy AI phải đánh sát vào các quân đã có.
            r_center, c_center = random.randint(6, 8), random.randint(6, 8)
            state[1, r_center, c_center] = 1.0 # Địch đánh ở giữa
            
            # AI (mình) phải đánh ngay cạnh nó (bán kính 1 ô)
            dr, dc = random.choice(directions + [(-1, 0), (0, -1), (-1, -1), (1, -1)])
            target_r, target_c = r_center + dr, c_center + dc
            
        elif puzzle_type == "VCF_COMBO":
            # BÀI TẬP VCF: Đang có 3 quân, bị địch chặn 1 đầu. 
            # Đánh vào đầu còn lại để thành 4 (ép địch phải chặn tiếp)
            dr, dc = random.choice(directions)
            r = random.randint(4, 10)
            c = random.randint(4, 10)
            
            # Cờ mình có 3 quân
            for i in range(1, 4): state[0, r + i*dr, c + i*dc] = 1.0
            # Địch đã chặn 1 đầu
            state[1, r, c] = 1.0 
            
            # Bắt buộc AI phải đánh đầu còn lại để tạo đòn ép
            target_r, target_c = r + 4*dr, c + 4*dc

        if 0 <= target_r < 15 and 0 <= target_c < 15:
            states.append(state)
            targets.append(target_r * 15 + target_c)

    return np.array(states), np.array(targets)
class FocalLoss(nn.Module):
    def __init__(self, gamma=2.5):
        super(FocalLoss, self).__init__()
        self.gamma = gamma

    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss
        return focal_loss.mean()

def train_specialized():
    # Khởi tạo dữ liệu đặc nhiệm
    X_kill, y_kill = generate_killer_puzzles(num_samples=20000)# Đẻ ra 30k thế cờ chí mạng
    X_master, y_master = generate_master_puzzles(num_samples=20000)

    X_train = np.concatenate((X_kill, X_master), axis=0)
    y_train = np.concatenate((y_kill, y_master), axis=0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n[*] Mở lò luyện Cấm thuật (Phần cứng: {device})")
    
    model = GomokuCNN().to(device)
    
    # BẮT BUỘC NẠP LẠI NÃO CŨ (Để giữ nguyên kiến thức cơ bản)
    if os.path.exists("gomoku_ml_model.pth"):
        model.load_state_dict(torch.load("gomoku_ml_model.pth", map_location=device))
        print("[+] Đã gọi hồn não bộ ResNet cũ lên để rèn tiếp!")
    else:
        print("[!] Không thấy não cũ, sẽ học lại từ đầu (Hơi thiệt).")

    # FINE-TUNING: Learning rate siêu nhỏ để không quên bài cũ
    optimizer = optim.Adam(model.parameters(), lr=0.00005) 
    criterion = FocalLoss(gamma=3.0) # Phạt max khung nếu sai
    
    X_tensor = torch.tensor(X_train).to(device)
    y_tensor = torch.tensor(y_train, dtype=torch.long).to(device)
    
    epochs = 50 # Chỉ cần nhồi 15 vòng là đủ thấm
    batch_size = 64
    num_samples = len(X_train)
    
    print(f"[*] Bắt đầu nhồi {num_samples} thế cờ sinh tử vào đầu AI...")
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        indices = torch.randperm(num_samples)
        
        for i in range(0, num_samples, batch_size):
            batch_idx = indices[i:i+batch_size]
            batch_X = X_tensor[batch_idx]
            batch_y = y_tensor[batch_idx]
            
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            
        avg_loss = total_loss / (num_samples / batch_size)
        print(f"  - Đợt nhồi [{epoch+1}/{epochs}] | Mức độ mơ hồ: {avg_loss:.4f}")
        
        # Cứ học xong 1 epoch là lưu ngay kẻo lỡ
        torch.save(model.state_dict(), "gomoku_ml_model.pth")
                
    print("\n[+] ĐÃ RÈN XONG LỚP SÁT THỦ! File gomoku_ml_model.pth đã được nâng cấp.")

if __name__ == "__main__":
    train_specialized()