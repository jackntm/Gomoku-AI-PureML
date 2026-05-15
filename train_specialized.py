import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
import random
import os

from ml_model import GomokuNN

class FocalLoss(nn.Module):
    def __init__(self, gamma=2.5):
        super(FocalLoss, self).__init__()
        self.gamma = gamma

    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss
        return focal_loss.mean()

# =====================================================================
# LÒ LUYỆN ALL-IN: ÉP AI ĐÁNH TỐC CHIẾN TỐC THẮNG
# =====================================================================
def generate_all_in_puzzles(num_samples=80000):
    states, targets = [], []
    directions = [(0, 1), (1, 0), (1, 1), (1, -1)] 
    
    print(f"[*] Đang luyện {num_samples} Đan dược All-in (40% Win, 30% Lên 4, 30% Xây dựng/Chặn)...")

    for _ in range(num_samples):
        state = np.zeros((2, 15, 15), dtype=np.float32)
        target_r, target_c = -1, -1
        
        # Thêm nhiễu (quân đánh bừa của Random AI)
        for _ in range(random.randint(2, 8)):
            state[1, random.randint(0, 14), random.randint(0, 14)] = 1.0

        # ÉP TỶ LỆ CHUẨN XÁC THEO Ý BÁC
        puzzle_type = random.choices(
            ["WIN_5", "CREATE_4", "DEFEND_5", "CREATE_3", "CREATE_2"], 
            weights=[40, 30, 10, 10, 10], # 40% win, 30% tạo 4, 30% chia đều còn lại
            k=1
        )[0]
        
        dr, dc = random.choice(directions)
        r = random.randint(4, 10)
        c = random.randint(4, 10)
        
        # Dọn dẹp khoảng trống xung quanh để AI nhìn rõ chuỗi quân
        for i in range(-2, 6):
            for j in range(-2, 6):
                if 0 <= r+i < 15 and 0 <= c+j < 15:
                    state[0, r+i, c+j] = 0.0
                    state[1, r+i, c+j] = 0.0

        # --- 40%: CÓ 4 ĐÁNH 5 (CHỐT HẠ) ---
        if puzzle_type == "WIN_5":
            missing_idx = random.randint(0, 4)
            for i in range(5):
                cr, cc = r + i*dr, c + i*dc
                if i == missing_idx: target_r, target_c = cr, cc
                else: state[0, cr, cc] = 1.0

        # --- 30%: CÓ 3 ĐÁNH 4 ---
        elif puzzle_type == "CREATE_4":
            missing_idx = random.randint(0, 3)
            for i in range(4):
                cr, cc = r + i*dr, c + i*dc
                if i == missing_idx: target_r, target_c = cr, cc
                else: state[0, cr, cc] = 1.0

        # --- 10%: ĐỊCH CÓ 4 PHẢI CHẶN ---
        elif puzzle_type == "DEFEND_5":
            missing_idx = random.randint(0, 4)
            for i in range(5):
                cr, cc = r + i*dr, c + i*dc
                if i == missing_idx: target_r, target_c = cr, cc
                else: state[1, cr, cc] = 1.0

        # --- 10%: CÓ 2 ĐÁNH 3 ---
        elif puzzle_type == "CREATE_3":
            for i in range(1, 3): state[0, r + i*dr, c + i*dc] = 1.0
            target_side = random.choice([0, 3]) 
            target_r, target_c = r + target_side*dr, c + target_side*dc

        # --- 10%: CÓ 1 ĐÁNH 2 ---
        elif puzzle_type == "CREATE_2":
            state[0, r + 1*dr, c + 1*dc] = 1.0
            target_side = random.choice([0, 2])
            target_r, target_c = r + target_side*dr, c + target_side*dc

        # Lưu lại nếu target nằm trong bàn cờ
        if 0 <= target_r < 15 and 0 <= target_c < 15:
            states.append(state)
            targets.append(target_r * 15 + target_c)

    return np.array(states), np.array(targets)


def train_specialized():
    # Gọi sinh 8 vạn ván cờ cực đoan
    X_train, y_train = generate_all_in_puzzles(num_samples=80000)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n[*] Mở lò luyện Cấm thuật All-In (Phần cứng: {device})")
    
    model = GomokuNN().to(device)
    
    if os.path.exists("gomoku_ml_model.pth"):
        model.load_state_dict(torch.load("gomoku_ml_model.pth", map_location=device))
        print("[+] Đã nạp Não bộ cơ bản lên để rèn tiếp!")
    else:
        print("[!] Không thấy não cũ, sẽ học lại từ đầu.")

    # Learning rate cực nhỏ để nó không bị quên bài
    optimizer = optim.Adam(model.parameters(), lr=0.00005) 
    criterion = FocalLoss(gamma=3.0) 
    
    X_tensor = torch.tensor(X_train).to(device)
    y_tensor = torch.tensor(y_train, dtype=torch.long).to(device)
    
    epochs = 1000      
    batch_size = 64    
    num_samples = len(X_train)
    
    best_loss = float('inf')
    patience_counter = 0
    patience = 15      
    
    print(f"[*] Bắt đầu nhồi {num_samples} thế cờ All-in vào đầu AI...")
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
        
        if avg_loss < best_loss:
            best_loss = avg_loss
            patience_counter = 0
            torch.save(model.state_dict(), "gomoku_ml_model.pth")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"\n[!] Early Stopping kích hoạt. Học kỹ quá tẩu hỏa nhập ma. Dừng tại Epoch {epoch+1}.")
                break
                
    print("\n[+] ĐÃ RÈN XONG CẤM THUẬT ALL-IN! File gomoku_ml_model.pth đã được cập nhật.")

if __name__ == "__main__":
    train_specialized()