import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
import glob
import os
import sys
import random

from ml_model import GomokuCNN

# =====================================================================
# 1. CẤM THUẬT FOCAL LOSS: Phạt nặng tội "ngu"
# =====================================================================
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
# 2. MÁY TẠO BÀI TẬP HIỂM (Curriculum Learning) - Ý TƯỞNG CỦA BÁC!
# =====================================================================
def generate_critical_situations(num_samples=10000):
    """
    Tự động đẻ ra các thế cờ: Địch có 3, Địch có 4, Mình có 4... 
    kèm theo ít nhiễu (noise) để ép AI học cách nhìn đúng vào trọng tâm.
    """
    states, targets = [], []
    directions = [(0, 1), (1, 0), (1, 1), (1, -1)] # Ngang, Dọc, Chéo sắc, Chéo huyền
    
    print(f"[*] Đang tự động tạo {num_samples * 4} bài tập tình huống sinh tử (Chặn 3, Chặn 4, Win 5)...")

    for _ in range(num_samples):
        # Chọn ngẫu nhiên độ dài bẫy (3 hoặc 4) và hướng đi
        length = random.choice([3, 4])
        dr, dc = random.choice(directions)
        
        # Chọn ngẫu nhiên vị trí sao cho không bị tràn viền
        r = random.randint(0, 14 - max(0, dr * 5) + min(0, dr * 5))
        c = random.randint(0, 14 - max(0, dc * 5) + min(0, dc * 5))
        
        # Tạo 4 loại bài tập cho cùng 1 vị trí
        for puzzle_type in ["win_5", "block_4", "create_4", "block_3"]:
            state = np.zeros((2, 15, 15), dtype=np.float32)
            
            # Thêm "nhiễu" (các quân cờ rác rải rác) để AI không học vẹt
            num_noise = random.randint(5, 15)
            for _ in range(num_noise):
                nr, nc = random.randint(0, 14), random.randint(0, 14)
                state[random.choice([0, 1]), nr, nc] = 1.0
            
            target_r, target_c = -1, -1

            # Xóa nhiễu ở khu vực chuẩn bị đặt bẫy
            for i in range(-1, length + 1):
                cr, cc = r + i*dr, c + i*dc
                if 0 <= cr < 15 and 0 <= cc < 15:
                    state[0, cr, cc] = 0.0
                    state[1, cr, cc] = 0.0

            if puzzle_type == "win_5":
                # Mình có 4 quân -> Phải đánh ô thứ 5 để Win
                for i in range(4): state[0, r + i*dr, c + i*dc] = 1.0
                target_r, target_c = r + 4*dr, c + 4*dc
                
            elif puzzle_type == "block_4":
                # Địch có 4 quân -> Phải chặn ngay lập tức
                for i in range(4): state[1, r + i*dr, c + i*dc] = 1.0
                target_r, target_c = r + 4*dr, c + 4*dc
                
            elif puzzle_type == "create_4":
                # Mình có 3 quân -> Phải đánh để tạo 4
                for i in range(1, 4): state[0, r + i*dr, c + i*dc] = 1.0
                target_r, target_c = r, c # Đánh vào đầu dãy
                
            elif puzzle_type == "block_3":
                # Địch có 3 quân thoáng 2 đầu -> Phải chặn 1 đầu
                for i in range(1, 4): state[1, r + i*dr, c + i*dc] = 1.0
                target_r, target_c = r, c # Chặn đầu

            # Chỉ lưu nếu target hợp lệ trên bàn cờ
            if 0 <= target_r < 15 and 0 <= target_c < 15:
                states.append(state)
                targets.append(target_r * 15 + target_c)

    return states, targets

# =====================================================================
# 3. ĐỌC DATA TỪ FILE PSQ (Giữ nguyên như cũ)
# =====================================================================
def load_and_augment_data(folder_path="psq_data", max_files=2000):
    search_pattern = os.path.join(folder_path, "**", "*.psq")
    psq_files = glob.glob(search_pattern, recursive=True)
    if not psq_files:
        print(f"[!] LỖI: Thư mục '{folder_path}' trống!")
        sys.exit(1)

    random.shuffle(psq_files)
    psq_files = psq_files[:max_files]
    states, targets = [], []
    
    print(f"\n[*] Đang nạp {len(psq_files)} file kinh nghiệm tổng hợp...")
    for idx, filepath in enumerate(psq_files):
        grid = np.zeros((15, 15), dtype=int)
        turn = 1 
        with open(filepath, 'r') as f:
            for line in f:
                parts = line.strip().split(',')
                if len(parts) < 2: continue
                try:
                    c, r = int(parts[0]) - 1, int(parts[1]) - 1
                    if not (0 <= r < 15 and 0 <= c < 15): continue
                    if grid[r][c] != 0: break
                    
                    state = np.zeros((2, 15, 15), dtype=np.float32)
                    opp = 2 if turn == 1 else 1
                    state[0][grid == turn] = 1.0
                    state[1][grid == opp] = 1.0
                    
                    # Augmentation (Phân thân x8)
                    for k in range(4): 
                        rot_state = np.rot90(state, k, axes=(1, 2))
                        states.append(rot_state.copy())
                        r_rot, c_rot = np.unravel_index(r * 15 + c, (15, 15))
                        for _ in range(k): r_rot, c_rot = c_rot, 14 - r_rot
                        targets.append(r_rot * 15 + c_rot)

                        flip_state = np.flip(rot_state, axis=2)
                        states.append(flip_state.copy())
                        r_flip, c_flip = r_rot, 14 - c_rot
                        targets.append(r_flip * 15 + c_flip)
                        
                    grid[r][c] = turn
                    turn = opp
                except ValueError:
                    continue
    return states, targets

# =====================================================================
# 4. LÒ LUYỆN DUNG HỢP (Kinh nghiệm thực chiến + Bài tập tình huống)
# =====================================================================
def train_model():
    # 1. Đọc data thực chiến
    psq_states, psq_targets = load_and_augment_data("psq_data", max_files=2000)
    
    # 2. Sinh data tình huống hiểm (Theo ý tưởng của bác)
    syn_states, syn_targets = generate_critical_situations(num_samples=10000)
    
    # 3. Trộn chung thành Siêu Bí Kíp
    X_train = np.array(psq_states + syn_states)
    y_train = np.array(psq_targets + syn_targets)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n[*] Lò luyện bắt đầu nung bằng phần cứng: {device}")
    print(f"[*] Tổng số thế cờ (Thực chiến + Bài tập ép não): {len(X_train)}")
    
    model = GomokuCNN().to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = FocalLoss(gamma=3.0) # Vẫn dùng Focal Loss đánh đòn
    
    X_tensor = torch.tensor(X_train).to(device)
    y_tensor = torch.tensor(y_train, dtype=torch.long).to(device)
    
    epochs = 40
    batch_size = 64
    num_samples = len(X_train)
    
    best_loss = float('inf')
    patience_counter = 0
    patience = 6
    
    print(f"[*] Tiến hành rèn não...")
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
        print(f"  - Epoch [{epoch+1}/{epochs}] | Loss: {avg_loss:.4f}")
        
        if avg_loss < best_loss:
            best_loss = avg_loss
            patience_counter = 0
            torch.save(model.state_dict(), "gomoku_ml_model.pth")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"\n[!] AI đã học thuộc làu cả bài tập lẫn thực chiến. CHỐT HẠ!")
                break
                
    print("\n[+] HOÀN THÀNH! Não bộ Tối thượng đã được lưu.")

if __name__ == "__main__":
    train_model()