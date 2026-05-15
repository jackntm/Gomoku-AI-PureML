import torch
import torch.nn as nn
import torch.nn.functional as F

class GomokuNN(nn.Module):
    """
    Kiến trúc Mạng Nơ-ron truyền thẳng (MLP/Feedforward Neural Network)
    - Tuân thủ yêu cầu: Sử dụng Neural Network cơ bản, số lượng layer thấp.
    - Tích hợp Dropout: Giúp mô hình không bị học vẹt (Overfitting).
    """
    def __init__(self, board_size=15):
        super(GomokuNN, self).__init__()
        self.board_size = board_size
        
        # Đầu vào: 2 kênh (Quân mình, Quân địch) x 15 x 15 = 450 nơ-ron
        input_neurons = 2 * board_size * board_size
        # Đầu ra: 225 ô (Xác suất nước đi cho từng ô)
        output_neurons = board_size * board_size
        
        # --- Cấu trúc 3 lớp ẩn (Hidden Layers) ---
        # Lớp 1: 450 -> 512
        self.fc1 = nn.Linear(input_neurons, 512)
        self.dropout1 = nn.Dropout(p=0.3) # Tắt ngẫu nhiên 30% nơ-ron khi train
        
        # Lớp 2: 512 -> 256
        self.fc2 = nn.Linear(512, 256)
        self.dropout2 = nn.Dropout(p=0.3)
        
        # Lớp 3: 256 -> 256
        self.fc3 = nn.Linear(256, 256)
        self.dropout3 = nn.Dropout(p=0.3)
        
        # Lớp đầu ra (Output Layer)
        self.out = nn.Linear(256, output_neurons)

    def forward(self, x):
        # Bước 1: Đập phẳng ma trận 2D thành Vector 1D để đưa vào MLP
        # (Batch_size, 2, 15, 15) -> (Batch_size, 450)
        x = x.view(x.size(0), -1)
        
        # Bước 2: Truyền qua các lớp ẩn kèm hàm kích hoạt ReLU và Dropout
        x = F.relu(self.fc1(x))
        x = self.dropout1(x)
        
        x = F.relu(self.fc2(x))
        x = self.dropout2(x)
        
        x = F.relu(self.fc3(x))
        x = self.dropout3(x)
        
        # Bước 3: Xuất kết quả cuối cùng (Logits)
        x = self.out(x)
        return x