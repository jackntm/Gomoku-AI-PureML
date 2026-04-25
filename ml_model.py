import torch
import torch.nn as nn
import torch.nn.functional as F

class MultiScaleBlock(nn.Module):
    """
    Cốt lõi Pure ML dựa trên ý tưởng của bác: 
    Ép AI nhìn bàn cờ qua nhiều lăng kính khác nhau (3x3, 5x5, 7x7) cùng 1 lúc.
    """
    def __init__(self, in_channels, out_channels):
        super(MultiScaleBlock, self).__init__()
        
        # Lăng kính 1: Nhìn hẹp (3x3) - Phát hiện các cụm 2, cụm 3 quân
        self.conv3 = nn.Conv2d(in_channels, out_channels // 3, kernel_size=3, padding=1)
        
        # Lăng kính 2: Nhìn vừa (5x5) - Quét các bẫy 4 và khoảng trống
        self.conv5 = nn.Conv2d(in_channels, out_channels // 3, kernel_size=5, padding=2)
        
        # Lăng kính 3: Nhìn rộng (7x7) - Quét các thế cờ dài, gài bẫy 2 đầu
        self.conv7 = nn.Conv2d(in_channels, out_channels - 2*(out_channels//3), kernel_size=7, padding=3)
        
        self.bn = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        # AI cùng lúc "nhìn" bằng cả 3 con mắt
        out3 = self.conv3(x)
        out5 = self.conv5(x)
        out7 = self.conv7(x)
        
        # Gộp tất cả góc nhìn lại thành một trực giác duy nhất
        out = torch.cat([out3, out5, out7], dim=1)
        return F.relu(self.bn(out))

class GomokuCNN(nn.Module):
    def __init__(self, board_size=15):
        super(GomokuCNN, self).__init__()
        self.board_size = board_size
        
        # Đầu vào 2 kênh (Cờ mình, cờ địch)
        self.conv_initial = nn.Conv2d(2, 64, kernel_size=3, padding=1)
        self.bn_initial = nn.BatchNorm2d(64)
        
        # Thay thế ResBlock bằng 5 Lớp Mắt Đa Tiêu Cự (Hoàn toàn thuần Deep Learning)
        self.layer1 = MultiScaleBlock(64, 128)
        self.layer2 = MultiScaleBlock(128, 128)
        self.layer3 = MultiScaleBlock(128, 128)
        self.layer4 = MultiScaleBlock(128, 128)
        self.layer5 = MultiScaleBlock(128, 64)
        
        # Xuất ra dự đoán cho 225 ô
        self.conv_final = nn.Conv2d(64, 1, kernel_size=1) 
        self.fc = nn.Linear(board_size * board_size, board_size * board_size)

    def forward(self, x):
        x = F.relu(self.bn_initial(self.conv_initial(x)))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.layer5(x)
        
        x = self.conv_final(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x