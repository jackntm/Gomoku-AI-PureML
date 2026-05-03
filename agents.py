"""
agents.py - Pure Machine Learning Agents for Gomoku
100% No Search Algorithms (No Minimax, No Heuristic)
"""

import random
import numpy as np
import torch
import os
from board import Board, EMPTY, BLACK, WHITE
from ml_model import GomokuCNN

class Agent:
    def __init__(self, player: int, name: str = "Agent"):
        self.player = player
        self.name = name

    def get_move(self, board: Board) -> tuple[int, int] | None:
        raise NotImplementedError

    def __repr__(self):
        return f"{self.name}({'BLACK' if self.player == BLACK else 'WHITE'})"

class HumanAgent(Agent):
    def __init__(self, player: int):
        super().__init__(player, "Người chơi")
        self._pending_move = None

    def set_move(self, row: int, col: int):
        self._pending_move = (row, col)

    def get_move(self, board: Board) -> tuple[int, int] | None:
        move = self._pending_move
        self._pending_move = None
        return move

class RandomAgent(Agent):
    def __init__(self, player: int):
        super().__init__(player, "Bot Ngẫu nhiên")

    def get_move(self, board: Board) -> tuple[int, int] | None:
        moves = board.get_all_empty()
        return random.choice(moves) if moves else None

# ---------------------------------------------------------------------------
# SÁT THỦ PURE ML (10 LEVEL KHÔNG CẦN THUẬT TOÁN)
# ---------------------------------------------------------------------------
class MLAgent(Agent):
    def __init__(self, player: int, level: int = 10, model_path: str = "gomoku_ml_model.pth"):
        super().__init__(player, f"Pure ML (L{level})")
        self.level = max(1, min(10, level))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = GomokuCNN().to(self.device)
        self.model.eval() 
        
        if os.path.exists(model_path):
            self.model.load_state_dict(torch.load(model_path, map_location=self.device, weights_only=True))
        else:
            print("[!] Cảnh báo: Thiếu file .pth")

    def get_move(self, board: Board) -> tuple[int, int] | None:
        if board.is_terminal(): return None

        state_tensor = np.zeros((2, board.size, board.size), dtype=np.float32)
        opponent = board.opponent(self.player)
        
        for r in range(board.size):
            for c in range(board.size):
                if board.grid[r][c] == self.player: state_tensor[0, r, c] = 1.0
                elif board.grid[r][c] == opponent: state_tensor[1, r, c] = 1.0

        tensor_input = torch.tensor(state_tensor).unsqueeze(0).to(self.device)
        with torch.no_grad():
            logits = self.model(tensor_input).squeeze(0).cpu().numpy()
        
        # (Giữ nguyên phần đầu: lấy logits từ model và lấy các ô hợp lệ)
        valid_moves = board.get_all_empty()
        if not valid_moves: return None
        
        valid_indices = [r * board.size + c for r, c in valid_moves]
        valid_logits = logits[valid_indices]

        # ----------------------------------------------------------------
        # CƠ CHẾ 10 LEVEL: TEMPERATURE SCALING (Chuẩn Deep Learning)
        # ----------------------------------------------------------------
        if self.level == 10:
            # Sát thủ (T -> 0): 100% Argmax, đánh chính xác tuyệt đối
            best_idx = valid_indices[np.argmax(valid_logits)]
        else:
            # Nhiệt độ T giảm dần từ Level 1 (T=2.5: Rất ngáo) đến Level 9 (T=0.3: Khá nét)
            # Công thức ánh xạ: L1 -> 2.5, L5 -> 1.5, L9 -> 0.3
            T = 2.5 - (self.level - 1) * 0.275 
            
            # Tránh tràn số (Overflow) bằng cách trừ đi max logit trước khi exp
            shifted_logits = valid_logits - np.max(valid_logits)
            exp_logits = np.exp(shifted_logits / T)
            probabilities = exp_logits / np.sum(exp_logits)
            
            # Chọn nước đi thuận theo xác suất mượt mà (Không phải bốc bừa)
            chosen_valid_idx = np.random.choice(len(valid_indices), p=probabilities)
            best_idx = valid_indices[chosen_valid_idx]

        return (best_idx // board.size, best_idx % board.size)

def create_agent(agent_type: str, player: int, level: int = 10) -> Agent:
    t = agent_type.lower()
    if t == "human": return HumanAgent(player)
    elif t == "random": return RandomAgent(player)
    elif t == "ml": return MLAgent(player, level=level)
    else: raise ValueError(f"Unknown agent type: {agent_type}")