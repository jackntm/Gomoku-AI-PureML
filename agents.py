"""
agents.py - Game-playing Agents for Gomoku

Agents:
  - RandomAgent      : picks a random valid move
  - MinimaxAgent     : Alpha-Beta Pruning with configurable depth (level 1-10)
  - HumanAgent       : placeholder (move provided externally)

Level mapping (1-10):
  Level  1-2  -> depth 1  (poor)
  Level  3-4  -> depth 2  (below average)
  Level  5-6  -> depth 3  (average)
  Level  7-8  -> depth 4  (good)
  Level  9    -> depth 5  (strong)
  Level 10    -> depth 6  (expert)
"""

import random
import math
import time
from board import Board, EMPTY, BLACK, WHITE
from heuristic import evaluate_board, get_sorted_moves, SCORE
import numpy as np
import torch
import os
from ml_model import GomokuCNN


# ---------------------------------------------------------------------------
# Level → depth table
# ---------------------------------------------------------------------------

LEVEL_TO_DEPTH = {
    1: 1, 2: 1,
    3: 2, 4: 2,
    5: 3, 6: 3,
    7: 4, 8: 4,
    9: 5,
    10: 6,
}

# Maximum number of candidate moves considered at each node (move ordering)
LEVEL_TO_CANDIDATES = {
    1: 5,  2: 8,
    3: 8,  4: 10,
    5: 10, 6: 12,
    7: 12, 8: 14,
    9: 15,
    10: 20,
}


# ---------------------------------------------------------------------------
# Base Agent
# ---------------------------------------------------------------------------

class Agent:
    """Abstract base class for all agents."""

    def __init__(self, player: int, name: str = "Agent"):
        self.player = player
        self.name = name

    def get_move(self, board: Board) -> tuple[int, int] | None:
        raise NotImplementedError

    def __repr__(self):
        return f"{self.name}(player={'BLACK' if self.player == BLACK else 'WHITE'})"


# ---------------------------------------------------------------------------
# Human Agent (move injected from outside, e.g., UI)
# ---------------------------------------------------------------------------

class HumanAgent(Agent):
    def __init__(self, player: int):
        super().__init__(player, "Human")
        self._pending_move: tuple[int, int] | None = None

    def set_move(self, row: int, col: int):
        self._pending_move = (row, col)

    def get_move(self, board: Board) -> tuple[int, int] | None:
        move = self._pending_move
        self._pending_move = None
        return move


# ---------------------------------------------------------------------------
# Random Agent (baseline)
# ---------------------------------------------------------------------------

class RandomAgent(Agent):
    def __init__(self, player: int, seed: int | None = None):
        super().__init__(player, "Random")
        self.rng = random.Random(seed)

    def get_move(self, board: Board) -> tuple[int, int] | None:
        moves = board.get_candidate_moves(radius=1)
        if not moves:
            moves = board.get_all_empty()
        if not moves:
            return None
        return self.rng.choice(moves)


# ---------------------------------------------------------------------------
# Minimax Agent with Alpha-Beta Pruning
# ---------------------------------------------------------------------------

class MinimaxAgent(Agent):
    """
    Alpha-Beta Pruning Minimax agent.
    - Iterative deepening for time control (optional).
    - Move ordering via heuristic scoring for efficiency.
    - Configurable level 1-10.
    """

    def __init__(self, player: int, level: int = 5, time_limit: float | None = None):
        level = max(1, min(10, level))
        super().__init__(player, f"Minimax(L{level})")
        self.level = level
        self.depth = LEVEL_TO_DEPTH[level]
        self.max_candidates = LEVEL_TO_CANDIDATES[level]
        self.time_limit = time_limit  # seconds; None = no limit
        self._nodes_searched = 0
        self._start_time = 0.0

    def get_move(self, board: Board) -> tuple[int, int] | None:
        if board.is_terminal():
            return None

        self._nodes_searched = 0
        self._start_time = time.time()

        # First move: center
        if board.move_count() == 0:
            c = board.size // 2
            return (c, c)

        # Immediate win or block
        urgent = self._find_urgent_move(board)
        if urgent:
            return urgent

        best_move = None
        best_score = -math.inf
        alpha = -math.inf
        beta = math.inf

        scored_moves = get_sorted_moves(board, self.player)[:self.max_candidates]

        for _, (r, c) in scored_moves:
            board.make_move(r, c, self.player)
            score = self._minimax(board, self.depth - 1, alpha, beta, False)
            board.undo_move()

            if score > best_score:
                best_score = score
                best_move = (r, c)
            alpha = max(alpha, best_score)

        return best_move

    def _minimax(self, board: Board, depth: int, alpha: float, beta: float, is_maximizing: bool) -> float:
        self._nodes_searched += 1

        if board.is_terminal():
            return evaluate_board(board, self.player)

        if depth == 0:
            return evaluate_board(board, self.player)

        # Time check (if limit set)
        if self.time_limit and (self._nodes_searched % 500 == 0):
            if time.time() - self._start_time > self.time_limit:
                return evaluate_board(board, self.player)

        current_player = self.player if is_maximizing else board.opponent(self.player)
        scored_moves = get_sorted_moves(board, current_player)[:self.max_candidates]

        if is_maximizing:
            value = -math.inf
            for _, (r, c) in scored_moves:
                board.make_move(r, c, current_player)
                value = max(value, self._minimax(board, depth - 1, alpha, beta, False))
                board.undo_move()
                alpha = max(alpha, value)
                if alpha >= beta:
                    break  # Beta cutoff
            return value
        else:
            value = math.inf
            for _, (r, c) in scored_moves:
                board.make_move(r, c, current_player)
                value = min(value, self._minimax(board, depth - 1, alpha, beta, True))
                board.undo_move()
                beta = min(beta, value)
                if alpha >= beta:
                    break  # Alpha cutoff
            return value

    def _find_urgent_move(self, board: Board) -> tuple[int, int] | None:
        """
        Check if we can win immediately, or must block opponent's immediate win.
        Returns the urgent move or None.
        """
        opponent = board.opponent(self.player)
        win_threshold = SCORE["OPEN_FOUR"]

        # 1. Check winning move for self
        for r, c in board.get_candidate_moves():
            board.grid[r][c] = self.player
            if board._check_win(r, c, self.player):
                board.grid[r][c] = EMPTY
                return (r, c)
            board.grid[r][c] = EMPTY

        # 2. Block opponent's winning move
        for r, c in board.get_candidate_moves():
            board.grid[r][c] = opponent
            if board._check_win(r, c, opponent):
                board.grid[r][c] = EMPTY
                return (r, c)
            board.grid[r][c] = EMPTY

        return None

    def get_stats(self) -> dict:
        return {
            "nodes_searched": self._nodes_searched,
            "time_elapsed": time.time() - self._start_time,
            "depth": self.depth,
            "level": self.level,
        }

class MLAgent(Agent):
    def __init__(self, player: int, model_path: str = "gomoku_ml_model.pth"):
        super().__init__(player, "AI Học Máy (ML)")
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = GomokuCNN().to(self.device)
        self.model.eval() # Chế độ dự đoán
        
        if os.path.exists(model_path):
            self.model.load_state_dict(torch.load(model_path, map_location=self.device))
            print(f"[*] Đã nạp trí nhớ từ {model_path}")
        else:
            print("[!] Cảnh báo: Chưa có trí nhớ, AI sẽ đánh Random.")

    def get_move(self, board: Board) -> tuple[int, int] | None:
        if board.is_terminal(): return None

        # Dịch bàn cờ sang Tensor 2 kênh (Mình và Địch)
        state_tensor = np.zeros((2, board.size, board.size), dtype=np.float32)
        opponent = board.opponent(self.player)
        
        for r in range(board.size):
            for c in range(board.size):
                if board.grid[r][c] == self.player:
                    state_tensor[0, r, c] = 1.0
                elif board.grid[r][c] == opponent:
                    state_tensor[1, r, c] = 1.0

        # Đưa vào não bộ
        tensor_input = torch.tensor(state_tensor).unsqueeze(0).to(self.device)
        with torch.no_grad():
            output = self.model(tensor_input).squeeze(0).cpu().numpy()
        
        # Trừng phạt các ô đã có cờ để không đánh đè lên
        for r in range(board.size):
            for c in range(board.size):
                if board.grid[r][c] != EMPTY:
                    output[r * board.size + c] = -float('inf')
                    
        # Chọn ô có điểm cao nhất
        best_idx = np.argmax(output)
        return (best_idx // board.size, best_idx % board.size)
# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def create_agent(agent_type: str, player: int, level: int = 5) -> Agent:
    """
    Factory function to create agents by type string.
    agent_type: 'human', 'random', 'minimax'
    """
    t = agent_type.lower()
    if t == "human":
        return HumanAgent(player)
    elif t == "random":
        return RandomAgent(player)
    elif t == "minimax":
        return MinimaxAgent(player, level=level)
    else:
        raise ValueError(f"Unknown agent type: {agent_type}")