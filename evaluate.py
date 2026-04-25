"""
evaluate.py - Evaluation Framework for Gomoku Agents

Functions:
  - play_game()        : Plays a single game between two agents
  - evaluate_agents()  : Runs N games between two agents and reports stats
  - run_gauntlet()     : Runs MinimaxAgent at each level vs RandomAgent
  - benchmark_levels() : Pits all levels against each other in round-robin
"""

import time
import random
from board import Board, BLACK, WHITE, EMPTY
from agents import Agent, RandomAgent, MinimaxAgent, HumanAgent


def play_game(
    agent_black: Agent,
    agent_white: Agent,
    board_size: int = 15,
    verbose: bool = False,
    max_moves: int = 225,
) -> dict:
    board = Board(board_size)
    agents = {BLACK: agent_black, WHITE: agent_white}
    turn = BLACK
    start = time.time()

    for move_num in range(max_moves):
        if board.is_terminal():
            break

        agent = agents[turn]
        move = agent.get_move(board)

        if move is None:
            break

        r, c = move
        board.make_move(r, c, turn)

        if verbose:
            sym = "●" if turn == BLACK else "○"
            print(f"  Move {move_num+1}: {agent.name} [{sym}] -> ({r},{c})")

        turn = WHITE if turn == BLACK else BLACK

    duration = time.time() - start
    winner_str = {BLACK: "BLACK", WHITE: "WHITE", EMPTY: "DRAW"}[board.winner]

    return {
        "winner": board.winner,
        "winner_str": winner_str,
        "total_moves": board.move_count(),
        "duration": duration,
        "board": board,
    }


def evaluate_agents(
    agent_1: Agent,  # Đại diện AI 1 (Mặc định đi trước)
    agent_2: Agent,  # Đại diện AI 2 (Mặc định đi sau)
    num_games: int = 10,
    board_size: int = 15,
    verbose: bool = True,
    swap_colors: bool = False,
) -> dict:
    ag1_name = agent_1.name
    ag2_name = agent_2.name
    ag1_wins = 0
    ag2_wins = 0
    draws = 0
    total_moves = 0
    total_time = 0.0

    for game_i in range(num_games):
        # Nếu bật luân phiên: agent_1 sẽ cầm Trắng ở các ván chẵn (index lẻ 1, 3, 5...)
        is_ag1_black = not (swap_colors and game_i % 2 == 1)
        
        if is_ag1_black:
            ag_b, ag_w = agent_1, agent_2
        else:
            ag_b, ag_w = agent_2, agent_1

        # Gán lại đúng màu cho agent ở ván này
        ag_b.player = BLACK
        ag_w.player = WHITE

        result = play_game(ag_b, ag_w, board_size=board_size)
        
        winner_color = result["winner"]
        if winner_color == BLACK:
            winner_name = ag_b.name
            if is_ag1_black: ag1_wins += 1
            else: ag2_wins += 1
        elif winner_color == WHITE:
            winner_name = ag_w.name
            if is_ag1_black: ag2_wins += 1
            else: ag1_wins += 1
        else:
            winner_name = "DRAW"
            draws += 1

        total_moves += result["total_moves"]
        total_time += result["duration"]

        if verbose:
            color_str = "BLACK" if winner_color == BLACK else ("WHITE" if winner_color == WHITE else "DRAW ")
            print(f"  Game {game_i+1:2d}: Winner= {winner_name:13s} ({color_str}) | "
                  f"Moves={result['total_moves']:3d} | Time={result['duration']:.2f}s")

    # Phục hồi màu mặc định
    agent_1.player = BLACK
    agent_2.player = WHITE

    summary = {
        "agent1_wins": ag1_wins,
        "agent2_wins": ag2_wins,
        "draws": draws,
        "num_games": num_games,
        "avg_moves": total_moves / num_games,
        "avg_time": total_time / num_games,
        "agent1_win_rate": ag1_wins / num_games,
        "agent2_win_rate": ag2_wins / num_games,
    }

    if verbose:
        print(f"\n  --- Summary ({num_games} games) ---")
        print(f"  {ag1_name:18s} : {ag1_wins} wins ({summary['agent1_win_rate']*100:.1f}%)")
        print(f"  {ag2_name:18s} : {ag2_wins} wins ({summary['agent2_win_rate']*100:.1f}%)")
        print(f"  Draws              : {draws}")
        print(f"  Avg moves/game     : {summary['avg_moves']:.1f}")
        print(f"  Avg time/game      : {summary['avg_time']:.2f}s")

    return summary


def run_gauntlet(
    num_games: int = 10,
    board_size: int = 15,
    verbose: bool = True
) -> list[dict]:
    print("=" * 60)
    print("GAUNTLET: MinimaxAgent (each level) vs RandomAgent")
    print("=" * 60)

    results = []
    for level in range(1, 11):
        print(f"\nLevel {level:2d} vs Random (Luân phiên đi trước):")
        minimax = MinimaxAgent(BLACK, level=level)
        random_ag = RandomAgent(WHITE)
        stats = evaluate_agents(minimax, random_ag, num_games=num_games,
                                 board_size=board_size, verbose=verbose, swap_colors=True)
        stats["level"] = level
        results.append(stats)

    print("\n" + "=" * 60)
    print("GAUNTLET RESULTS SUMMARY")
    print("=" * 60)
    print(f"{'Level':>6} | {'Win Rate':>9} | {'Avg Moves':>10} | {'Avg Time':>9}")
    print("-" * 45)
    for r in results:
        print(f"  L{r['level']:2d}   |  {r['agent1_win_rate']*100:5.1f}%   | "
              f"  {r['avg_moves']:6.1f}    |  {r['avg_time']:6.2f}s")
    return results


def benchmark_levels(
    levels: list[int] = None,
    num_games: int = 4,
    verbose: bool = False
) -> dict:
    if levels is None:
        levels = [1, 3, 5, 7, 9]

    print("=" * 60)
    print(f"ROUND-ROBIN TOURNAMENT: Levels {levels}")
    print("=" * 60)

    wins = {l: 0 for l in levels}
    games_played = {l: 0 for l in levels}

    for i, l1 in enumerate(levels):
        for l2 in levels[i + 1:]:
            print(f"\n  Level {l1} vs Level {l2} ({num_games} games, Luân phiên):")
            ag1 = MinimaxAgent(BLACK, level=l1)
            ag2 = MinimaxAgent(WHITE, level=l2)
            stats = evaluate_agents(ag1, ag2, num_games=num_games,
                                    board_size=15, verbose=verbose, swap_colors=True)
            wins[l1] += stats["agent1_wins"]
            wins[l2] += stats["agent2_wins"]
            games_played[l1] += num_games
            games_played[l2] += num_games

    print("\n" + "=" * 60)
    print("TOURNAMENT STANDINGS")
    print("=" * 60)
    standings = sorted(levels, key=lambda l: wins[l] / max(games_played[l], 1), reverse=True)
    for l in standings:
        gp = games_played[l]
        wr = wins[l] / gp if gp else 0
        print(f"  Level {l:2d}: {wins[l]:3d}/{gp:3d} wins ({wr*100:.1f}%)")

    return {"wins": wins, "games_played": games_played}


if __name__ == "__main__":
    print("Quick demo: Minimax L5 vs Random (3 games)")
    ag1 = MinimaxAgent(BLACK, level=5)
    ag2 = RandomAgent(WHITE)
    evaluate_agents(ag1, ag2, num_games=3, verbose=True, swap_colors=True)