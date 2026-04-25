"""
main.py - Entry point for Gomoku AI Project

Usage:
  python main.py              -> Launch GUI (default)
  python main.py --eval       -> Run evaluation: Minimax vs Random (10 games)
  python main.py --gauntlet   -> Run gauntlet: all levels vs Random
  python main.py --benchmark  -> Run round-robin between selected levels
  python main.py --nogui      -> Run a quick CLI demo game
"""

import sys
import argparse


def main():
    parser = argparse.ArgumentParser(description="Gomoku AI - CO3061 Assignment")
    parser.add_argument("--eval",      action="store_true", help="Evaluate Minimax L5 vs Random (10 games)")
    parser.add_argument("--gauntlet",  action="store_true", help="All levels vs Random Agent")
    parser.add_argument("--benchmark", action="store_true", help="Round-robin benchmark between levels")
    parser.add_argument("--nogui",     action="store_true", help="CLI demo (no pygame)")
    parser.add_argument("--level",     type=int, default=5,  help="AI level for --eval (1-10)")
    parser.add_argument("--games",     type=int, default=10, help="Number of games for evaluation")
    args = parser.parse_args()

    if args.eval:
        from evaluate import evaluate_agents
        from agents import MinimaxAgent, RandomAgent
        from board import BLACK, WHITE
        print(f"\n=== Minimax L{args.level} vs Random | {args.games} games (Luân phiên đi trước) ===\n")
        ag1 = MinimaxAgent(BLACK, level=args.level)
        ag2 = RandomAgent(WHITE)
        evaluate_agents(ag1, ag2, num_games=args.games, verbose=True, swap_colors=True)

    elif args.gauntlet:
        from evaluate import run_gauntlet
        run_gauntlet(num_games=args.games, verbose=True)

    elif args.benchmark:
        from evaluate import benchmark_levels
        benchmark_levels(levels=[1, 3, 5, 7, 9], num_games=4, verbose=False)

    elif args.nogui:
        _cli_demo()

    else:
        # Default: launch GUI
        try:
            from ui import launch
            launch()
        except ImportError as e:
            print(f"[ERROR] Cannot start GUI: {e}")
            print("Make sure pygame is installed: pip install pygame")
            sys.exit(1)


def _cli_demo():
    """Run a quick text-mode demo game."""
    from board import Board, BLACK, WHITE, EMPTY
    from agents import MinimaxAgent, RandomAgent

    print("\n=== CLI Demo: Minimax L5 (BLACK) vs Random (WHITE) ===\n")
    board = Board()
    ag_black = MinimaxAgent(BLACK, level=5)
    ag_white = RandomAgent(WHITE)
    agents = {BLACK: ag_black, WHITE: ag_white}
    turn = BLACK
    move_num = 0

    while not board.is_terminal() and move_num < 225:
        agent = agents[turn]
        move = agent.get_move(board)
        if move is None:
            break
        r, c = move
        board.make_move(r, c, turn)
        sym = "●" if turn == BLACK else "○"
        print(f"Move {move_num+1:3d}: {agent.name} [{sym}] -> ({r:2d}, {c:2d})")
        move_num += 1
        turn = WHITE if turn == BLACK else BLACK

    print()
    print(board)
    print()
    if board.winner == BLACK:
        print("Result: BLACK (Minimax) WINS!")
    elif board.winner == WHITE:
        print("Result: WHITE (Random) WINS!")
    else:
        print("Result: DRAW")


if __name__ == "__main__":
    main()