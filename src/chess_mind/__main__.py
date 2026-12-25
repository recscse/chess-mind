"""Terminal chess: human plays either color against alpha-beta."""
import argparse
import chess
from chess_mind.search import search

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--color', choices=('white', 'black'), default='white')
    parser.add_argument('--depth', type=int, default=2)
    args = parser.parse_args(argv)
    if args.depth < 1:
        parser.error('--depth must be at least 1')
    human = args.color == 'white'
    board = chess.Board()
    while not board.is_game_over(claim_draw=False):
        print(board.unicode(borders=True))
        if board.turn == human:
            try:
                raw = input('Move (UCI, e.g. e2e4; quit): ').strip().lower()
            except (EOFError, KeyboardInterrupt):
                print('\nStopped.')
                return 0
            if raw in ('quit', 'exit'):
                return 0
            try:
                move = chess.Move.from_uci(raw)
                if move not in board.legal_moves:
                    raise ValueError('illegal move')
            except ValueError:
                print('Invalid or illegal move; try again.')
                continue
        else:
            result = search(board, args.depth)
            move = result.move
            print(f'AI {move.uci()} | score {result.score} cp | nodes {result.nodes} | {result.seconds:.3f}s')
        board.push(move)
    print(board.unicode(borders=True))
    print(board.outcome(claim_draw=False))
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
