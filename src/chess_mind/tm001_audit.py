"""TM-001 audit: reject cross-split positions, groups and declared opening families."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
import chess
from .transformer_data import SPLITS, iter_jsonl, position_hash


def audit(root, require_opening=False):
    root = Path(root)
    manifest = json.loads((root / 'manifest.json').read_text())
    positions, groups, openings = {}, {}, {}
    stats = {}
    for split in SPLITS:
        path = root / (split + '.jsonl')
        count = 0
        sides = Counter()
        depths = Counter()
        wdl = [0., 0., 0.]
        for row in iter_jsonl(path):
            board = chess.Board(row['fen'])
            if not board.is_valid() or board.is_game_over(claim_draw=False):
                raise ValueError('invalid or terminal board')
            key = position_hash(board)
            if row.get('position_hash') != key:
                raise ValueError('position hash mismatch')
            if row.get('split') != split:
                raise ValueError('split field mismatch')
            if key in positions:
                raise ValueError('duplicate position: ' + key)
            positions[key] = split
            group = row.get('group')
            opening = row.get('opening_family')
            if require_opening and not opening:
                raise ValueError('opening_family missing; cannot certify opening holdout')
            for value, seen, label in ((group, groups, 'group'), (opening, openings, 'opening')):
                if value is not None:
                    if value in seen and seen[value] != split:
                        raise ValueError(label + ' leakage: ' + str(value))
                    seen[value] = split
            if len(row['policy']) != 1 or row['policy'][0] not in {m.uci() for m in board.legal_moves}:
                raise ValueError('illegal policy label')
            target = row['wdl']
            if len(target) != 3 or any(not 0 <= x <= 1 for x in target) or abs(sum(target)-1) > 1e-5:
                raise ValueError('invalid WDL')
            wdl = [a+b for a,b in zip(wdl,target)]
            sides['white' if board.turn else 'black'] += 1
            depths[str(row.get('depth'))] += 1
            count += 1
        if manifest['counts'][split] != count:
            raise ValueError('manifest count mismatch: ' + split)
        if not count:
            raise ValueError('empty split: ' + split)
        stats[split] = {'positions': count, 'side_to_move': dict(sides),
                        'depths': dict(depths), 'mean_teacher_wdl': [x/count for x in wdl],
                        'file_sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
    return {'status': 'passed', 'splits': stats, 'unique_positions': len(positions),
            'declared_groups': len(groups), 'declared_opening_families': len(openings),
            'opening_holdout_verified': bool(require_opening),
            'limitation': 'No opening-family guarantee unless explicitly supplied and required. Lichess eval labels are teacher estimates.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--require-opening', action='store_true')
    args = parser.parse_args()
    result = audit(args.data, args.require_opening)
    Path(args.output).write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
