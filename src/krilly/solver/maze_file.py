"""確定した迷路をファイルに残す (全面探索 #217、俯瞰カメラの正解 #192)。

``PATH`` に ASCII (:meth:`Maze.to_ascii`、:meth:`Maze.from_ascii` で読める) を、
``PATH.json`` に**観測で確定した辺**を書く。ASCII だけだと「壁なし」と「見ていない」が
区別できない (``Maze`` に三値は無い) — 正解として使う側は、確定した辺だけで比べること。
"""

from __future__ import annotations

import json
from pathlib import Path

from krilly.solver.maze import Direction, Maze


def save_maze(path: str | Path, maze: Maze,
              observed: dict[tuple[int, int], set[Direction]],
              note: str = "") -> tuple[Path, Path]:
    """迷路と確定した辺を書く。書いた 2 つのパスを返す。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(maze.to_ascii() + "\n", encoding="utf-8")
    side = path.with_name(path.name + ".json")
    side.write_text(json.dumps({
        "size": maze.size,
        "note": note,
        # セルごとの確定した辺 ("x,y": "NESW" の部分集合)。迷路の外へ出る辺は既知なので書かない
        "observed": {f"{x},{y}": "".join(d.name for d in Direction if d in edges)
                     for (x, y), edges in sorted(observed.items())},
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    return path, side


def load_maze(path: str | Path) -> tuple[Maze, dict[tuple[int, int], set[Direction]] | None]:
    """迷路と、あれば確定した辺 (``PATH.json``) を読む。無ければ辺は None (= 全部確定とみなす側の判断)。"""
    path = Path(path)
    maze = Maze.from_ascii(path.read_text(encoding="utf-8"))
    side = path.with_name(path.name + ".json")
    if not side.exists():
        return maze, None
    data = json.loads(side.read_text(encoding="utf-8"))
    observed = {}
    for key, names in data["observed"].items():
        x, y = (int(v) for v in key.split(","))
        observed[(x, y)] = {Direction[n] for n in names}
    return maze, observed


def is_observed(maze: Maze, observed: dict[tuple[int, int], set[Direction]] | None,
                cell: tuple[int, int], d: Direction) -> bool:
    """辺が確定しているか。迷路の外へ出る辺 (外周) は常に確定。"""
    if not maze.in_bounds(*maze.neighbor(*cell, d)):
        return True
    return observed is None or d in observed.get(cell, set())
