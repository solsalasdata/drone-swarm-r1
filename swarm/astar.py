"""Classical A* path-planning baselines on the 2D drone grid.

Two variants:
- `AStarAgent(replan=True)`: Reactive A* that replans every step using privileged
  global positions of dynamic obstacles and other drones.
- `AStarAgent(replan=False)`: Fixed-plan (offline) A* that computes a single path
  at takeoff from the static map and follows it without replanning.

Both variants read each drone's *estimated* position (with the same GPS/Kalman
sensor noise received by DRL policies).
"""

import heapq
from collections import deque
from collections.abc import Iterable, Sequence

import numpy as np

from .core import ACTIONS, GridSwarm

Cell = tuple[int, int]
_DELTA_TO_ACTION: dict[tuple[int, int], int] = {tuple(d): a for a, d in enumerate(ACTIONS)}


def astar(blocked: np.ndarray, start: Sequence[int] | np.ndarray, goal: Sequence[int] | np.ndarray) -> list[Cell] | None:
    """Return the shortest Manhattan-grid path from `start` to `goal` (inclusive), or `None`."""
    size = blocked.shape[0]
    start_cell: Cell = (int(start[0]), int(start[1]))
    goal_cell: Cell = (int(goal[0]), int(goal[1]))
    if start_cell == goal_cell:
        return [start_cell]

    def h(c: Cell) -> int:
        return abs(c[0] - goal_cell[0]) + abs(c[1] - goal_cell[1])

    open_heap: list[tuple[int, int, Cell]] = [(h(start_cell), 0, start_cell)]
    came: dict[Cell, Cell | None] = {start_cell: None}
    g: dict[Cell, int] = {start_cell: 0}
    while open_heap:
        _, gc, cur = heapq.heappop(open_heap)
        if cur == goal_cell:
            path = [cur]
            while came[path[-1]] is not None:
                prev = came[path[-1]]
                assert prev is not None
                path.append(prev)
            return path[::-1]
        if gc > g[cur]:
            continue
        for dx, dy in ACTIONS[1:]:
            nb = (cur[0] + int(dx), cur[1] + int(dy))
            if not (0 <= nb[0] < size and 0 <= nb[1] < size):
                continue
            if blocked[nb] and nb != goal_cell:
                continue
            ng = gc + 1
            if ng < g.get(nb, np.inf):
                g[nb] = ng
                came[nb] = cur
                heapq.heappush(open_heap, (ng + h(nb), ng, nb))
    return None


def _distance_to_cells(blocked: np.ndarray, cells: Iterable[Cell]) -> np.ndarray:
    """Multi-source BFS distance on the static map from every cell to the nearest cell in `cells`."""
    size = blocked.shape[0]
    dist = np.full(blocked.shape, np.inf)
    queue: deque[Cell] = deque()
    for c in cells:
        if blocked[c]:  # only traversable cells (believed initial position may land on a wall)
            continue
        dist[c] = 0
        queue.append(c)
    while queue:
        x, y = queue.popleft()
        for dx, dy in ACTIONS[1:]:
            nx, ny = x + int(dx), y + int(dy)
            if 0 <= nx < size and 0 <= ny < size and not blocked[nx, ny] and dist[nx, ny] == np.inf:
                dist[nx, ny] = dist[x, y] + 1
                queue.append((nx, ny))
    return dist


class AStarAgent:
    """Reactive (`replan=True`) or fixed-plan (`replan=False`) A* baseline policy."""

    def __init__(self, replan: bool = True) -> None:
        self.replan = replan
        self.plans: dict[int, list[Cell]] = {}
        self.progress: dict[int, int] = {}
        self.fields: dict[int, np.ndarray | None] = {}
        self.searches: int = 0  # number of A* searches run (fixed-plan runs one per drone/episode)

    def reset(self) -> None:
        self.plans = {}
        self.progress = {}
        self.fields = {}
        self.searches = 0

    def _search(self, blocked: np.ndarray, start: Cell, goal: Cell) -> list[Cell] | None:
        self.searches += 1
        return astar(blocked, start, goal)

    def _believed_pos(self, sim: GridSwarm, i: int) -> Cell:
        est = np.clip(np.rint(sim.est[i]), 0, sim.cfg.size - 1).astype(int)
        return (int(est[0]), int(est[1]))

    def act(self, sim: GridSwarm, i: int) -> int:
        """Select a discrete action in `[0, 4]` for drone `i`."""
        if sim.reached[i]:
            return 0
        pos = self._believed_pos(sim, i)
        goal: Cell = (int(sim.goals[i][0]), int(sim.goals[i][1]))
        if not self.replan:
            return self._follow_fixed_plan(sim, i, pos, goal)
        blocked = sim.static | sim.dyn_mask()
        for j in range(sim.n):
            if j != i:
                blocked[tuple(sim.pos[j])] = True
        blocked[pos] = False
        path = self._search(blocked, pos, goal)
        if path is None:  # no currently clear path: fall back to static map
            path = self._search(sim.static, pos, goal)
        if not path or len(path) < 2:
            return 0
        delta = (path[1][0] - pos[0], path[1][1] - pos[1])
        return _DELTA_TO_ACTION.get(delta, 0)

    def _follow_fixed_plan(self, sim: GridSwarm, i: int, pos: Cell, goal: Cell) -> int:
        """Follow the takeoff static-map route without invoking A* again.

        Progress along the plan is monotonic. If GPS noise pushes the believed position off
        the remaining route, step along the static-obstacle-free BFS distance field back
        toward the remaining suffix.
        """
        if i not in self.plans:
            self.plans[i] = self._search(sim.static, pos, goal) or [pos]
            self.progress[i] = 0
            self.fields[i] = None
        plan = self.plans[i]
        k = self.progress[i]
        if pos in plan[k:]:
            k_new = plan.index(pos, k)
            if k_new != k:
                self.fields[i] = None
            k = self.progress[i] = k_new
            if k + 1 >= len(plan):
                return 0
            nxt = plan[k + 1]
            return _DELTA_TO_ACTION.get((nxt[0] - pos[0], nxt[1] - pos[1]), 0)
        if self.fields[i] is None:
            self.fields[i] = _distance_to_cells(sim.static, plan[k + 1 :] or plan[-1:])
        field = self.fields[i]
        assert field is not None
        best, best_d = 0, field[pos]
        for a in range(1, len(ACTIONS)):
            q = (pos[0] + int(ACTIONS[a][0]), pos[1] + int(ACTIONS[a][1]))
            if 0 <= q[0] < sim.cfg.size and 0 <= q[1] < sim.cfg.size and not sim.static[q] and field[q] < best_d:
                best, best_d = a, field[q]
        return best

    def act_all(self, sim: GridSwarm) -> np.ndarray:
        """Select actions for all drones in the swarm."""
        return np.array([self.act(sim, i) for i in range(sim.n)])
