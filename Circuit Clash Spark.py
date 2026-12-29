"""
CIRCUIT CLASH 1: SPARK
=============================================================================
A 2-player local turn-based circuit puzzle game built with pure Python +
Pygame (no NetworkX) for Design and Analysis of Algorithms (DAA).

Features:
  - 4x4 Weighted Graph (16 junctions, undirected wires with +/- voltage & cost)
  - No node reuse (strict simple path enforced)
  - 2-Player hotseat turn-based play on the exact same board with handoff screen
  - Tie-breakers: Exact Target Match -> Lowest Cost -> Fewer Moves -> Faster Time
  - Live Voltage Meter with smooth animated fill & target marker
  - Glowing animated current pulses & travelling spark particles
  - BFS Connectivity checker (live dead-end detection + level validation)
  - DFS with Backtracking + Branch-and-Bound solver (guarantees every level is
    solvable and powers the "Show Optimal Path" trophy reveal)

Controls:
  - Left Click adjacent node : Extend circuit path
  - Left Click previous node : Backtrack one step (or press Z / Backspace)
  - R                        : Reset current player's path
  - Enter / Space            : Lock in exact match / advance screens
  - O                        : Toggle Optimal DFS Path on Results screen
  - Esc                      : Quit

Run:
  pip install pygame
  python circuit_clash_spark.py
=============================================================================
"""

from __future__ import annotations

import math
import random
import sys
import time
from collections import deque
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

import pygame


# =============================================================================
# 1. PURE-PYTHON WEIGHTED GRAPH & DAA ALGORITHMS (NO NETWORKX)
# =============================================================================

GRID_SIZE = 4
NUM_NODES = GRID_SIZE * GRID_SIZE
SOURCE_NODE = 0          # Top-left junction (0, 0)
OUTPUT_NODE = NUM_NODES - 1  # Bottom-right junction (3, 3)


@dataclass(frozen=True)
class Edge:
    """Undirected wire connecting junction u and v with voltage delta and cost."""
    u: int
    v: int
    dv: int     # Voltage change (+/- integer)
    cost: int   # Non-negative component cost (>= 0)


class CircuitGraph:
    """
    Undirected weighted graph represented via an adjacency list.

    adj[u] = list of tuples (neighbor, dv, cost)
    Each edge can be traversed in either direction with the same dv and cost,
    and no node may be visited more than once in a player's path.
    """

    def __init__(self, num_nodes: int = NUM_NODES) -> None:
        self.num_nodes = num_nodes
        self.adj: Dict[int, List[Tuple[int, int, int]]] = {
            i: [] for i in range(num_nodes)
        }
        self.edges: List[Edge] = []

    def add_edge(self, u: int, v: int, dv: int, cost: int) -> None:
        if cost < 0:
            raise ValueError("Edge cost must be non-negative.")
        self.adj[u].append((v, dv, cost))
        self.adj[v].append((u, dv, cost))
        self.edges.append(Edge(u, v, dv, cost))

    def get_edge(self, u: int, v: int) -> Optional[Tuple[int, int]]:
        """Return (dv, cost) for edge (u, v), or None if not directly connected."""
        for nbr, dv, cost in self.adj[u]:
            if nbr == v:
                return dv, cost
        return None


def bfs_is_reachable(
    graph: CircuitGraph,
    start: int,
    target: int,
    blocked: Optional[Set[int]] = None,
) -> bool:
    """
    Breadth-First Search (BFS) connectivity check.
    Time Complexity:  O(V + E)
    Space Complexity: O(V)

    Used for:
      1. Guaranteeing that Output is reachable from Source when building levels.
      2. Live dead-end detection during gameplay (passing visited nodes as blocked).
      3. Reachability pruning inside DFS backtracking.
    """
    if start == target:
        return True
    blocked_set = blocked if blocked is not None else set()
    if target in blocked_set:
        return False

    queue: deque[int] = deque([start])
    seen: Set[int] = {start}

    while queue:
        curr = queue.popleft()
        for nbr, _dv, _cost in graph.adj[curr]:
            if nbr == target:
                return True
            if nbr not in seen and nbr not in blocked_set:
                seen.add(nbr)
                queue.append(nbr)
    return False


def bfs_shortest_hops(
    graph: CircuitGraph,
    start: int,
    target: int,
    blocked: Optional[Set[int]] = None,
) -> int:
    """
    Returns minimum number of wire hops from start to target via BFS,
    or -1 if unreachable.
    """
    if start == target:
        return 0
    blocked_set = blocked if blocked is not None else set()
    if target in blocked_set:
        return -1

    queue: deque[Tuple[int, int]] = deque([(start, 0)])
    seen: Set[int] = {start}

    while queue:
        curr, dist = queue.popleft()
        for nbr, _dv, _cost in graph.adj[curr]:
            if nbr == target:
                return dist + 1
            if nbr not in seen and nbr not in blocked_set:
                seen.add(nbr)
                queue.append((nbr, dist + 1))
    return -1


@dataclass
class OptimalSolution:
    path: List[int]
    voltage: int
    cost: int
    moves: int
    nodes_explored: int


def solve_optimal_path(
    graph: CircuitGraph,
    start: int,
    target: int,
    start_voltage: int,
    target_voltage: int,
    use_pruning: bool = True,
) -> Optional[OptimalSolution]:
    """
    DFS with Backtracking (+ Branch-and-Bound & BFS Reachability Pruning).

    Finds the simple path from `start` to `target` that:
      1. Matches `target_voltage` EXACTLY.
      2. Minimizes total component `cost` (non-negative edge weights).
      3. Breaks ties by fewest `moves` (edges traversed).

    Worst-case Time Complexity:  O(V!) for all simple paths in a dense graph;
                                 substantially faster on a 4x4 grid with pruning.
    Space Complexity:            O(V) recursion stack + visited set.
    """
    best_cost = float("inf")
    best_moves = float("inf")
    best_path: Optional[List[int]] = None
    nodes_explored = 0

    visited: Set[int] = {start}
    path: List[int] = [start]

    def dfs(curr: int, curr_v: int, curr_cost: int) -> None:
        nonlocal best_cost, best_moves, best_path, nodes_explored
        nodes_explored += 1

        # Base case: reached output junction
        if curr == target:
            if curr_v == target_voltage:
                moves = len(path) - 1
                if (curr_cost < best_cost) or (
                    curr_cost == best_cost and moves < best_moves
                ):
                    best_cost = curr_cost
                    best_moves = moves
                    best_path = path.copy()
            return

        # Branch-and-Bound pruning (valid because all edge costs >= 0)
        if use_pruning:
            if curr_cost > best_cost:
                return
            if curr_cost == best_cost and (len(path) - 1) >= best_moves:
                return
            # BFS connectivity pruning: stop if Output is cut off
            if not bfs_is_reachable(graph, curr, target, blocked=visited - {curr}):
                return

        # Explore neighbors in deterministic lowest-cost-first order
        neighbors = sorted(graph.adj[curr], key=lambda item: (item[2], item[0]))
        for nbr, dv, edge_cost in neighbors:
            if nbr in visited:
                continue
            next_cost = curr_cost + edge_cost
            if use_pruning and next_cost > best_cost:
                continue
            visited.add(nbr)
            path.append(nbr)
            dfs(nbr, curr_v + dv, next_cost)
            path.pop()       # BACKTRACK
            visited.remove(nbr)

    dfs(start, start_voltage, 0)

    if best_path is None:
        return None
    return OptimalSolution(
        path=best_path,
        voltage=target_voltage,
        cost=int(best_cost),
        moves=int(best_moves),
        nodes_explored=nodes_explored,
    )


# =============================================================================
# 2. LEVEL DEFINITIONS & GUARANTEED-SOLVABLE PROCEDURAL GENERATOR
# =============================================================================

@dataclass
class LevelData:
    name: str
    subtitle: str
    graph: CircuitGraph
    start_voltage: int
    target_voltage: int
    optimal: OptimalSolution


def _build_graph_from_edges(edge_list: List[Tuple[int, int, int, int]]) -> CircuitGraph:
    g = CircuitGraph(NUM_NODES)
    for u, v, dv, cost in edge_list:
        g.add_edge(u, v, dv, cost)
    return g


def create_curated_levels() -> List[LevelData]:
    """
    Three handcrafted 4x4 circuit puzzles. Each level is verified at startup
    using BFS connectivity and DFS optimal solver.
    """
    specs = [
        {
            "name": "LEVEL 1: SPARK CALIBRATION",
            "subtitle": "Warm-up grid — watch out for pricey shortcuts!",
            "start_v": 0,
            "target_v": 12,
            "edges": [
                # Horizontal edges
                (0, 1, +4, 3), (1, 2, +3, 4), (2, 3, +5, 7),
                (4, 5, +2, 2), (5, 6, +4, 3), (6, 7, -1, 2),
                (8, 9, +3, 1), (9, 10, +5, 4), (10, 11, +2, 2),
                (12, 13, +6, 5), (13, 14, -2, 1), (14, 15, +4, 3),
                # Vertical edges
                (0, 4, +3, 2), (1, 5, -2, 2), (2, 6, +3, 3), (3, 7, +2, 4),
                (4, 8, +4, 3), (5, 9, +1, 2), (6, 10, +2, 2), (7, 11, +3, 3),
                (8, 12, -3, 1), (9, 13, +2, 2), (10, 14, +3, 3), (11, 15, +2, 4),
            ],
        },
        {
            "name": "LEVEL 2: BRIDGE OVERLOAD",
            "subtitle": "Use negative resistors to bleed excess voltage.",
            "start_v": 2,
            "target_v": 10,
            "edges": [
                (0, 1, +5, 2), (1, 2, +6, 3), (2, 3, -3, 2),
                (4, 5, +3, 3), (5, 6, -4, 1), (6, 7, +5, 3),
                (8, 9, +4, 2), (9, 10, +3, 2), (10, 11, -2, 1),
                (12, 13, +2, 4), (13, 14, +4, 2), (14, 15, +3, 2),
                # Vertical
                (0, 4, +4, 4), (1, 5, -2, 2), (2, 6, +4, 3), (3, 7, +2, 5),
                (4, 8, -3, 1), (5, 9, +5, 2), (6, 10, -2, 2), (7, 11, +3, 3),
                (8, 12, +6, 3), (9, 13, -3, 1), (10, 14, +2, 3), (11, 15, +4, 2),
                # Cross diagonals for richer graph structure
                (1, 6, +2, 4), (5, 10, -3, 2), (9, 14, +1, 2),
            ],
        },
        {
            "name": "LEVEL 3: QUANTUM BUS",
            "subtitle": "Tight cost ceiling — detour wisely to win the trophy.",
            "start_v": 0,
            "target_v": 14,
            "edges": [
                (0, 1, +6, 2), (1, 2, -2, 1), (2, 3, +7, 4),
                (4, 5, +4, 3), (5, 6, +5, 2), (6, 7, -3, 1),
                (8, 9, -2, 1), (9, 10, +6, 3), (10, 11, +4, 2),
                (12, 13, +5, 3), (13, 14, +3, 2), (14, 15, +4, 2),
                # Vertical
                (0, 4, +3, 2), (1, 5, +4, 4), (2, 6, +3, 2), (3, 7, +5, 5),
                (4, 8, +6, 3), (5, 9, -3, 1), (6, 10, +4, 3), (7, 11, +2, 3),
                (8, 12, +4, 2), (9, 13, +2, 2), (10, 14, -2, 1), (11, 15, +3, 3),
                # Strategic diagonals
                (0, 5, +8, 6), (4, 9, +3, 2), (6, 11, +5, 4), (10, 15, +6, 5),
            ],
        },
    ]

    levels: List[LevelData] = []
    for spec in specs:
        graph = _build_graph_from_edges(spec["edges"])
        assert bfs_is_reachable(graph, SOURCE_NODE, OUTPUT_NODE), (
            f"{spec['name']} is disconnected!"
        )
        optimal = solve_optimal_path(
            graph, SOURCE_NODE, OUTPUT_NODE, spec["start_v"], spec["target_v"]
        )
        assert optimal is not None, f"{spec['name']} has no exact-match solution!"
        levels.append(
            LevelData(
                name=spec["name"],
                subtitle=spec["subtitle"],
                graph=graph,
                start_voltage=spec["start_v"],
                target_voltage=spec["target_v"],
                optimal=optimal,
            )
        )
    return levels


def generate_random_level(level_num: int) -> LevelData:
    """
    Procedurally generates a guaranteed-solvable 4x4 weighted circuit graph.
    1. Builds all horizontal + vertical edges + 2-3 random diagonals.
    2. Assigns non-zero voltage deltas (-4..+6) and non-negative costs (1..7).
    3. Walks a random simple path from Source to Output to pick a reachable target.
    4. Runs BFS + DFS backtracking solver to confirm & record the true optimal path.
    """
    rng = random.Random()
    for _attempt in range(50):
        g = CircuitGraph(NUM_NODES)
        for r in range(GRID_SIZE):
            for c in range(GRID_SIZE):
                u = r * GRID_SIZE + c
                if c + 1 < GRID_SIZE:
                    v = u + 1
                    dv = rng.choice([-4, -3, -2, 2, 3, 4, 5, 6])
                    cost = rng.randint(1, 7)
                    g.add_edge(u, v, dv, cost)
                if r + 1 < GRID_SIZE:
                    v = u + GRID_SIZE
                    dv = rng.choice([-4, -3, -2, 2, 3, 4, 5, 6])
                    cost = rng.randint(1, 7)
                    g.add_edge(u, v, dv, cost)

        # Add 2-3 diagonal jumper wires (no crossing collisions on same cell)
        diag_candidates = [
            (r * GRID_SIZE + c, (r + 1) * GRID_SIZE + (c + 1))
            for r in range(GRID_SIZE - 1)
            for c in range(GRID_SIZE - 1)
        ]
        rng.shuffle(diag_candidates)
        for u, v in diag_candidates[: rng.randint(2, 3)]:
            dv = rng.choice([-3, -2, 2, 4, 5, 6])
            cost = rng.randint(2, 7)
            g.add_edge(u, v, dv, cost)

        if not bfs_is_reachable(g, SOURCE_NODE, OUTPUT_NODE):
            continue

        # Random simple walk biased toward Output to choose an interesting target
        curr = SOURCE_NODE
        walk_visited = {curr}
        walk_v = 0
        steps = 0
        while curr != OUTPUT_NODE and steps < 10:
            cands = [item for item in g.adj[curr] if item[0] not in walk_visited]
            if not cands:
                break
            rng.shuffle(cands)
            nbr, dv, _c = cands[0]
            walk_visited.add(nbr)
            walk_v += dv
            curr = nbr
            steps += 1

        if curr != OUTPUT_NODE or walk_v < 6 or walk_v > 20:
            continue

        optimal = solve_optimal_path(g, SOURCE_NODE, OUTPUT_NODE, 0, walk_v)
        if optimal is not None and optimal.moves >= 4:
            return LevelData(
                name=f"LEVEL {level_num}: LAB OVERDRIVE",
                subtitle="Procedurally generated & DFS-verified solvable.",
                graph=g,
                start_voltage=0,
                target_voltage=walk_v,
                optimal=optimal,
            )

    # Safe fallback (should never hit)
    return create_curated_levels()[0]


# =============================================================================
# 3. THEME, COLORS & HELPER STRUCTURES
# =============================================================================

WIDTH, HEIGHT = 1280, 800
FPS = 60

BG_DARK = (9, 13, 24)
BG_PANEL = (15, 22, 38)
BG_PANEL_BORDER = (36, 52, 82)
GRID_LINE = (18, 28, 48)

TEXT_WHITE = (238, 244, 255)
TEXT_MUTED = (130, 148, 180)
TEXT_DIM = (82, 98, 128)

CYAN = (0, 238, 255)          # Player 1 / Live current
MAGENTA = (255, 48, 138)      # Player 2
EMERALD = (16, 232, 160)      # Exact match / reachable
AMBER = (255, 190, 28)        # Target / Trophy / Warning
CORAL = (255, 82, 108)        # Negative V / Blocked / Overload
GOLD_OPTIMAL = (255, 215, 80) # DFS optimal solution overlay


@dataclass
class PlayerResult:
    name: str
    color: Tuple[int, int, int]
    matched: bool
    cost: int
    moves: int
    elapsed: float
    path: List[int]
    voltage: int
    forfeited: bool = False


class Button:
    """Simple rounded neon button with hover glow."""

    def __init__(
        self,
        rect: pygame.Rect,
        label: str,
        color: Tuple[int, int, int] = CYAN,
        enabled: bool = True,
    ) -> None:
        self.rect = rect
        self.label = label
        self.color = color
        self.enabled = enabled

    def draw(
        self,
        surface: pygame.Surface,
        font: pygame.font.Font,
        mouse_pos: Tuple[int, int],
    ) -> None:
        hovered = self.enabled and self.rect.collidepoint(mouse_pos)
        base_col = self.color if self.enabled else TEXT_DIM
        fill = (
            min(255, BG_PANEL[0] + 22),
            min(255, BG_PANEL[1] + 28),
            min(255, BG_PANEL[2] + 38),
        ) if hovered else BG_PANEL

        if hovered:
            glow_rect = self.rect.inflate(8, 8)
            glow_surf = pygame.Surface(glow_rect.size, pygame.SRCALPHA)
            pygame.draw.rect(
                glow_surf, (*base_col, 55), glow_surf.get_rect(), border_radius=12
            )
            surface.blit(glow_surf, glow_rect.topleft)

        pygame.draw.rect(surface, fill, self.rect, border_radius=10)
        pygame.draw.rect(
            surface, base_col, self.rect, width=2 if self.enabled else 1, border_radius=10
        )
        txt = font.render(
            self.label, True, TEXT_WHITE if self.enabled else TEXT_DIM
        )
        surface.blit(txt, txt.get_rect(center=self.rect.center))

    def is_clicked(self, pos: Tuple[int, int]) -> bool:
        return self.enabled and self.rect.collidepoint(pos)


# =============================================================================
# 4. MAIN GAME ENGINE
# =============================================================================

class CircuitClashGame:
    """
    Game States:
      - TITLE   : Animated neon board preview + level selector + START
      - PLAY    : Active player solving the 4x4 board
      - HANDOFF : Pass-the-computer screen between Player 1 and Player 2
      - RESULTS : Trophy ceremony + P1 vs P2 vs Optimal DFS comparison
    """

    def __init__(self) -> None:
        pygame.init()
        pygame.display.set_caption("CIRCUIT CLASH 1: SPARK")
        self.screen = pygame.display.set_mode((WIDTH, HEIGHT))
        self.clock = pygame.time.Clock()

        # Typography (uses crisp system sans/mono fallbacks)
        self.font_title = pygame.font.SysFont("consolas", 48, bold=True)
        self.font_h1 = pygame.font.SysFont("consolas", 30, bold=True)
        self.font_h2 = pygame.font.SysFont("consolas", 21, bold=True)
        self.font_body = pygame.font.SysFont("consolas", 16)
        self.font_small = pygame.font.SysFont("consolas", 13, bold=True)
        self.font_tiny = pygame.font.SysFont("consolas", 12)
        self.font_meter = pygame.font.SysFont("consolas", 38, bold=True)

        # Board layout geometry
        self.board_origin = (130, 170)
        self.cell_spacing = 172
        self.node_radius = 28
        self.node_positions: Dict[int, Tuple[int, int]] = {}
        for r in range(GRID_SIZE):
            for c in range(GRID_SIZE):
                nid = r * GRID_SIZE + c
                x = self.board_origin[0] + c * self.cell_spacing
                y = self.board_origin[1] + r * self.cell_spacing
                self.node_positions[nid] = (x, y)

        # Precompute levels
        self.levels = create_curated_levels()
        self.level_index = 0
        self.level = self.levels[self.level_index]

        # Game state
        self.state = "TITLE"
        self.current_player = 0  # 0 = Player 1, 1 = Player 2
        self.player_names = ["PLAYER 1", "PLAYER 2"]
        self.player_colors = [CYAN, MAGENTA]
        self.results: List[Optional[PlayerResult]] = [None, None]

        # Active turn state
        self.path: List[int] = [SOURCE_NODE]
        self.visited: Set[int] = {SOURCE_NODE}
        self.current_v: int = self.level.start_voltage
        self.display_v: float = float(self.level.start_voltage)  # smooth animation
        self.current_cost: int = 0
        self.moves: int = 0
        self.turn_start_time: float = time.perf_counter()
        self.elapsed: float = 0.0
        self.bfs_ok: bool = True
        self.bfs_hops: int = -1
        self.show_optimal: bool = False
        self.show_level_preview_opt: bool = False

        # Visual effects
        self.anim_time: float = 0.0
        self.spark_phase: float = 0.0
        self.flash_timer: float = 0.0
        self.flash_color: Tuple[int, int, int] = EMERALD
        self.particles: List[dict] = []

        # UI Buttons
        self.btn_start = Button(pygame.Rect(480, 560, 320, 62), "START MATCH", EMERALD)
        self.btn_level_prev = Button(pygame.Rect(420, 480, 58, 46), "<", CYAN)
        self.btn_level_next = Button(pygame.Rect(802, 480, 58, 46), ">", CYAN)
        self.btn_level_rand = Button(pygame.Rect(500, 636, 280, 44), "GENERATE RANDOM LEVEL", AMBER)

        self.btn_undo = Button(pygame.Rect(845, 598, 175, 44), "UNDO [Z]", AMBER)
        self.btn_reset = Button(pygame.Rect(1040, 598, 175, 44), "RESET [R]", CORAL)
        self.btn_lock = Button(pygame.Rect(845, 658, 250, 52), "LOCK IN [ENTER]", EMERALD, enabled=False)
        self.btn_forfeit = Button(pygame.Rect(1110, 658, 105, 52), "SKIP", TEXT_MUTED)

        self.btn_handoff = Button(pygame.Rect(470, 515, 340, 62), "START PLAYER 2 [SPACE]", MAGENTA)

        self.btn_opt = Button(pygame.Rect(845, 575, 370, 48), "SHOW OPTIMAL DFS PATH [O]", GOLD_OPTIMAL)
        self.btn_rematch = Button(pygame.Rect(845, 638, 175, 50), "REMATCH", CYAN)
        self.btn_next_lvl = Button(pygame.Rect(1040, 638, 175, 50), "NEXT LEVEL", EMERALD)
        self.btn_menu = Button(pygame.Rect(845, 702, 370, 42), "LEVEL SELECT", TEXT_MUTED)

        self._refresh_bfs_status()

    # -------------------------------------------------------------------------
    # Game Logic Helpers
    # -------------------------------------------------------------------------

    def _start_turn(self, player_idx: int) -> None:
        self.current_player = player_idx
        self.path = [SOURCE_NODE]
        self.visited = {SOURCE_NODE}
        self.current_v = self.level.start_voltage
        self.display_v = float(self.level.start_voltage)
        self.current_cost = 0
        self.moves = 0
        self.turn_start_time = time.perf_counter()
        self.elapsed = 0.0
        self.show_optimal = False
        self.particles.clear()
        self._refresh_bfs_status()

    def _start_match(self) -> None:
        self.results = [None, None]
        self._start_turn(0)
        self.state = "PLAY"

    def _refresh_bfs_status(self) -> None:
        curr = self.path[-1]
        blocked = self.visited - {curr}
        self.bfs_ok = bfs_is_reachable(
            self.level.graph, curr, OUTPUT_NODE, blocked=blocked
        )
        self.bfs_hops = bfs_shortest_hops(
            self.level.graph, curr, OUTPUT_NODE, blocked=blocked
        )
        at_output_exact = (
            curr == OUTPUT_NODE and self.current_v == self.level.target_voltage
        )
        self.btn_lock.enabled = at_output_exact
        self.btn_undo.enabled = len(self.path) > 1

    def _spawn_burst(self, pos: Tuple[int, int], color: Tuple[int, int, int], count: int = 16) -> None:
        for _ in range(count):
            angle = random.uniform(0, math.tau)
            speed = random.uniform(60, 210)
            self.particles.append({
                "x": float(pos[0]),
                "y": float(pos[1]),
                "vx": math.cos(angle) * speed,
                "vy": math.sin(angle) * speed,
                "life": random.uniform(0.35, 0.75),
                "max_life": 0.75,
                "color": color,
                "r": random.uniform(2.0, 4.5),
            })

    def _try_move_to(self, node_id: int) -> None:
        curr = self.path[-1]
        if node_id == curr:
            return
        # Allow clicking the immediately previous node to backtrack smoothly
        if len(self.path) >= 2 and node_id == self.path[-2]:
            self._undo_step()
            return
        if node_id in self.visited:
            return
        edge = self.level.graph.get_edge(curr, node_id)
        if edge is None:
            return

        dv, cost = edge
        self.path.append(node_id)
        self.visited.add(node_id)
        self.current_v += dv
        self.current_cost += cost
        self.moves += 1

        pcolor = self.player_colors[self.current_player]
        if node_id == OUTPUT_NODE and self.current_v == self.level.target_voltage:
            self._spawn_burst(self.node_positions[node_id], EMERALD, count=34)
            self.flash_timer = 0.45
            self.flash_color = EMERALD
        elif node_id == OUTPUT_NODE:
            self._spawn_burst(self.node_positions[node_id], CORAL, count=20)
            self.flash_timer = 0.3
            self.flash_color = CORAL
        else:
            self._spawn_burst(self.node_positions[node_id], pcolor, count=14)

        self._refresh_bfs_status()

    def _undo_step(self) -> None:
        if len(self.path) <= 1:
            return
        popped = self.path.pop()
        prev = self.path[-1]
        self.visited.remove(popped)
        edge = self.level.graph.get_edge(prev, popped)
        if edge is not None:
            dv, cost = edge
            self.current_v -= dv
            self.current_cost -= cost
        self.moves += 1  # Every action counts toward tie-breaker moves
        self._refresh_bfs_status()

    def _reset_path(self) -> None:
        if len(self.path) <= 1:
            return
        self.path = [SOURCE_NODE]
        self.visited = {SOURCE_NODE}
        self.current_v = self.level.start_voltage
        self.current_cost = 0
        self.moves += 1
        self._refresh_bfs_status()

    def _lock_in_player(self, forfeited: bool = False) -> None:
        final_elapsed = time.perf_counter() - self.turn_start_time
        matched = (
            not forfeited
            and self.path[-1] == OUTPUT_NODE
            and self.current_v == self.level.target_voltage
        )
        res = PlayerResult(
            name=self.player_names[self.current_player],
            color=self.player_colors[self.current_player],
            matched=matched,
            cost=self.current_cost,
            moves=self.moves,
            elapsed=final_elapsed,
            path=self.path.copy(),
            voltage=self.current_v,
            forfeited=forfeited,
        )
        self.results[self.current_player] = res

        if self.current_player == 0:
            self.state = "HANDOFF"
        else:
            self.state = "RESULTS"
            self.show_optimal = False

    def _determine_winner(self) -> Tuple[int, str]:
        """
        Returns (winner_index, reason) where winner_index is:
          0 = Player 1, 1 = Player 2, -1 = Exact Tie, -2 = No Winner
        """
        r1, r2 = self.results[0], self.results[1]
        if r1 is None or r2 is None:
            return -2, ""
        if r1.matched and not r2.matched:
            return 0, "Exact target voltage match!"
        if r2.matched and not r1.matched:
            return 1, "Exact target voltage match!"
        if not r1.matched and not r2.matched:
            return -2, "Neither player locked an exact match."

        # Both matched exact target voltage -> apply tie-breakers:
        if r1.cost != r2.cost:
            w = 0 if r1.cost < r2.cost else 1
            diff = abs(r1.cost - r2.cost)
            return w, f"Lower component cost (saved {diff})"
        if r1.moves != r2.moves:
            w = 0 if r1.moves < r2.moves else 1
            diff = abs(r1.moves - r2.moves)
            return w, f"Cost tied! Won on fewer moves (-{diff})"
        if abs(r1.elapsed - r2.elapsed) > 0.05:
            w = 0 if r1.elapsed < r2.elapsed else 1
            diff = abs(r1.elapsed - r2.elapsed)
            return w, f"Cost & moves tied! Faster by {diff:.2f}s"
        return -1, "Dead heat on cost, moves, and time!"

    # -------------------------------------------------------------------------
    # Drawing Helpers (Glow, Current Pulses, Voltage Meter, Trophy)
    # -------------------------------------------------------------------------

    def _draw_background(self) -> None:
        self.screen.fill(BG_DARK)
        # Subtle PCB background grid
        for x in range(0, WIDTH, 40):
            pygame.draw.line(self.screen, GRID_LINE, (x, 0), (x, HEIGHT), 1)
        for y in range(0, HEIGHT, 40):
            pygame.draw.line(self.screen, GRID_LINE, (0, y), (WIDTH, y), 1)

        if self.flash_timer > 0:
            alpha = int(55 * (self.flash_timer / 0.45))
            overlay = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
            overlay.fill((*self.flash_color, alpha))
            self.screen.blit(overlay, (0, 0))

    def _draw_glow_line(
        self,
        p1: Tuple[int, int],
        p2: Tuple[int, int],
        color: Tuple[int, int, int],
        core_width: int = 5,
        glow_scale: float = 1.0,
    ) -> None:
        """Draws a multi-pass neon glowing wire between two points."""
        min_x = min(p1[0], p2[0]) - 24
        min_y = min(p1[1], p2[1]) - 24
        w = abs(p2[0] - p1[0]) + 48
        h = abs(p2[1] - p1[1]) + 48
        surf = pygame.Surface((w, h), pygame.SRCALPHA)
        lp1 = (p1[0] - min_x, p1[1] - min_y)
        lp2 = (p2[0] - min_x, p2[1] - min_y)

        for extra, alpha in [(20, 26), (12, 55), (6, 110)]:
            pygame.draw.line(
                surf, (*color, alpha), lp1, lp2, max(1, int(extra * glow_scale))
            )
        pygame.draw.line(surf, (*color, 255), lp1, lp2, core_width)
        pygame.draw.line(surf, (255, 255, 255, 220), lp1, lp2, max(1, core_width - 3))
        self.screen.blit(surf, (min_x, min_y))

    def _draw_glow_circle(
        self,
        pos: Tuple[int, int],
        radius: int,
        color: Tuple[int, int, int],
        alpha_mult: float = 1.0,
    ) -> None:
        size = radius * 4
        surf = pygame.Surface((size, size), pygame.SRCALPHA)
        c = size // 2
        for mult, alpha in [(1.85, 24), (1.45, 52), (1.18, 95)]:
            pygame.draw.circle(
                surf, (*color, int(alpha * alpha_mult)), (c, c), int(radius * mult)
            )
        self.screen.blit(surf, (pos[0] - c, pos[1] - c))

    def _draw_edge_badge(
        self,
        p1: Tuple[int, int],
        p2: Tuple[int, int],
        dv: int,
        cost: int,
        active: bool,
        color: Tuple[int, int, int],
    ) -> None:
        # Place badge neatly along the midpoint (slightly offset for diagonals)
        mx = (p1[0] + p2[0]) // 2
        my = (p1[1] + p2[1]) // 2
        is_diag = (abs(p1[0] - p2[0]) > 20 and abs(p1[1] - p2[1]) > 20)
        if is_diag:
            mx += 14
            my -= 14

        dv_str = f"+{dv}V" if dv >= 0 else f"{dv}V"
        cost_str = f"${cost}"
        dv_col = EMERALD if dv > 0 else CORAL

        badge_w, badge_h = 68, 22
        rect = pygame.Rect(mx - badge_w // 2, my - badge_h // 2, badge_w, badge_h)
        bg = (22, 34, 58) if active else (13, 19, 32)
        border = color if active else (42, 58, 86)

        pygame.draw.rect(self.screen, bg, rect, border_radius=6)
        pygame.draw.rect(self.screen, border, rect, width=1, border_radius=6)

        t_dv = self.font_tiny.render(dv_str, True, dv_col)
        t_c = self.font_tiny.render(cost_str, True, AMBER)
        self.screen.blit(t_dv, (rect.x + 5, rect.y + 4))
        self.screen.blit(t_c, (rect.right - t_c.get_width() - 5, rect.y + 4))

    def _draw_board(
        self,
        active_path: List[int],
        active_color: Tuple[int, int, int],
        interactive: bool = False,
        optimal_path: Optional[List[int]] = None,
        mouse_pos: Tuple[int, int] = (0, 0),
    ) -> None:
        # Outer PCB frame around board
        frame_rect = pygame.Rect(68, 108, 642, 642)
        pygame.draw.rect(self.screen, BG_PANEL, frame_rect, border_radius=18)
        pygame.draw.rect(self.screen, BG_PANEL_BORDER, frame_rect, width=2, border_radius=18)

        # Corner PCB mounting bolts
        for bx, by in [
            (frame_rect.left + 16, frame_rect.top + 16),
            (frame_rect.right - 16, frame_rect.top + 16),
            (frame_rect.left + 16, frame_rect.bottom - 16),
            (frame_rect.right - 16, frame_rect.bottom - 16),
        ]:
            pygame.draw.circle(self.screen, (40, 56, 84), (bx, by), 5)
            pygame.draw.circle(self.screen, (15, 22, 38), (bx, by), 2)

        active_edges: Set[Tuple[int, int]] = set()
        for i in range(len(active_path) - 1):
            a, b = active_path[i], active_path[i + 1]
            active_edges.add((min(a, b), max(a, b)))

        opt_edges: Set[Tuple[int, int]] = set()
        if optimal_path:
            for i in range(len(optimal_path) - 1):
                a, b = optimal_path[i], optimal_path[i + 1]
                opt_edges.add((min(a, b), max(a, b)))

        curr_tip = active_path[-1] if active_path else SOURCE_NODE
        valid_next: Set[int] = set()
        if interactive:
            for nbr, _dv, _cost in self.level.graph.adj[curr_tip]:
                if nbr not in self.visited:
                    valid_next.add(nbr)

        # 1) Inactive wires
        for e in self.level.graph.edges:
            key = (min(e.u, e.v), max(e.u, e.v))
            if key in active_edges or key in opt_edges:
                continue
            p1, p2 = self.node_positions[e.u], self.node_positions[e.v]
            # Highlight candidate next edges subtly
            if interactive and (
                (e.u == curr_tip and e.v in valid_next)
                or (e.v == curr_tip and e.u in valid_next)
            ):
                pygame.draw.line(self.screen, (52, 82, 128), p1, p2, 4)
            else:
                pygame.draw.line(self.screen, (30, 44, 68), p1, p2, 3)

        # 2) Optimal DFS overlay wires (if toggled)
        if optimal_path:
            for i in range(len(optimal_path) - 1):
                p1 = self.node_positions[optimal_path[i]]
                p2 = self.node_positions[optimal_path[i + 1]]
                self._draw_glow_line(p1, p2, GOLD_OPTIMAL, core_width=4, glow_scale=0.85)

        # 3) Active energized glowing current wires
        pulse = 0.85 + 0.25 * math.sin(self.anim_time * 7.5)
        for i in range(len(active_path) - 1):
            p1 = self.node_positions[active_path[i]]
            p2 = self.node_positions[active_path[i + 1]]
            self._draw_glow_line(p1, p2, active_color, core_width=5, glow_scale=pulse)

            # Animated travelling spark beads flowing along the current
            for k in range(3):
                t = (self.spark_phase + k / 3.0 + i * 0.17) % 1.0
                sx = int(p1[0] + (p2[0] - p1[0]) * t)
                sy = int(p1[1] + (p2[1] - p1[1]) * t)
                pygame.draw.circle(self.screen, (255, 255, 255), (sx, sy), 4)
                self._draw_glow_circle((sx, sy), 6, active_color, alpha_mult=0.9)

        # 4) Edge labels (+/-V and $cost) on top of lines for crisp readability
        for e in self.level.graph.edges:
            key = (min(e.u, e.v), max(e.u, e.v))
            p1, p2 = self.node_positions[e.u], self.node_positions[e.v]
            is_act = key in active_edges
            is_opt = key in opt_edges
            badge_col = GOLD_OPTIMAL if (is_opt and not is_act) else active_color
            self._draw_edge_badge(p1, p2, e.dv, e.cost, is_act or is_opt, badge_col)

        # 5) Nodes / Junctions
        for nid, pos in self.node_positions.items():
            is_src = nid == SOURCE_NODE
            is_out = nid == OUTPUT_NODE
            in_path = nid in active_path
            is_tip = nid == curr_tip and interactive
            is_next = interactive and nid in valid_next
            is_prev = interactive and len(active_path) >= 2 and nid == active_path[-2]
            hovered = interactive and (
                math.hypot(mouse_pos[0] - pos[0], mouse_pos[1] - pos[1]) <= self.node_radius + 8
            )

            # Determine node glow & rim color
            if is_out and in_path and self.current_v == self.level.target_voltage:
                rim = EMERALD
                self._draw_glow_circle(pos, self.node_radius, EMERALD, alpha_mult=1.2)
            elif is_tip:
                rim = active_color
                self._draw_glow_circle(pos, self.node_radius, active_color, alpha_mult=pulse)
            elif in_path:
                rim = active_color
                self._draw_glow_circle(pos, self.node_radius, active_color, alpha_mult=0.55)
            elif is_src:
                rim = CYAN
                self._draw_glow_circle(pos, self.node_radius, CYAN, alpha_mult=0.6)
            elif is_out:
                rim = AMBER
                self._draw_glow_circle(pos, self.node_radius, AMBER, alpha_mult=0.65)
            elif is_next:
                rim = EMERALD if hovered else (86, 130, 188)
                if hovered:
                    self._draw_glow_circle(pos, self.node_radius, EMERALD, alpha_mult=0.7)
            else:
                rim = (52, 68, 96)

            r_draw = self.node_radius + (3 if hovered and (is_next or is_prev) else 0)
            pygame.draw.circle(self.screen, (14, 21, 36), pos, r_draw)
            pygame.draw.circle(self.screen, rim, pos, r_draw, width=3 if (in_path or is_src or is_out) else 2)

            # Node label
            if is_src:
                lbl_top = "IN"
                lbl_sub = f"{self.level.start_voltage}V"
                t1 = self.font_small.render(lbl_top, True, CYAN)
                t2 = self.font_tiny.render(lbl_sub, True, TEXT_WHITE)
                self.screen.blit(t1, t1.get_rect(center=(pos[0], pos[1] - 7)))
                self.screen.blit(t2, t2.get_rect(center=(pos[0], pos[1] + 9)))
            elif is_out:
                lbl_top = "OUT"
                lbl_sub = f"{self.level.target_voltage}V"
                t1 = self.font_small.render(lbl_top, True, EMERALD if (in_path and self.current_v == self.level.target_voltage) else AMBER)
                t2 = self.font_tiny.render(lbl_sub, True, TEXT_WHITE)
                self.screen.blit(t1, t1.get_rect(center=(pos[0], pos[1] - 7)))
                self.screen.blit(t2, t2.get_rect(center=(pos[0], pos[1] + 9)))
            else:
                col_txt = TEXT_WHITE if (in_path or is_next) else TEXT_MUTED
                t = self.font_small.render(f"N{nid}", True, col_txt)
                self.screen.blit(t, t.get_rect(center=pos))

            # Subtle "BACK" ring hint on immediately previous node
            if is_prev and hovered:
                pygame.draw.circle(self.screen, AMBER, pos, r_draw + 5, width=1)

        # 6) Burst particles
        for p in self.particles:
            ratio = max(0.0, p["life"] / p["max_life"])
            col = (*p["color"], int(255 * ratio))
            psurf = pygame.Surface((16, 16), pygame.SRCALPHA)
            pygame.draw.circle(psurf, col, (8, 8), max(1, int(p["r"] * ratio)))
            self.screen.blit(psurf, (int(p["x"]) - 8, int(p["y"]) - 8))

    def _draw_voltage_meter(self, panel_rect: pygame.Rect) -> None:
        """
        Impressive LIVE VOLTAGE METER:
        Animated segmented bar, glowing target threshold line, exact delta
        readout, and live electric color shift.
        """
        target = self.level.target_voltage
        min_v = -6
        max_v = max(24, target + 8)
        span = max_v - min_v

        diff = self.current_v - target
        if diff == 0:
            v_col = EMERALD
            status_txt = "EXACT MATCH!"
        elif diff > 0:
            v_col = CORAL
            status_txt = f"+{diff}V TOO HIGH"
        else:
            v_col = CYAN
            status_txt = f"{diff}V NEEDED"

        # Header
        lbl = self.font_small.render("LIVE VOLTAGE METER", True, TEXT_MUTED)
        self.screen.blit(lbl, (panel_rect.x + 22, panel_rect.y + 18))

        # Big numeric readout
        val_txt = self.font_meter.render(f"{self.current_v:+d}V" if self.current_v < 0 else f"{self.current_v}V", True, v_col)
        self.screen.blit(val_txt, (panel_rect.x + 22, panel_rect.y + 42))

        tgt_txt = self.font_h2.render(f"/ {target}V TARGET", True, AMBER)
        self.screen.blit(tgt_txt, (panel_rect.x + 128, panel_rect.y + 56))

        # Status pill
        pill_col = v_col
        pill_rect = pygame.Rect(panel_rect.x + 22, panel_rect.y + 92, panel_rect.w - 44, 28)
        pygame.draw.rect(self.screen, (18, 28, 46), pill_rect, border_radius=7)
        pygame.draw.rect(self.screen, pill_col, pill_rect, width=1, border_radius=7)
        st = self.font_small.render(status_txt, True, pill_col)
        self.screen.blit(st, st.get_rect(center=pill_rect.center))

        # Segmented horizontal bar
        bar_rect = pygame.Rect(panel_rect.x + 22, panel_rect.y + 136, panel_rect.w - 44, 34)
        pygame.draw.rect(self.screen, (10, 16, 28), bar_rect, border_radius=8)
        pygame.draw.rect(self.screen, BG_PANEL_BORDER, bar_rect, width=1, border_radius=8)

        # Fill ratio using smoothed display_v
        clamped_v = max(min_v, min(max_v, self.display_v))
        ratio = (clamped_v - min_v) / span
        num_segs = 28
        seg_w = (bar_rect.w - 12) / num_segs
        for i in range(num_segs):
            seg_ratio = (i + 0.5) / num_segs
            sx = bar_rect.x + 6 + i * seg_w
            sy = bar_rect.y + 6
            sh = bar_rect.h - 12
            if seg_ratio <= ratio:
                # Gradient from cyan -> emerald near target -> coral above target
                seg_v = min_v + seg_ratio * span
                if abs(seg_v - target) <= 0.9:
                    sc = EMERALD
                elif seg_v > target:
                    sc = CORAL
                else:
                    sc = CYAN
                pygame.draw.rect(
                    self.screen, sc, (int(sx), sy, max(2, int(seg_w - 3)), sh), border_radius=2
                )
            else:
                pygame.draw.rect(
                    self.screen, (22, 32, 50), (int(sx), sy, max(2, int(seg_w - 3)), sh), border_radius=2
                )

        # Glowing target threshold tick line
        tgt_ratio = (target - min_v) / span
        tx = int(bar_rect.x + 6 + tgt_ratio * (bar_rect.w - 12))
        pygame.draw.line(self.screen, AMBER, (tx, bar_rect.y - 6), (tx, bar_rect.bottom + 6), 3)
        self._draw_glow_circle((tx, bar_rect.y + bar_rect.h // 2), 6, AMBER, alpha_mult=0.9)

        # Scale ticks
        for tick_v, align in [(min_v, "left"), (0, "mid"), (target, "tgt"), (max_v, "right")]:
            t_r = (tick_v - min_v) / span
            x = int(bar_rect.x + 6 + t_r * (bar_rect.w - 12))
            tt = self.font_tiny.render(f"{tick_v}V", True, AMBER if align == "tgt" else TEXT_DIM)
            if align == "left":
                self.screen.blit(tt, (bar_rect.x, bar_rect.bottom + 6))
            elif align == "right":
                self.screen.blit(tt, (bar_rect.right - tt.get_width(), bar_rect.bottom + 6))
            else:
                self.screen.blit(tt, (x - tt.get_width() // 2, bar_rect.bottom + 6))

    def _draw_trophy(self, cx: int, cy: int, scale: float = 1.0) -> None:
        """Procedural neon SPARK Trophy icon."""
        s = scale
        self._draw_glow_circle((cx, cy - int(6 * s)), int(42 * s), AMBER, alpha_mult=0.9)
        cup = [
            (cx - 28 * s, cy - 30 * s),
            (cx + 28 * s, cy - 30 * s),
            (cx + 18 * s, cy + 4 * s),
            (cx - 18 * s, cy + 4 * s),
        ]
        pygame.draw.polygon(self.screen, AMBER, cup)
        pygame.draw.polygon(self.screen, (255, 240, 175), cup, width=2)
        # Handles
        pygame.draw.arc(
            self.screen, AMBER,
            pygame.Rect(cx - 42 * s, cy - 26 * s, 20 * s, 24 * s),
            math.pi * 0.5, math.pi * 1.5, max(2, int(4 * s))
        )
        pygame.draw.arc(
            self.screen, AMBER,
            pygame.Rect(cx + 22 * s, cy - 26 * s, 20 * s, 24 * s),
            -math.pi * 0.5, math.pi * 0.5, max(2, int(4 * s))
        )
        # Stem & base
        pygame.draw.rect(self.screen, AMBER, (cx - 6 * s, cy + 4 * s, 12 * s, 16 * s))
        pygame.draw.rect(self.screen, AMBER, (cx - 22 * s, cy + 20 * s, 44 * s, 10 * s), border_radius=3)
        # Lightning spark emblem inside cup
        bolt = [
            (cx + 2 * s, cy - 24 * s),
            (cx - 6 * s, cy - 12 * s),
            (cx + 1 * s, cy - 12 * s),
            (cx - 3 * s, cy - 2 * s),
            (cx + 7 * s, cy - 15 * s),
            (cx, cy - 15 * s),
        ]
        pygame.draw.polygon(self.screen, BG_DARK, bolt)

    # -------------------------------------------------------------------------
    # Screen Renderers
    # -------------------------------------------------------------------------

    def _draw_top_header(self, right_text: str = "") -> None:
        title = self.font_h1.render("CIRCUIT CLASH 1: SPARK", True, CYAN)
        self.screen.blit(title, (68, 28))
        sub = self.font_body.render(
            f"{self.level.name}  |  {self.level.subtitle}", True, TEXT_MUTED
        )
        self.screen.blit(sub, (68, 66))
        if right_text:
            rt = self.font_h2.render(right_text, True, AMBER)
            self.screen.blit(rt, (WIDTH - rt.get_width() - 68, 38))

    def _render_title(self, mouse_pos: Tuple[int, int]) -> None:
        self._draw_background()

        # Glowing centered hero banner
        title_txt = self.font_title.render("CIRCUIT CLASH 1: SPARK", True, CYAN)
        glow_txt = self.font_title.render("CIRCUIT CLASH 1: SPARK", True, (0, 120, 160))
        self.screen.blit(glow_txt, glow_txt.get_rect(center=(WIDTH // 2 + 2, 132)))
        self.screen.blit(title_txt, title_txt.get_rect(center=(WIDTH // 2, 130)))

        tag = self.font_h2.render(
            "2-PLAYER LOCAL CIRCUIT PUZZLE  |  BFS + DFS BACKTRACKING", True, TEXT_MUTED
        )
        self.screen.blit(tag, tag.get_rect(center=(WIDTH // 2, 186)))

        # Rules summary card
        card = pygame.Rect(270, 236, 740, 212)
        pygame.draw.rect(self.screen, BG_PANEL, card, border_radius=16)
        pygame.draw.rect(self.screen, BG_PANEL_BORDER, card, width=2, border_radius=16)
        rules = [
            ("MISSION", "Connect IN (top-left) to OUT (bottom-right) at exact TARGET VOLTAGE."),
            ("RULE", "4x4 weighted graph — each wire adds/subtracts V and costs $."),
            ("NO REUSE", "Simple path only — you cannot revisit any junction in a path."),
            ("TROPHY", "Exact match + LOWEST COST wins. Ties: fewer moves -> faster time."),
            ("ALGORITHMS", "BFS checks reachability live. DFS backtracking verifies solvability."),
        ]
        for i, (k, v) in enumerate(rules):
            yk = card.y + 24 + i * 36
            tk = self.font_small.render(k, True, EMERALD if i == 4 else AMBER)
            tv = self.font_body.render(v, True, TEXT_WHITE)
            self.screen.blit(tk, (card.x + 28, yk + 2))
            self.screen.blit(tv, (card.x + 150, yk))

        # Level selector strip
        lvl_box = pygame.Rect(490, 474, 300, 58)
        pygame.draw.rect(self.screen, BG_PANEL, lvl_box, border_radius=10)
        pygame.draw.rect(self.screen, CYAN, lvl_box, width=2, border_radius=10)
        lt = self.font_small.render(self.level.name, True, TEXT_WHITE)
        ls = self.font_tiny.render(
            f"Target: {self.level.target_voltage}V  |  DFS Optimal Cost: ${self.level.optimal.cost}",
            True,
            AMBER,
        )
        self.screen.blit(lt, lt.get_rect(center=(lvl_box.centerx, lvl_box.y + 20)))
        self.screen.blit(ls, ls.get_rect(center=(lvl_box.centerx, lvl_box.y + 40)))

        self.btn_level_prev.draw(self.screen, self.font_h2, mouse_pos)
        self.btn_level_next.draw(self.screen, self.font_h2, mouse_pos)
        self.btn_start.draw(self.screen, self.font_h2, mouse_pos)
        self.btn_level_rand.draw(self.screen, self.font_small, mouse_pos)

        foot = self.font_tiny.render(
            "Pure Python + Pygame  •  Zero NetworkX  •  Hotseat 2-Player DAA Project",
            True,
            TEXT_DIM,
        )
        self.screen.blit(foot, foot.get_rect(center=(WIDTH // 2, HEIGHT - 32)))

    def _render_play(self, mouse_pos: Tuple[int, int]) -> None:
        self._draw_background()
        pcolor = self.player_colors[self.current_player]
        pname = self.player_names[self.current_player]
        self._draw_top_header(right_text=f"TURN: {pname}")

        self._draw_board(
            active_path=self.path,
            active_color=pcolor,
            interactive=True,
            optimal_path=None,
            mouse_pos=mouse_pos,
        )

        # Right-side HUD Panel
        panel_x, panel_w = 815, 425
        # 1. Player Banner
        p_card = pygame.Rect(panel_x, 108, panel_w, 72)
        pygame.draw.rect(self.screen, BG_PANEL, p_card, border_radius=14)
        pygame.draw.rect(self.screen, pcolor, p_card, width=2, border_radius=14)
        tp = self.font_h1.render(pname, True, pcolor)
        self.screen.blit(tp, (p_card.x + 22, p_card.y + 18))
        live_time = time.perf_counter() - self.turn_start_time
        tt = self.font_h2.render(f"{live_time:05.1f}s", True, TEXT_WHITE)
        self.screen.blit(tt, (p_card.right - tt.get_width() - 22, p_card.y + 23))

        # 2. Live Voltage Meter
        m_card = pygame.Rect(panel_x, 196, panel_w, 206)
        pygame.draw.rect(self.screen, BG_PANEL, m_card, border_radius=14)
        pygame.draw.rect(self.screen, BG_PANEL_BORDER, m_card, width=2, border_radius=14)
        self._draw_voltage_meter(m_card)

        # 3. Stats & Live BFS Status
        s_card = pygame.Rect(panel_x, 418, panel_w, 158)
        pygame.draw.rect(self.screen, BG_PANEL, s_card, border_radius=14)
        pygame.draw.rect(self.screen, BG_PANEL_BORDER, s_card, width=2, border_radius=14)

        stats = [
            ("COMPONENT COST", f"${self.current_cost}", AMBER),
            ("MOVES TAKEN", f"{self.moves}", TEXT_WHITE),
            ("PATH LENGTH", f"{len(self.path)} nodes", TEXT_WHITE),
        ]
        for idx, (lbl, val, col) in enumerate(stats):
            yy = s_card.y + 18 + idx * 32
            self.screen.blit(self.font_small.render(lbl, True, TEXT_MUTED), (s_card.x + 22, yy))
            tv = self.font_h2.render(val, True, col)
            self.screen.blit(tv, (s_card.right - tv.get_width() - 22, yy - 4))

        # BFS live badge
        bfs_rect = pygame.Rect(s_card.x + 20, s_card.bottom - 42, s_card.w - 40, 28)
        if self.path[-1] == OUTPUT_NODE and self.current_v == self.level.target_voltage:
            b_col, b_txt = EMERALD, "EXACT MATCH! CLICK LOCK IN OR PRESS ENTER"
        elif self.path[-1] == OUTPUT_NODE:
            b_col, b_txt = CORAL, "AT OUTPUT — WRONG VOLTAGE! UNDO TO ADJUST"
        elif self.bfs_ok:
            b_col, b_txt = EMERALD, f"BFS: OUTPUT REACHABLE ({self.bfs_hops} HOPS MIN)"
        else:
            b_col, b_txt = CORAL, "BFS: DEAD END — UNDO OR RESET!"
        pygame.draw.rect(self.screen, (14, 22, 36), bfs_rect, border_radius=6)
        pygame.draw.rect(self.screen, b_col, bfs_rect, width=1, border_radius=6)
        bt = self.font_tiny.render(b_txt, True, b_col)
        self.screen.blit(bt, bt.get_rect(center=bfs_rect.center))

        # 4. Control Buttons
        self.btn_undo.draw(self.screen, self.font_small, mouse_pos)
        self.btn_reset.draw(self.screen, self.font_small, mouse_pos)
        self.btn_lock.draw(self.screen, self.font_h2, mouse_pos)
        self.btn_forfeit.draw(self.screen, self.font_small, mouse_pos)

        # Tiny legend below board
        leg = self.font_tiny.render(
            "Click adjacent node to wire  •  Click previous node or [Z] to backtrack  •  [R] reset",
            True,
            TEXT_DIM,
        )
        self.screen.blit(leg, (68, 760))

    def _render_handoff(self, mouse_pos: Tuple[int, int]) -> None:
        self._draw_background()
        r1 = self.results[0]
        assert r1 is not None

        card = pygame.Rect(280, 175, 720, 440)
        pygame.draw.rect(self.screen, BG_PANEL, card, border_radius=20)
        pygame.draw.rect(self.screen, MAGENTA, card, width=2, border_radius=20)

        self._draw_glow_circle((WIDTH // 2, 248), 32, CYAN, alpha_mult=0.7)
        h1 = self.font_h1.render("PLAYER 1 LOCKED IN!", True, CYAN)
        self.screen.blit(h1, h1.get_rect(center=(WIDTH // 2, 250)))

        status_line = (
            "Status: Exact target voltage matched! (Score hidden for fair play)"
            if r1.matched
            else "Status: Turn ended without exact match."
        )
        ts = self.font_body.render(status_line, True, EMERALD if r1.matched else CORAL)
        self.screen.blit(ts, ts.get_rect(center=(WIDTH // 2, 316)))

        instr = self.font_h1.render("PASS COMPUTER TO PLAYER 2", True, MAGENTA)
        self.screen.blit(instr, instr.get_rect(center=(WIDTH // 2, 392)))

        sub = self.font_body.render(
            "Same 4x4 board. Same target voltage. Lowest cost takes the trophy.",
            True,
            TEXT_MUTED,
        )
        self.screen.blit(sub, sub.get_rect(center=(WIDTH // 2, 442)))

        self.btn_handoff.draw(self.screen, self.font_h2, mouse_pos)

    def _render_results(self, mouse_pos: Tuple[int, int]) -> None:
        self._draw_background()
        r1, r2 = self.results[0], self.results[1]
        assert r1 is not None and r2 is not None
        winner_idx, reason = self._determine_winner()

        header_right = "MATCH COMPLETE"
        self._draw_top_header(right_text=header_right)

        # Show winner's path (or optimal if toggled) on the board
        display_path = (
            r1.path if winner_idx == 0 else (r2.path if winner_idx == 1 else r1.path)
        )
        display_col = (
            CYAN if winner_idx == 0 else (MAGENTA if winner_idx == 1 else EMERALD)
        )
        opt_path = self.level.optimal.path if self.show_optimal else None
        self._draw_board(
            active_path=display_path,
            active_color=display_col,
            interactive=False,
            optimal_path=opt_path,
            mouse_pos=mouse_pos,
        )

        # Right Results Panel
        panel_x, panel_w = 815, 425
        # Trophy Banner
        w_card = pygame.Rect(panel_x, 108, panel_w, 180)
        pygame.draw.rect(self.screen, BG_PANEL, w_card, border_radius=14)
        border_c = (
            CYAN if winner_idx == 0 else (MAGENTA if winner_idx == 1 else AMBER)
        )
        pygame.draw.rect(self.screen, border_c, w_card, width=2, border_radius=14)

        self._draw_trophy(w_card.centerx, w_card.y + 56, scale=0.95)
        if winner_idx in (0, 1):
            win_title = f"{self.player_names[winner_idx]} WINS!"
            win_col = self.player_colors[winner_idx]
        elif winner_idx == -1:
            win_title = "EXACT TIE!"
            win_col = AMBER
        else:
            win_title = "NO TROPHY AWARDED"
            win_col = CORAL

        tw = self.font_h1.render(win_title, True, win_col)
        self.screen.blit(tw, tw.get_rect(center=(w_card.centerx, w_card.y + 124)))
        tr = self.font_small.render(reason, True, TEXT_WHITE)
        self.screen.blit(tr, tr.get_rect(center=(w_card.centerx, w_card.y + 154)))

        # Comparison Table Card (P1 vs P2 vs DFS Optimal)
        t_card = pygame.Rect(panel_x, 304, panel_w, 250)
        pygame.draw.rect(self.screen, BG_PANEL, t_card, border_radius=14)
        pygame.draw.rect(self.screen, BG_PANEL_BORDER, t_card, width=2, border_radius=14)

        col_x = [t_card.x + 18, t_card.x + 165, t_card.x + 258, t_card.x + 345]
        headers = [("METRIC", TEXT_MUTED), ("P1", CYAN), ("P2", MAGENTA), ("DFS*", GOLD_OPTIMAL)]
        for i, (h, c) in enumerate(headers):
            self.screen.blit(self.font_small.render(h, True, c), (col_x[i], t_card.y + 20))
        pygame.draw.line(
            self.screen, BG_PANEL_BORDER, (t_card.x + 16, t_card.y + 44), (t_card.right - 16, t_card.y + 44), 1
        )

        opt = self.level.optimal
        rows = [
            ("MATCH", "YES" if r1.matched else "NO", "YES" if r2.matched else "NO", "YES"),
            ("COST ($)", f"${r1.cost}", f"${r2.cost}", f"${opt.cost}"),
            ("MOVES", f"{r1.moves}", f"{r2.moves}", f"{opt.moves}"),
            ("TIME (s)", f"{r1.elapsed:.1f}s", f"{r2.elapsed:.1f}s", "AI"),
        ]
        for r_i, (m, v1, v2, vo) in enumerate(rows):
            yy = t_card.y + 62 + r_i * 36
            self.screen.blit(self.font_small.render(m, True, TEXT_MUTED), (col_x[0], yy))
            self.screen.blit(self.font_body.render(v1, True, TEXT_WHITE), (col_x[1], yy - 2))
            self.screen.blit(self.font_body.render(v2, True, TEXT_WHITE), (col_x[2], yy - 2))
            self.screen.blit(self.font_body.render(vo, True, GOLD_OPTIMAL), (col_x[3], yy - 2))

        note = self.font_tiny.render(
            f"*DFS+Backtracking explored {opt.nodes_explored} states (pruned).",
            True,
            TEXT_DIM,
        )
        self.screen.blit(note, (t_card.x + 18, t_card.bottom - 28))

        self.btn_opt.label = (
            "HIDE OPTIMAL DFS PATH [O]" if self.show_optimal else "SHOW OPTIMAL DFS PATH [O]"
        )
        self.btn_opt.draw(self.screen, self.font_small, mouse_pos)
        self.btn_rematch.draw(self.screen, self.font_small, mouse_pos)
        self.btn_next_lvl.draw(self.screen, self.font_small, mouse_pos)
        self.btn_menu.draw(self.screen, self.font_small, mouse_pos)

    # -------------------------------------------------------------------------
    # Event Loop
    # -------------------------------------------------------------------------

    def _handle_click(self, pos: Tuple[int, int]) -> None:
        if self.state == "TITLE":
            if self.btn_level_prev.is_clicked(pos):
                self.level_index = (self.level_index - 1) % len(self.levels)
                self.level = self.levels[self.level_index]
            elif self.btn_level_next.is_clicked(pos):
                self.level_index = (self.level_index + 1) % len(self.levels)
                self.level = self.levels[self.level_index]
            elif self.btn_level_rand.is_clicked(pos):
                new_lvl = generate_random_level(len(self.levels) + 1)
                self.levels.append(new_lvl)
                self.level_index = len(self.levels) - 1
                self.level = new_lvl
            elif self.btn_start.is_clicked(pos):
                self._start_match()

        elif self.state == "PLAY":
            if self.btn_undo.is_clicked(pos):
                self._undo_step()
                return
            if self.btn_reset.is_clicked(pos):
                self._reset_path()
                return
            if self.btn_lock.is_clicked(pos):
                self._lock_in_player(forfeited=False)
                return
            if self.btn_forfeit.is_clicked(pos):
                self._lock_in_player(forfeited=True)
                return
            # Check board node clicks
            for nid, npos in self.node_positions.items():
                if math.hypot(pos[0] - npos[0], pos[1] - npos[1]) <= self.node_radius + 10:
                    self._try_move_to(nid)
                    return

        elif self.state == "HANDOFF":
            if self.btn_handoff.is_clicked(pos):
                self._start_turn(1)
                self.state = "PLAY"

        elif self.state == "RESULTS":
            if self.btn_opt.is_clicked(pos):
                self.show_optimal = not self.show_optimal
            elif self.btn_rematch.is_clicked(pos):
                self._start_match()
            elif self.btn_next_lvl.is_clicked(pos):
                if self.level_index + 1 < len(self.levels):
                    self.level_index += 1
                    self.level = self.levels[self.level_index]
                else:
                    new_lvl = generate_random_level(len(self.levels) + 1)
                    self.levels.append(new_lvl)
                    self.level_index = len(self.levels) - 1
                    self.level = new_lvl
                self._start_match()
            elif self.btn_menu.is_clicked(pos):
                self.state = "TITLE"

    def _handle_key(self, key: int) -> None:
        if key == pygame.K_ESCAPE:
            pygame.quit()
            sys.exit(0)

        if self.state == "TITLE":
            if key in (pygame.K_RETURN, pygame.K_SPACE):
                self._start_match()
            elif key == pygame.K_LEFT:
                self.level_index = (self.level_index - 1) % len(self.levels)
                self.level = self.levels[self.level_index]
            elif key == pygame.K_RIGHT:
                self.level_index = (self.level_index + 1) % len(self.levels)
                self.level = self.levels[self.level_index]

        elif self.state == "PLAY":
            if key in (pygame.K_z, pygame.K_BACKSPACE):
                self._undo_step()
            elif key == pygame.K_r:
                self._reset_path()
            elif key in (pygame.K_RETURN, pygame.K_SPACE) and self.btn_lock.enabled:
                self._lock_in_player(forfeited=False)

        elif self.state == "HANDOFF":
            if key in (pygame.K_SPACE, pygame.K_RETURN):
                self._start_turn(1)
                self.state = "PLAY"

        elif self.state == "RESULTS":
            if key == pygame.K_o:
                self.show_optimal = not self.show_optimal
            elif key == pygame.K_r:
                self._start_match()

    def _update(self, dt: float) -> None:
        self.anim_time += dt
        self.spark_phase = (self.spark_phase + dt * 0.72) % 1.0
        # Smooth lerp for live voltage meter
        self.display_v += (self.current_v - self.display_v) * min(1.0, dt * 10.0)
        if self.flash_timer > 0:
            self.flash_timer = max(0.0, self.flash_timer - dt)

        alive: List[dict] = []
        for p in self.particles:
            p["life"] -= dt
            if p["life"] > 0:
                p["x"] += p["vx"] * dt
                p["y"] += p["vy"] * dt
                p["vx"] *= 0.94
                p["vy"] *= 0.94
                alive.append(p)
        self.particles = alive

    def run(self) -> None:
        while True:
            dt = self.clock.tick(FPS) / 1000.0
            mouse_pos = pygame.mouse.get_pos()

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    sys.exit(0)
                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    self._handle_click(event.pos)
                elif event.type == pygame.KEYDOWN:
                    self._handle_key(event.key)

            self._update(dt)

            if self.state == "TITLE":
                self._render_title(mouse_pos)
            elif self.state == "PLAY":
                self._render_play(mouse_pos)
            elif self.state == "HANDOFF":
                self._render_handoff(mouse_pos)
            elif self.state == "RESULTS":
                self._render_results(mouse_pos)

            pygame.display.flip()


def run_self_test() -> None:
    """Headless verification of all curated levels & random generator."""
    levels = create_curated_levels()
    for lvl in levels:
        assert bfs_is_reachable(lvl.graph, SOURCE_NODE, OUTPUT_NODE)
        opt = lvl.optimal
        print(
            f"[OK] {lvl.name} | Target={lvl.target_voltage}V | "
            f"Optimal Cost=${opt.cost} | Moves={opt.moves} | "
            f"States={opt.nodes_explored} | Path={opt.path}"
        )
    for i in range(5):
        rl = generate_random_level(4 + i)
        assert bfs_is_reachable(rl.graph, SOURCE_NODE, OUTPUT_NODE)
        print(
            f"[OK] {rl.name} | Target={rl.target_voltage}V | "
            f"Optimal Cost=${rl.optimal.cost} | Moves={rl.optimal.moves} | "
            f"States={rl.optimal.nodes_explored}"
        )


if __name__ == "__main__":
    if "--self-test" in sys.argv:
        run_self_test()
    else:
        CircuitClashGame().run()