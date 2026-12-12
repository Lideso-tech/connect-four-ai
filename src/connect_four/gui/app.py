from __future__ import annotations

import queue
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pygame

from connect_four.agents.base import Agent
from connect_four.agents.minimax import MinimaxAgent
from connect_four.agents.registry import LEVELS, available_agents, create_agent
from connect_four.bitboard import BitBoard
from connect_four.board import COLUMNS, ROWS, winning_cells
from connect_four.explain.activations import LayerActivation, agent_activations, normalize
from connect_four.explain.evalbar import PositionEvaluator, player_one_share
from connect_four.explain.saliency import agent_evaluator, occlusion_saliency
from connect_four.explain.thoughts import column_thoughts
from connect_four.game import DRAW, Game, GameRecord, result_text
from connect_four.gui import theme
from connect_four.gui.profile import PROFILE_PATH, Achievement, GameSummary, Profile
from connect_four.paths import DATA_DIR

REPLAY_DIR = DATA_DIR / "replays"
MODES = ("human-ai", "ai-human", "ai-ai", "human-human")
SPEEDS = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0)


@dataclass
class GuiConfig:
    p1: str = "human"
    p2: str = "minimax"
    level_p1: str = "hard"
    level_p2: str = "hard"
    language: str = "de"
    chat_mode: str = "intent"
    speed: float = 1.0
    seed: int | None = None
    profile_path: Path = PROFILE_PATH
    save_replays: bool = True
    show_thoughts: bool = True
    show_heatmap: bool = False
    show_neurons: bool = False


@dataclass
class Button:
    label: str
    rect: pygame.Rect
    action: Callable[[], None]
    toggled: Callable[[], bool] | None = None


@dataclass
class Falling:
    column: int
    player: int
    target_row: int
    y: float
    speed: float = 0.0


@dataclass
class Toast:
    title: str
    text: str
    until: float


@dataclass
class Seat:
    kind: str
    level: str
    agent: Agent | None = None

    @property
    def is_human(self) -> bool:
        return self.agent is None

    @property
    def label(self) -> str:
        return "Human" if self.is_human else f"{self.kind} ({self.level})"


class Worker:
    def __init__(self) -> None:
        self.jobs: queue.Queue[tuple[str, int, Callable[[], Any]]] = queue.Queue()
        self.results: queue.Queue[tuple[str, int, Any]] = queue.Queue()
        self.pending: set[tuple[str, int]] = set()
        self.thread = threading.Thread(target=self.loop, daemon=True)
        self.thread.start()

    def loop(self) -> None:
        while True:
            kind, key, job = self.jobs.get()
            try:
                result = job()
            except Exception as error:
                result = error
            self.results.put((kind, key, result))

    def submit(self, kind: str, key: int, job: Callable[[], Any]) -> None:
        if (kind, key) in self.pending:
            return
        self.pending.add((kind, key))
        self.jobs.put((kind, key, job))

    def drain(self) -> list[tuple[str, int, Any]]:
        items = []
        while True:
            try:
                kind, key, result = self.results.get_nowait()
            except queue.Empty:
                return items
            self.pending.discard((kind, key))
            items.append((kind, key, result))

    def busy(self, kind: str) -> bool:
        return any(k == kind for k, _ in self.pending)


class App:
    def __init__(self, config: GuiConfig | None = None, headless: bool = False) -> None:
        self.config = config or GuiConfig()
        pygame.init()
        pygame.display.set_caption("Connect Four AI")
        flags = 0
        self.screen = pygame.display.set_mode((theme.WIDTH, theme.HEIGHT), flags)
        self.headless = headless
        self.clock = pygame.time.Clock()
        self.fonts = {
            "title": pygame.font.SysFont("segoeui,arial,dejavusans", 30, bold=True),
            "big": pygame.font.SysFont("segoeui,arial,dejavusans", 22, bold=True),
            "text": pygame.font.SysFont("segoeui,arial,dejavusans", 17),
            "small": pygame.font.SysFont("segoeui,arial,dejavusans", 14),
        }
        self.background = self.make_background()
        self.profile = Profile.load(self.config.profile_path)
        self.worker = Worker()
        self.evaluator = PositionEvaluator(depth=4)
        self.chat = self.make_chat()
        self.speed_index = SPEEDS.index(self.config.speed) if self.config.speed in SPEEDS else 2
        self.mode = self.mode_from_config()
        self.opponent_kind = self.config.p2 if self.config.p2 != "human" else self.config.p1
        if self.opponent_kind == "human":
            self.opponent_kind = "minimax"
        self.level = self.config.level_p2 if self.config.p2 != "human" else self.config.level_p1
        self.running = True
        self.chat_focus = False
        self.chat_input = ""
        self.messages: list[tuple[str, str]] = []
        self.toasts: list[Toast] = []
        self.hover_column: int | None = None
        self.hint: tuple[int, float] | None = None
        self.buttons: list[Button] = []
        self.replay: list[int] | None = None
        self.replay_index = 0
        self.replay_timer = 0.0
        self.build_buttons()
        self.new_game()

    def make_chat(self):
        try:
            from connect_four.chat.bot import ChatBot

            return ChatBot.create(self.config.language, self.config.chat_mode, self.config.seed)
        except (OSError, ValueError, ImportError):
            from connect_four.chat.bot import ChatBot

            return ChatBot(self.config.language, "template", self.config.seed)

    def mode_from_config(self) -> str:
        one_human = self.config.p1 == "human"
        two_human = self.config.p2 == "human"
        if one_human and two_human:
            return "human-human"
        if one_human:
            return "human-ai"
        if two_human:
            return "ai-human"
        return "ai-ai"

    def make_background(self) -> pygame.Surface:
        surface = pygame.Surface((theme.WIDTH, theme.HEIGHT))
        for y in range(theme.HEIGHT):
            color = theme.blend(theme.BACKGROUND_TOP, theme.BACKGROUND, y / theme.HEIGHT)
            pygame.draw.line(surface, color, (0, y), (theme.WIDTH, y))
        return surface

    def make_agent(self, kind: str, level: str) -> Agent:
        try:
            return create_agent(kind, level, seed=self.config.seed)
        except (FileNotFoundError, ImportError) as error:
            self.say("system", f"{kind} unavailable ({error.__class__.__name__}), using minimax")
            return create_agent("minimax", level, seed=self.config.seed)

    def seat_for(self, human: bool, kind: str, level: str) -> Seat:
        if human:
            return Seat("human", level)
        return Seat(kind, level, self.make_agent(kind, level))

    def new_game(self) -> None:
        if self.mode == "ai-ai" and self.config.p1 != "human" and self.config.p2 != "human":
            first_kind, second_kind = self.config.p1, self.config.p2
        else:
            first_kind = second_kind = self.opponent_kind
        self.seats = {
            1: self.seat_for(self.mode in ("human-ai", "human-human"), first_kind, self.level),
            2: self.seat_for(self.mode in ("ai-human", "human-human"), second_kind, self.level),
        }
        self.game = Game(self.seats[1].label, self.seats[2].label)
        self.falling: Falling | None = None
        self.thoughts: dict[int, float] = {}
        self.thought_player = 1
        self.eval_one = 0.5
        self.eval_values: dict[int, float] = {}
        self.heat: np.ndarray | None = None
        self.activations: list[LayerActivation] = []
        self.last_move_time = time.perf_counter()
        self.finished = False
        self.min_eval_for_human = 0.0
        self.replay = None
        self.hint = None
        if self.ai_vs_human():
            self.say("ai", self.chat.greeting())
        self.request_analysis()

    def ai_vs_human(self) -> bool:
        return self.mode in ("human-ai", "ai-human")

    def ai_player(self) -> int | None:
        if self.mode == "human-ai":
            return 2
        if self.mode == "ai-human":
            return 1
        return None

    def say(self, speaker: str, text: str | None) -> None:
        if text:
            self.messages.append((speaker, text))
            self.messages = self.messages[-40:]

    def toast(self, achievement: Achievement) -> None:
        until = time.perf_counter() + 4.0
        self.toasts.append(
            Toast(f"Achievement: {achievement.title}", achievement.description, until)
        )

    def build_buttons(self) -> None:
        specs: list[tuple[str, Callable[[], None], Callable[[], bool] | None]] = [
            ("New game", self.new_game, None),
            ("Undo", self.undo, None),
            ("Hint", self.request_hint, None),
            ("Mode", self.cycle_mode, None),
            ("Opponent", self.cycle_opponent, None),
            ("Level", self.cycle_level, None),
            ("Thoughts", self.toggle_thoughts, lambda: self.config.show_thoughts),
            ("Heatmap", self.toggle_heatmap, lambda: self.config.show_heatmap),
            ("Neurons", self.toggle_neurons, lambda: self.config.show_neurons),
            ("Replay", self.start_replay, lambda: self.replay is not None),
            ("Slower", self.slower, None),
            ("Faster", self.faster, None),
        ]
        x0, y0 = theme.PANEL_X + 16, 70
        width, height, gap = 122, 34, 8
        for index, (label, action, toggled) in enumerate(specs):
            row, column = divmod(index, 4)
            rect = pygame.Rect(
                x0 + column * (width + gap), y0 + row * (height + gap), width, height
            )
            self.buttons.append(Button(label, rect, action, toggled))

    def cycle_mode(self) -> None:
        self.mode = MODES[(MODES.index(self.mode) + 1) % len(MODES)]
        self.config.p1 = "human" if self.mode in ("human-ai", "human-human") else self.opponent_kind
        self.config.p2 = "human" if self.mode in ("ai-human", "human-human") else self.opponent_kind
        self.new_game()

    def cycle_opponent(self) -> None:
        names = available_agents()
        index = names.index(self.opponent_kind) if self.opponent_kind in names else -1
        self.opponent_kind = names[(index + 1) % len(names)]
        if self.mode == "ai-ai":
            self.config.p1 = self.config.p2 = self.opponent_kind
        self.new_game()

    def cycle_level(self) -> None:
        self.level = LEVELS[(LEVELS.index(self.level) + 1) % len(LEVELS)]
        self.new_game()

    def toggle_thoughts(self) -> None:
        self.config.show_thoughts = not self.config.show_thoughts
        self.request_analysis()

    def toggle_heatmap(self) -> None:
        self.config.show_heatmap = not self.config.show_heatmap
        self.request_analysis()

    def toggle_neurons(self) -> None:
        self.config.show_neurons = not self.config.show_neurons
        self.request_analysis()

    def slower(self) -> None:
        self.speed_index = max(0, self.speed_index - 1)

    def faster(self) -> None:
        self.speed_index = min(len(SPEEDS) - 1, self.speed_index + 1)

    @property
    def speed(self) -> float:
        return SPEEDS[self.speed_index]

    def undo(self) -> None:
        if self.replay is not None or self.falling is not None or not self.game.moves:
            return
        steps = 2 if self.ai_vs_human() and len(self.game.moves) >= 2 else 1
        if self.ai_vs_human() and self.seats[self.game.player_to_move].is_human is False:
            steps = 1
        self.game.undo(steps)
        self.finished = False
        for achievement in self.profile.record_undo():
            self.toast(achievement)
        self.request_analysis()

    def request_hint(self) -> None:
        board = self.game.board.copy()
        if board.is_terminal():
            return
        self.worker.submit("hint", board.key(), lambda: MinimaxAgent(depth=6).select_move(board))

    def start_replay(self) -> None:
        if self.replay is not None:
            self.replay = None
            return
        moves = self.game.moves[:] if self.game.is_over() else None
        if moves is None:
            files = sorted(REPLAY_DIR.glob("*.json")) if REPLAY_DIR.exists() else []
            if not files:
                self.say("system", "no replays saved yet")
                return
            moves = GameRecord.load(files[-1]).moves
        self.replay = moves
        self.replay_index = 0
        self.replay_timer = time.perf_counter()

    def analysis_agent(self) -> Agent:
        player = self.game.player_to_move
        seat = self.seats[player]
        if seat.agent is not None:
            return seat.agent
        other = self.seats[3 - player]
        return other.agent or MinimaxAgent(depth=4)

    def request_analysis(self) -> None:
        board = self.game.board.copy()
        key = board.key()
        evaluator = self.evaluator
        self.worker.submit("eval", key, lambda: evaluator.evaluate(board).value)
        if board.is_terminal():
            return
        agent = self.analysis_agent()
        if self.config.show_thoughts:
            self.worker.submit("thoughts", key, lambda: column_thoughts(agent, board.copy()))
        if self.config.show_heatmap:
            neural = hasattr(agent, "column_values")
            heat_evaluator = agent_evaluator(agent) if neural else PositionEvaluator(depth=2)
            self.worker.submit("heat", key, lambda: occlusion_saliency(board, heat_evaluator))
        if self.config.show_neurons:
            self.worker.submit("neurons", key, lambda: agent_activations(agent, board))

    def human_move(self, column: int) -> None:
        if self.replay is not None or self.falling is not None or self.game.is_over():
            return
        seat = self.seats[self.game.player_to_move]
        if not seat.is_human or not self.game.board.can_play(column):
            return
        self.start_drop(column)

    def start_drop(self, column: int) -> None:
        target_row = ROWS - 1 - self.game.board.column_height(column)
        self.falling = Falling(column, self.game.player_to_move, target_row, -theme.CELL * 0.6)
        self.hint = None

    def finish_drop(self) -> None:
        assert self.falling is not None
        self.game.play(self.falling.column)
        self.falling = None
        self.last_move_time = time.perf_counter()
        self.request_analysis()
        if self.game.is_over():
            self.end_game()

    def end_game(self) -> None:
        if self.finished:
            return
        self.finished = True
        winner = self.game.result()
        self.say("system", result_text(winner, self.seats[1].label, self.seats[2].label))
        ai = self.ai_player()
        record = self.game.record(source="gui", level=self.level)
        if ai is not None:
            self.say("ai", self.chat.on_game_end(winner, ai))
            human = 3 - ai
            summary = GameSummary(
                human_won=winner == human,
                draw=winner == DRAW,
                opponent=self.seats[ai].kind,
                level=self.level,
                total_moves=len(self.game.moves),
                min_eval_for_human=self.min_eval_for_human,
                human_opened_center=len(self.game.moves) > human - 1
                and self.game.moves[human - 1] == 3,
            )
            for achievement in self.profile.record_game(summary):
                self.toast(achievement)
            if self.config.save_replays:
                from connect_four.training.human_games import HUMAN_GAMES_DIR

                record.save(HUMAN_GAMES_DIR / f"gui_{int(time.time() * 1000)}.json")
        elif self.mode == "ai-ai":
            spectate = GameSummary(False, False, "", self.level, 0, 0.0, False, spectated=True)
            for achievement in self.profile.record_game(spectate):
                self.toast(achievement)
        if self.config.save_replays:
            record.save(REPLAY_DIR / f"replay_{int(time.time() * 1000)}.json")
        self.profile.save(self.config.profile_path)

    def send_chat(self) -> None:
        text = self.chat_input.strip()
        self.chat_input = ""
        if not text:
            return
        self.say("you", text)
        self.say("ai", self.chat.reply(text))
        for achievement in self.profile.record_chat():
            self.toast(achievement)

    def handle_results(self) -> None:
        current = self.game.board.key()
        for kind, key, result in self.worker.drain():
            if isinstance(result, Exception):
                self.say("system", f"{kind} failed: {result}")
                continue
            if key != current:
                continue
            if kind == "move" and self.falling is None and not self.game.is_over():
                self.start_drop(int(result))
            elif kind == "eval":
                self.update_eval(float(result))
            elif kind == "thoughts":
                self.thoughts = result
                self.thought_player = self.game.player_to_move
            elif kind == "heat":
                self.heat = result
            elif kind == "neurons":
                self.activations = result
            elif kind == "hint":
                self.hint = (int(result), time.perf_counter() + 3.0)

    def update_eval(self, value: float) -> None:
        board = self.game.board
        previous = self.eval_one
        self.eval_one = player_one_share(board, value)
        ai = self.ai_player()
        if ai is None:
            return
        value_ai_now = (self.eval_one * 2 - 1) * (1 if ai == 1 else -1)
        value_ai_before = (previous * 2 - 1) * (1 if ai == 1 else -1)
        self.min_eval_for_human = min(self.min_eval_for_human, -value_ai_now)
        if board.moves and board.last_player != ai and not board.is_terminal():
            self.say("ai", self.chat.on_move(board, ai, value_ai_before, value_ai_now))

    def update(self) -> None:
        self.handle_results()
        now = time.perf_counter()
        self.toasts = [t for t in self.toasts if t.until > now]
        if self.hint and self.hint[1] < now:
            self.hint = None
        if self.replay is not None:
            delay = 0.7 / self.speed
            if now - self.replay_timer > delay and self.replay_index < len(self.replay):
                self.replay_index += 1
                self.replay_timer = now
            return
        if self.falling is not None:
            self.falling.speed += 2.2 * max(1.0, self.speed)
            self.falling.y += self.falling.speed
            target_y = self.falling.target_row * theme.CELL
            if self.falling.y >= target_y:
                self.falling.y = target_y
                self.finish_drop()
            return
        if self.game.is_over():
            if self.mode == "ai-ai" and now - self.last_move_time > 3.0 / self.speed:
                self.new_game()
            return
        seat = self.seats[self.game.player_to_move]
        if seat.agent is not None:
            delay = 0.25 if self.ai_vs_human() else 0.9 / self.speed
            if now - self.last_move_time >= delay:
                board = self.game.board.copy()
                agent = seat.agent
                self.worker.submit("move", board.key(), lambda: agent.select_move(board))

    def handle_event(self, event: pygame.event.Event) -> None:
        if event.type == pygame.QUIT:
            self.running = False
        elif event.type == pygame.MOUSEMOTION:
            x, y = event.pos
            column = (x - theme.BOARD_X) // theme.CELL
            inside = 0 <= column < COLUMNS and theme.BOARD_Y - 60 <= y <= theme.BOARD_Y + 480
            self.hover_column = column if inside else None
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            for button in self.buttons:
                if button.rect.collidepoint(event.pos):
                    button.action()
                    return
            if self.chat_box_rect().collidepoint(event.pos):
                self.chat_focus = True
                return
            self.chat_focus = False
            if self.hover_column is not None:
                self.human_move(self.hover_column)
        elif event.type == pygame.KEYDOWN:
            self.handle_key(event)

    def handle_key(self, event: pygame.event.Event) -> None:
        if self.chat_focus:
            if event.key == pygame.K_RETURN:
                self.send_chat()
                self.chat_focus = False
            elif event.key == pygame.K_ESCAPE:
                self.chat_focus = False
            elif event.key == pygame.K_BACKSPACE:
                self.chat_input = self.chat_input[:-1]
            elif event.unicode and event.unicode.isprintable() and len(self.chat_input) < 80:
                self.chat_input += event.unicode
            return
        if event.key in (pygame.K_RETURN, pygame.K_TAB):
            self.chat_focus = True
        elif event.unicode and event.unicode in "0123456":
            self.human_move(int(event.unicode))
        elif event.key == pygame.K_u:
            self.undo()
        elif event.key == pygame.K_n:
            self.new_game()
        elif event.key == pygame.K_h:
            self.toggle_heatmap()
        elif event.key == pygame.K_t:
            self.toggle_thoughts()
        elif event.key == pygame.K_r:
            self.start_replay()
        elif event.key in (pygame.K_PLUS, pygame.K_KP_PLUS, pygame.K_EQUALS):
            self.faster()
        elif event.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
            self.slower()
        elif self.replay is not None and event.key == pygame.K_LEFT:
            self.replay_index = max(0, self.replay_index - 1)
        elif self.replay is not None and event.key == pygame.K_RIGHT:
            self.replay_index = min(len(self.replay), self.replay_index + 1)
        elif event.key == pygame.K_ESCAPE:
            self.running = False

    def text(self, font: str, value: str, color, position, center: bool = False) -> pygame.Rect:
        surface = self.fonts[font].render(value, True, color)
        rect = surface.get_rect()
        if center:
            rect.center = position
        else:
            rect.topleft = position
        self.screen.blit(surface, rect)
        return rect

    def displayed_board(self) -> BitBoard:
        if self.replay is not None:
            return BitBoard.from_moves(self.replay[: self.replay_index])
        return self.game.board

    def draw_piece(self, center: tuple[int, int], player: int, radius: int) -> None:
        light, dark = theme.PLAYER_COLORS[player]
        pygame.draw.circle(self.screen, dark, center, radius)
        pygame.draw.circle(self.screen, light, (center[0] - 2, center[1] - 3), radius - 5)
        pygame.draw.circle(
            self.screen,
            theme.blend(light, (255, 255, 255), 0.45),
            (center[0] - radius // 3, center[1] - radius // 3),
            radius // 5,
        )

    def board_surface(self) -> pygame.Surface:
        cached = getattr(self, "_board_surface", None)
        if cached is not None:
            return cached
        cell = theme.CELL
        surface = pygame.Surface((COLUMNS * cell + 16, ROWS * cell + 16), pygame.SRCALPHA)
        pygame.draw.rect(surface, (*theme.BOARD, 255), surface.get_rect(), border_radius=22)
        for r in range(ROWS):
            for c in range(COLUMNS):
                center = (8 + c * cell + cell // 2, 8 + r * cell + cell // 2)
                pygame.draw.circle(surface, (0, 0, 0, 0), center, cell // 2 - 7)
        self._board_surface = surface
        return surface

    def draw_board(self) -> None:
        board = self.displayed_board()
        grid = board.to_grid()
        cell = theme.CELL
        x0, y0 = theme.BOARD_X, theme.BOARD_Y
        width, height = COLUMNS * cell, ROWS * cell
        pygame.draw.rect(
            self.screen,
            theme.BOARD_SHADOW,
            (x0 - 4, y0 + 6, width + 16, height + 16),
            border_radius=22,
        )
        if self.falling is not None:
            fx = x0 + self.falling.column * cell + cell // 2
            fy = int(y0 + self.falling.y + cell // 2)
            self.draw_piece((fx, fy), self.falling.player, cell // 2 - 8)
        surface = self.board_surface()
        winners = set()
        winner = board.winner()
        if winner is not None:
            winners = set(winning_cells(grid, winner))
        for r in range(ROWS):
            for c in range(COLUMNS):
                center = (x0 + c * cell + cell // 2, y0 + r * cell + cell // 2)
                value = grid[r][c]
                if value:
                    self.draw_piece(center, value, cell // 2 - 8)
                    if (r, c) in winners:
                        pygame.draw.circle(self.screen, theme.HIGHLIGHT, center, cell // 2 - 9, 4)
                else:
                    color = theme.HOLE
                    if self.heat is not None and self.config.show_heatmap and self.replay is None:
                        color = theme.blend(theme.HOLE, theme.ACCENT, float(self.heat[r][c]))
                    pygame.draw.circle(self.screen, color, center, cell // 2 - 8)
        self.screen.blit(surface, (x0 - 8, y0 - 8))
        if self.heat is not None and self.config.show_heatmap and self.replay is None:
            for r in range(ROWS):
                for c in range(COLUMNS):
                    strength = float(self.heat[r][c])
                    if grid[r][c] and strength > 0.05:
                        center = (x0 + c * cell + cell // 2, y0 + r * cell + cell // 2)
                        radius = int(6 + strength * 14)
                        pygame.draw.circle(self.screen, theme.ACCENT, center, radius, 3)
        if board.moves and self.replay is None and self.falling is None:
            column = board.moves[-1]
            row = next(r for r in range(ROWS) if grid[r][column])
            center = (x0 + column * cell + cell // 2, y0 + row * cell + cell // 2)
            pygame.draw.circle(self.screen, theme.TEXT, center, 6)
        seat = self.seats[self.game.player_to_move]
        if (
            self.hover_column is not None
            and seat.is_human
            and self.falling is None
            and not self.game.is_over()
            and self.replay is None
        ):
            center = (x0 + self.hover_column * cell + cell // 2, y0 - 36)
            self.draw_piece(center, self.game.player_to_move, cell // 2 - 12)
        if self.hint:
            column = self.hint[0]
            rect = pygame.Rect(x0 + column * cell + 4, y0 - 4, cell - 8, height + 8)
            pygame.draw.rect(self.screen, theme.HIGHLIGHT, rect, 3, border_radius=12)

    def draw_thoughts(self) -> None:
        if not self.config.show_thoughts or not self.thoughts or self.replay is not None:
            return
        cell = theme.CELL
        best = max(self.thoughts.values())
        y = theme.BOARD_Y + ROWS * theme.CELL + 22
        self.text(
            "small",
            f"thoughts of player {self.thought_player}",
            theme.MUTED,
            (theme.BOARD_X, y + 26),
        )
        for column in range(COLUMNS):
            x = theme.BOARD_X + column * cell + cell // 2
            if column not in self.thoughts:
                self.text("small", "--", theme.MUTED, (x, y + 10), center=True)
                continue
            value = self.thoughts[column]
            color = theme.value_color(value)
            rect = pygame.Rect(0, 0, cell - 14, 26)
            rect.center = (x, y + 10)
            pygame.draw.rect(self.screen, theme.PANEL, rect, border_radius=8)
            if value >= best - 1e-9:
                pygame.draw.rect(self.screen, theme.HIGHLIGHT, rect, 2, border_radius=8)
            self.text("small", f"{value:+.2f}", color, rect.center, center=True)

    def draw_eval_bar(self) -> None:
        x, y, width, height = 22, theme.BOARD_Y, 26, ROWS * theme.CELL
        pygame.draw.rect(self.screen, theme.PLAYER_TWO_DARK, (x, y, width, height), border_radius=8)
        share = self.eval_one
        filled = int(height * share)
        pygame.draw.rect(
            self.screen, theme.PLAYER_ONE, (x, y + height - filled, width, filled), border_radius=8
        )
        pygame.draw.line(
            self.screen, theme.TEXT, (x - 3, y + height // 2), (x + width + 2, y + height // 2)
        )
        advantage = (share - 0.5) * 2
        self.text(
            "small", f"{advantage:+.1f}", theme.TEXT, (x + width // 2, y + height + 16), center=True
        )

    def draw_header(self) -> None:
        self.text("title", "Connect Four AI", theme.TEXT, (22, 14))
        players = f"{self.seats[1].label}  vs  {self.seats[2].label}"
        self.text("text", players, theme.MUTED, (24, 54))
        status = ""
        if self.replay is not None:
            status = f"replay {self.replay_index}/{len(self.replay)}  (left/right arrows)"
        elif self.game.is_over():
            status = result_text(self.game.result(), self.seats[1].label, self.seats[2].label)
        else:
            player = self.game.player_to_move
            who = self.seats[player].label
            thinking = " is thinking..." if self.worker.busy("move") else " to move"
            status = f"Player {player} ({who}){thinking}"
        self.text(
            "big", status, theme.TEXT, (theme.BOARD_X, theme.BOARD_Y + ROWS * theme.CELL + 76)
        )

    def draw_buttons(self) -> None:
        mouse = pygame.mouse.get_pos()
        for button in self.buttons:
            active = button.toggled() if button.toggled else False
            color = theme.BUTTON_ACTIVE if active else theme.BUTTON
            if button.rect.collidepoint(mouse):
                color = theme.BUTTON_HOVER
            pygame.draw.rect(self.screen, color, button.rect, border_radius=10)
            self.text("small", button.label, theme.TEXT, button.rect.center, center=True)

    def panel(self, rect: pygame.Rect, title: str) -> None:
        pygame.draw.rect(self.screen, theme.PANEL, rect, border_radius=14)
        pygame.draw.rect(self.screen, theme.PANEL_BORDER, rect, 2, border_radius=14)
        self.text("text", title, theme.TEXT, (rect.x + 12, rect.y + 8))

    def draw_info(self) -> None:
        rect = pygame.Rect(theme.PANEL_X + 16, 204, 250, 156)
        self.panel(rect, "Game")
        lines = [
            f"mode: {self.mode}",
            f"opponent: {self.opponent_kind}",
            f"level: {self.level}",
            f"speed: {self.speed}x",
            f"chat: {self.chat.mode} / {self.chat.language}",
        ]
        for index, line in enumerate(lines):
            self.text("small", line, theme.MUTED, (rect.x + 14, rect.y + 38 + index * 22))
        stats = pygame.Rect(theme.PANEL_X + 276, 204, 248, 156)
        self.panel(stats, "Stats")
        p = self.profile
        rows = [
            f"games {p.games}   wins {p.wins}",
            f"losses {p.losses}   draws {p.draws}",
            f"streak {p.streak}   best {p.best_streak}",
            f"achievements {len(p.unlocked)}/12",
        ]
        for index, line in enumerate(rows):
            self.text("small", line, theme.MUTED, (stats.x + 14, stats.y + 38 + index * 24))

    def draw_neurons(self, rect: pygame.Rect) -> None:
        self.panel(rect, "Neurons")
        if not self.activations:
            self.text(
                "small",
                "no network activations for this agent",
                theme.MUTED,
                (rect.x + 14, rect.y + 40),
            )
            return
        x = rect.x + 14
        y = rect.y + 38
        for layer in self.activations[:3]:
            self.text("small", layer.name, theme.MUTED, (x, y))
            y += 18
            if layer.is_spatial:
                energy = layer.values.reshape(layer.values.shape[0], -1).mean(axis=1)
                channels = list(np.argsort(-energy)[:8])
                size = 7
                for index, channel in enumerate(channels):
                    grid = normalize(layer.values[channel])
                    ox = x + index * (COLUMNS * size + 6)
                    for r in range(ROWS):
                        for c in range(COLUMNS):
                            color = theme.blend(theme.HOLE, theme.PLAYER_ONE, float(grid[r, c]))
                            pygame.draw.rect(
                                self.screen,
                                color,
                                (ox + c * size, y + r * size, size - 1, size - 1),
                            )
                y += ROWS * size + 10
            else:
                values = normalize(layer.values)
                count = min(len(values), 96)
                bar_width = max(2, (rect.width - 30) // count)
                for index in range(count):
                    h = int(values[index] * 30)
                    pygame.draw.rect(
                        self.screen,
                        theme.PLAYER_TWO,
                        (x + index * bar_width, y + 30 - h, bar_width - 1, h),
                    )
                y += 40

    def chat_box_rect(self) -> pygame.Rect:
        return pygame.Rect(theme.PANEL_X + 28, theme.HEIGHT - 62, 498, 34)

    def draw_chat(self, rect: pygame.Rect) -> None:
        self.panel(rect, "Chat  (click the box or press Enter to type)")
        y = rect.bottom - 82
        for speaker, message in reversed(self.messages):
            color = {
                "ai": theme.PLAYER_ONE,
                "you": theme.PLAYER_TWO,
                "system": theme.HIGHLIGHT,
            }.get(speaker, theme.TEXT)
            words = message.split()
            lines = []
            current = f"{speaker}: "
            for word in words:
                if self.fonts["small"].size(current + word)[0] > rect.width - 30:
                    lines.append(current)
                    current = "   "
                current += word + " "
            lines.append(current)
            for line in reversed(lines):
                if y < rect.y + 36:
                    break
                self.text("small", line, color, (rect.x + 14, y))
                y -= 19
            if y < rect.y + 36:
                break
        box = self.chat_box_rect()
        pygame.draw.rect(self.screen, theme.HOLE, box, border_radius=10)
        border = theme.ACCENT if self.chat_focus else theme.PANEL_BORDER
        pygame.draw.rect(self.screen, border, box, 2, border_radius=10)
        cursor = "|" if self.chat_focus and int(time.perf_counter() * 2) % 2 == 0 else ""
        self.text("small", self.chat_input + cursor, theme.TEXT, (box.x + 10, box.y + 8))

    def draw_toasts(self) -> None:
        for index, toast in enumerate(self.toasts[-3:]):
            rect = pygame.Rect(0, 0, 420, 58)
            rect.center = (theme.WIDTH // 2 - 120, 40 + index * 66)
            pygame.draw.rect(self.screen, theme.PANEL, rect, border_radius=14)
            pygame.draw.rect(self.screen, theme.HIGHLIGHT, rect, 2, border_radius=14)
            self.text("text", toast.title, theme.HIGHLIGHT, (rect.x + 14, rect.y + 6))
            self.text("small", toast.text, theme.TEXT, (rect.x + 14, rect.y + 32))

    def draw(self) -> None:
        self.screen.blit(self.background, (0, 0))
        self.draw_header()
        self.draw_eval_bar()
        self.draw_thoughts()
        self.draw_board()
        self.draw_buttons()
        self.draw_info()
        if self.config.show_neurons:
            self.draw_neurons(pygame.Rect(theme.PANEL_X + 16, 370, 508, 190))
            self.draw_chat(pygame.Rect(theme.PANEL_X + 16, 570, 508, theme.HEIGHT - 580))
        else:
            self.draw_chat(pygame.Rect(theme.PANEL_X + 16, 370, 508, theme.HEIGHT - 380))
        self.draw_toasts()

    def step(self, events: list[pygame.event.Event] | None = None) -> None:
        for event in events if events is not None else pygame.event.get():
            self.handle_event(event)
        self.update()
        self.draw()

    def run(self) -> None:
        while self.running:
            self.step()
            pygame.display.flip()
            self.clock.tick(60)
        self.profile.save(self.config.profile_path)
        pygame.quit()

    def capture(self) -> np.ndarray:
        return np.transpose(pygame.surfarray.array3d(self.screen), (1, 0, 2)).copy()


def record_gif(config: GuiConfig, output: Path, frames: int = 240, every: int = 3) -> Path:
    from PIL import Image

    app = App(config, headless=True)
    images = []
    for tick in range(frames * every):
        app.step([])
        if tick % every == 0:
            image = Image.fromarray(app.capture()).resize((theme.WIDTH // 2, theme.HEIGHT // 2))
            images.append(image)
        time.sleep(1 / 60)
    output.parent.mkdir(parents=True, exist_ok=True)
    images[0].save(
        output, save_all=True, append_images=images[1:], duration=50, loop=0, optimize=True
    )
    pygame.quit()
    return output


def run_gui(config: GuiConfig) -> None:
    App(config).run()
