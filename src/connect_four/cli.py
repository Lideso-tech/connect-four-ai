from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

from connect_four.agents.registry import AGENT_NAMES, LEVELS, create_agent

Handler = Callable[[argparse.Namespace], int]
TRAIN_TARGETS = (
    "labels",
    "numpy-mlp",
    "numpy-dqn",
    "torch-mlp",
    "torch-cnn",
    "torch-dqn",
    "alphazero",
    "compare",
    "human",
    "corpus",
    "chat-intent",
    "chat-rnn",
    "chat-transformer",
)
CHAT_MODES = ["template", "intent", "rnn", "transformer"]


def enable_ansi() -> None:
    if sys.platform != "win32":
        return
    try:
        import ctypes

        kernel32 = ctypes.windll.kernel32
        handle = kernel32.GetStdHandle(-11)
        mode = ctypes.c_uint32()
        if kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
            kernel32.SetConsoleMode(handle, mode.value | 0x0004)
    except (AttributeError, OSError):
        return


def parse_agent_spec(spec: str, default_level: str, seed: int | None = None):
    name, _, level = spec.partition(":")
    agent = create_agent(name, level or default_level, seed=seed)
    agent.name = spec
    return agent


def make_seat(kind: str, level: str, label: str, seed: int | None, model: Path | None):
    from connect_four.terminal import HUMAN, Seat

    if kind == HUMAN:
        return Seat(label)
    agent = create_agent(kind, level, seed=seed, model_path=model)
    return Seat(f"{kind} ({level})", agent)


def build_chat(args: argparse.Namespace):
    if getattr(args, "no_chat", False):
        return None
    from connect_four.chat.bot import ChatBot

    return ChatBot.create(language=args.language, mode=args.chat_mode, seed=args.seed)


def cmd_play(args: argparse.Namespace) -> int:
    from connect_four.explain.evalbar import PositionEvaluator
    from connect_four.terminal import TerminalOptions, play_game

    enable_ansi()
    level_one = args.level_p1 or args.level
    level_two = args.level_p2 or args.level
    seat_one = make_seat(args.p1, level_one, "Player 1", args.seed, args.model_p1)
    seat_two = make_seat(args.p2, level_two, "Player 2", args.seed, args.model_p2)
    options = TerminalOptions(
        show_thoughts=args.thoughts,
        delay=args.delay,
        color=not args.no_color,
        save_human_games=not args.no_save,
        chat=build_chat(args),
        evaluator=PositionEvaluator(depth=4),
    )
    for _ in range(args.games):
        play_game(seat_one, seat_two, options)
    return 0


def cmd_watch(args: argparse.Namespace) -> int:
    args.p1 = args.p1 or "minimax"
    args.p2 = args.p2 or "aggressive"
    args.no_save = True
    args.no_chat = True
    args.thoughts = not args.no_thoughts
    return cmd_play(args)


def cmd_gui(args: argparse.Namespace) -> int:
    from connect_four.gui.app import GuiConfig, record_gif, run_gui

    config = GuiConfig(
        p1=args.p1,
        p2=args.p2,
        level_p1=args.level_p1 or args.level,
        level_p2=args.level_p2 or args.level,
        language=args.language,
        chat_mode=args.chat_mode,
        speed=args.speed,
        seed=args.seed,
        show_heatmap=args.heatmap,
        show_neurons=args.neurons,
    )
    if args.record:
        print(f"saved {record_gif(config, args.record, frames=args.frames)}")
        return 0
    run_gui(config)
    return 0


def cmd_chat(args: argparse.Namespace) -> int:
    from connect_four.chat.bot import ChatBot

    bot = ChatBot.create(language=args.language, mode=args.chat_mode, seed=args.seed)
    print(f"AI: {bot.greeting()}")
    while True:
        try:
            message = input("you: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if message.lower() in ("quit", "exit", "q"):
            return 0
        if message:
            reply = bot.reply(message)
            print(f"AI [{bot.last_intent}]: {reply}")


def cmd_solve(args: argparse.Namespace) -> int:
    from connect_four.agents.solver import Solver, SolverTimeout
    from connect_four.bitboard import BitBoard
    from connect_four.terminal import render

    board = BitBoard.from_string(args.moves)
    print(render(board, color=False))
    if board.is_terminal():
        print("position is already finished")
        return 1
    solver = Solver(time_limit=args.time_limit)
    try:
        scores = solver.analyze(board)
    except SolverTimeout:
        print(f"not solved within {args.time_limit}s ({solver.nodes} nodes)")
        return 2
    for column, score in sorted(scores.items()):
        verdict = "win" if score > 0 else "loss" if score < 0 else "draw"
        print(f"column {column}: score {score:+d} ({verdict})")
    best = max(scores.values())
    print(f"best: {[c for c, s in scores.items() if s == best]}  nodes: {solver.nodes}")
    return 0


def cmd_benchmark(args: argparse.Namespace) -> int:
    from connect_four.evaluation.benchmarks import run_benchmark

    run_benchmark(args.target, games=args.games, agent=args.agent, level=args.level)
    return 0


def cmd_explain(args: argparse.Namespace) -> int:
    from connect_four.bitboard import BitBoard
    from connect_four.explain.activations import agent_activations, strongest_channels
    from connect_four.explain.evalbar import PositionEvaluator, player_one_share
    from connect_four.explain.saliency import agent_evaluator, heatmap_text, occlusion_saliency
    from connect_four.explain.thoughts import column_thoughts, describe_thoughts
    from connect_four.terminal import eval_bar, render

    enable_ansi()
    board = BitBoard.from_string(args.moves)
    agent = create_agent(args.agent, args.level, seed=args.seed)
    print(render(board, color=not args.no_color))
    if board.is_terminal():
        print("position is already finished")
        return 1
    evaluation = PositionEvaluator(depth=6).evaluate(board)
    share = player_one_share(board, evaluation.value)
    print(f"eval bar (player 1 share {share:.0%}): {eval_bar(share * 2 - 1)}")
    thoughts = column_thoughts(agent, board)
    print(f"{agent.name} thinks: {describe_thoughts(thoughts)}")
    print(f"{agent.name} plays column {agent.select_move(board.copy())}")
    print("saliency (which cells matter most):")
    print(heatmap_text(occlusion_saliency(board, agent_evaluator(agent))))
    for layer in agent_activations(agent, board):
        channels = strongest_channels(layer)
        print(f"layer {layer.name}: shape {layer.values.shape}, strongest channels {channels}")
    return 0


def train_config_value(args: argparse.Namespace, name: str, small: int, full: int) -> int:
    value = getattr(args, name, None)
    if value is not None:
        return value
    return full if args.full else small


def cmd_train(args: argparse.Namespace) -> int:
    target = args.target
    if target == "labels":
        from connect_four.training.labels import build_labels, save_labels

        count = train_config_value(args, "count", 3000, 30000)
        save_labels(build_labels(count, seed=args.seed or 0, progress=True))
    elif target == "numpy-mlp":
        from connect_four.training.supervised_numpy import SupervisedConfig, train_numpy_mlp

        epochs = train_config_value(args, "epochs", 30, 120)
        print(train_numpy_mlp(SupervisedConfig(epochs=epochs, seed=args.seed or 0)))
    elif target == "numpy-dqn":
        from connect_four.training.dqn import DQNConfig, train_numpy_dqn

        episodes = train_config_value(args, "episodes", 3000, 30000)
        print(train_numpy_dqn(DQNConfig(episodes=episodes, seed=args.seed or 0)))
    elif target in ("torch-mlp", "torch-cnn"):
        from connect_four.training.supervised_torch import TorchSupervisedConfig, train_torch_net

        epochs = train_config_value(args, "epochs", 30, 120)
        config = TorchSupervisedConfig(
            architecture=target.split("-")[1], epochs=epochs, seed=args.seed or 0
        )
        print(train_torch_net(config))
    elif target == "torch-dqn":
        from connect_four.training.dqn import DQNConfig
        from connect_four.training.dqn_torch import train_torch_dqn

        episodes = train_config_value(args, "episodes", 3000, 30000)
        print(train_torch_dqn(DQNConfig(episodes=episodes, seed=args.seed or 0)))
    elif target == "alphazero":
        from connect_four.training.alphazero import AlphaZeroConfig, train_alphazero

        config = AlphaZeroConfig(
            generations=train_config_value(args, "generations", 6, 80),
            games_per_generation=train_config_value(args, "games", 30, 200),
            simulations=100 if args.full else 50,
            seed=args.seed or 0,
        )
        train_alphazero(config, resume=args.resume)
    elif target == "compare":
        from connect_four.training.supervised_torch import compare_mlp_cnn

        for row in compare_mlp_cnn(epochs=train_config_value(args, "epochs", 30, 120)):
            print(row)
    elif target == "human":
        from connect_four.training.human_finetune import learn_from_human_games

        report = learn_from_human_games(
            epochs=train_config_value(args, "epochs", 4, 20), use_filter=not args.no_filter
        )
        print(
            f"human games found {report.games_found}, kept {report.games_kept}, "
            f"samples {report.samples}, saved to {report.output}"
        )
    elif target == "corpus":
        from connect_four.chat.corpus import write_corpus

        for language in languages(args):
            print(f"wrote {write_corpus(language)}")
    elif target == "chat-intent":
        from connect_four.chat.intents import train_intent_classifier

        for language in languages(args):
            accuracy = train_intent_classifier(language, epochs=args.epochs or 60)
            print(f"{language}: validation accuracy {accuracy:.1%}")
    elif target in ("chat-rnn", "chat-transformer"):
        train_chat_generator(args, target)
    return 0


def languages(args: argparse.Namespace) -> list[str]:
    return ["de", "en"] if args.language == "both" else [args.language]


def train_chat_generator(args: argparse.Namespace, target: str) -> None:
    from connect_four.chat.data import corpus_path, model_path

    for language in languages(args):
        text = corpus_path(language).read_text(encoding="utf-8")
        if target == "chat-rnn":
            from connect_four.chat.char_rnn import train_char_rnn

            steps = train_config_value(args, "steps", 4000, 40000)
            train_char_rnn(text, model_path("char_rnn", language), steps=steps)
        else:
            from connect_four.chat.transformer import train_transformer

            steps = train_config_value(args, "steps", 1500, 15000)
            train_transformer(text, model_path("transformer", language), steps=steps)


def cmd_experiment(args: argparse.Namespace) -> int:
    from connect_four.training.experiments import run_experiment

    for config in args.configs:
        print(f"results in {run_experiment(config)}")
    return 0


def cmd_poisoning(args: argparse.Namespace) -> int:
    from connect_four.training.poisoning import run_poisoning_experiment

    for condition in run_poisoning_experiment(eval_games=args.games, seed=args.seed or 0):
        print(condition)
    return 0


def cmd_tournament(args: argparse.Namespace) -> int:
    from connect_four.evaluation.arena import all_openings
    from connect_four.evaluation.elo import EloTable
    from connect_four.evaluation.tournament import run_tournament

    agents = [parse_agent_spec(s, args.level, args.seed) for s in args.agents.split(",")]
    elo = EloTable.load() if args.update_elo else EloTable()
    openings = all_openings(args.opening_depth) if args.opening_depth else None
    result = run_tournament(agents, args.games, openings, elo, verbose=args.verbose)
    print(result.table())
    if args.save:
        result.save(args.save)
        print(f"saved results to {args.save}")
    if args.update_elo:
        elo.save()
    return 0


def cmd_elo(args: argparse.Namespace) -> int:
    from connect_four.evaluation.elo import EloTable

    table = EloTable.load()
    if not table.ratings:
        print("no ratings yet, run: connect-four tournament --update-elo")
        return 1
    print(table.format())
    if args.plot:
        from connect_four.evaluation.plots import plot_bar

        rows = table.leaderboard()
        names = [name for name, _, _ in rows]
        ratings = [rating for _, rating, _ in rows]
        print(f"saved {plot_bar(names, ratings, args.plot, 'Elo ratings', 'Elo')}")
    return 0


def cmd_openings(args: argparse.Namespace) -> int:
    from connect_four.evaluation.openings import analyze_openings, format_openings, plot_openings
    from connect_four.game import GameRecord
    from connect_four.training.human_games import load_human_games

    if args.games_file:
        data = json.loads(args.games_file.read_text(encoding="utf-8"))
        records = [GameRecord.from_dict(d) for d in data]
    else:
        records = load_human_games()
    if not records:
        print("no games found")
        return 1
    stats = analyze_openings(records, args.depth)
    print(format_openings(stats))
    if args.plot:
        plot_openings(stats, args.plot)
        print(f"saved {args.plot}")
    return 0


def cmd_lineage(args: argparse.Namespace) -> int:
    from connect_four.evaluation.lineage import format_lineage
    from connect_four.paths import MODELS_DIR

    path = MODELS_DIR / "alphazero" / "lineage.json"
    lineage = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    if not lineage:
        print("no AlphaZero lineage yet, run: connect-four train alphazero")
        return 1
    print(format_lineage(lineage))
    if args.plot:
        from connect_four.evaluation.lineage import plot_lineage

        print(f"saved {plot_lineage(lineage, args.plot)}")
    return 0


def cmd_timelapse(args: argparse.Namespace) -> int:
    from connect_four.agents.alphazero import LINEAGE_DIR, AlphaZeroAgent, read_lineage
    from connect_four.agents.neural import NeuralLevel
    from connect_four.evaluation.timelapse import build_timelapse

    lineage = [e for e in read_lineage() if (LINEAGE_DIR / e["file"]).exists()]
    if len(lineage) < 2:
        print("need at least two AlphaZero generations")
        return 1
    level = NeuralLevel(temperature=0.0, tactics=False, simulations=args.simulations)
    count = len(lineage)
    picks = sorted({0, count // 4, count // 2, 3 * count // 4, count - 1})
    last = AlphaZeroAgent.from_file(LINEAGE_DIR / lineage[-1]["file"], level, 0, "latest")
    matchups = []
    for index in picks[:-1]:
        entry = lineage[index]
        early = AlphaZeroAgent.from_file(LINEAGE_DIR / entry["file"], level, index, "early")
        matchups.append(
            (f"gen {entry['generation']} vs gen {lineage[-1]['generation']}", early, last)
        )
    print(f"saved {build_timelapse(matchups, args.output)}")
    return 0


def cmd_plots(args: argparse.Namespace) -> int:
    from connect_four.evaluation.plots import plot_training
    from connect_four.paths import DOCS_IMAGES_DIR, RUNS_DIR

    output = args.output or DOCS_IMAGES_DIR
    for metrics in sorted(RUNS_DIR.glob("*/metrics.csv")):
        name = metrics.parent.name
        print(f"saved {plot_training(metrics, output / f'training_{name}.png', name)}")
    return 0


def cmd_export_onnx(args: argparse.Namespace) -> int:
    from connect_four.export_onnx import export_all, verify_onnx

    for path in export_all():
        name = path.stem
        print(f"exported {path} (max difference vs torch {verify_onnx(path, name):.2e})")
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    from connect_four.net.server import ServerSettings, run_server

    settings = ServerSettings(host=args.host, port=args.port, mode=args.mode)
    if args.mode == "selfplay":
        from connect_four.net.distributed import DistributedSettings, run_selfplay_server

        distributed = DistributedSettings(
            games_per_update=args.games_per_update,
            simulations=args.simulations,
            initial_model=args.model,
        )
        run_selfplay_server(settings, distributed)
        return 0
    house = create_agent(args.house_agent, args.level) if args.mode == "arena" else None
    run_server(settings, house)
    return 0


def cmd_connect(args: argparse.Namespace) -> int:
    from connect_four.net.client import play_lan_human

    enable_ansi()
    asyncio.run(play_lan_human(args.host, args.port, args.name))
    return 0


def cmd_bot(args: argparse.Namespace) -> int:
    from connect_four.net.client import play_bot_games

    agent = create_agent(args.agent, args.level, seed=args.seed)
    asyncio.run(play_bot_games(args.host, args.port, agent, args.name, args.games))
    return 0


def cmd_worker(args: argparse.Namespace) -> int:
    from connect_four.net.distributed import run_worker

    asyncio.run(run_worker(args.host, args.port, args.name, args.games, args.seed or 0))
    return 0


def cmd_dashboard(args: argparse.Namespace) -> int:
    import uvicorn

    from connect_four.web_api.dashboard import create_dashboard_app

    print(f"dashboard on http://{args.host}:{args.port}")
    uvicorn.run(create_dashboard_app(), host=args.host, port=args.port, log_level="warning")
    return 0


def cmd_leaderboard(args: argparse.Namespace) -> int:
    import uvicorn

    from connect_four.web_api.leaderboard import DEFAULT_DATABASE, create_app

    origins = args.origins.split(",") if args.origins else None
    app = create_app(args.database or DEFAULT_DATABASE, origins)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


def cmd_vision(args: argparse.Namespace) -> int:
    if args.demo:
        from connect_four.vision.demo import run_demo

        run_demo(create_agent(args.agent, args.level, seed=args.seed))
        return 0
    from connect_four.vision.live import calibrate, run_live

    if args.calibrate:
        calibrate(args.camera)
        return 0
    run_live(create_agent(args.agent, args.level, seed=args.seed), args.ai_player, args.camera)
    return 0


def add_play_arguments(
    parser: argparse.ArgumentParser, defaults: tuple[str | None, str | None]
) -> None:
    choices = ["human", *AGENT_NAMES]
    parser.add_argument("--p1", default=defaults[0], choices=choices)
    parser.add_argument("--p2", default=defaults[1], choices=choices)
    parser.add_argument("--level", default="hard", choices=LEVELS)
    parser.add_argument("--level-p1", choices=LEVELS)
    parser.add_argument("--level-p2", choices=LEVELS)
    parser.add_argument("--model-p1", type=Path)
    parser.add_argument("--model-p2", type=Path)
    parser.add_argument("--games", type=int, default=1)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--no-color", action="store_true")
    parser.add_argument("--language", default="de", choices=["de", "en"])
    parser.add_argument("--chat-mode", default="intent", choices=CHAT_MODES)


def add_network_arguments(parser: argparse.ArgumentParser, host: str = "127.0.0.1") -> None:
    parser.add_argument("--host", default=host)
    parser.add_argument("--port", type=int, default=4004)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="connect-four", description="Connect Four with self-built AIs."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    play = sub.add_parser("play", help="play in the terminal")
    add_play_arguments(play, ("human", "minimax"))
    play.add_argument("--thoughts", action="store_true")
    play.add_argument("--delay", type=float, default=0.0)
    play.add_argument("--no-save", action="store_true")
    play.add_argument("--no-chat", action="store_true")
    play.set_defaults(handler=cmd_play)

    watch = sub.add_parser("watch", help="watch two AIs play in the terminal")
    add_play_arguments(watch, (None, None))
    watch.add_argument("--delay", type=float, default=0.5)
    watch.add_argument("--no-thoughts", action="store_true")
    watch.set_defaults(handler=cmd_watch)

    gui = sub.add_parser("gui", help="open the pygame GUI")
    add_play_arguments(gui, ("human", "minimax"))
    gui.add_argument("--speed", type=float, default=1.0)
    gui.add_argument("--heatmap", action="store_true")
    gui.add_argument("--neurons", action="store_true")
    gui.add_argument("--record", type=Path, help="record an AI vs AI GIF instead of opening")
    gui.add_argument("--frames", type=int, default=240)
    gui.set_defaults(handler=cmd_gui)

    chat = sub.add_parser("chat", help="talk to the trash talk bot")
    chat.add_argument("--language", default="de", choices=["de", "en"])
    chat.add_argument("--chat-mode", default="intent", choices=CHAT_MODES)
    chat.add_argument("--seed", type=int)
    chat.set_defaults(handler=cmd_chat)

    solve = sub.add_parser("solve", help="solve a position given as a move string like 3342")
    solve.add_argument("moves", nargs="?", default="")
    solve.add_argument("--time-limit", type=float, default=30.0)
    solve.set_defaults(handler=cmd_solve)

    explain = sub.add_parser("explain", help="show what an AI thinks about a position")
    explain.add_argument("moves", nargs="?", default="")
    explain.add_argument("--agent", default="torch_cnn")
    explain.add_argument("--level", default="hard", choices=LEVELS)
    explain.add_argument("--seed", type=int)
    explain.add_argument("--no-color", action="store_true")
    explain.set_defaults(handler=cmd_explain)

    bench = sub.add_parser("benchmark", help="speed and accuracy benchmarks")
    bench.add_argument("target", choices=["boards", "solver", "accuracy"])
    bench.add_argument("--games", type=int, default=200)
    bench.add_argument("--agent", default="minimax")
    bench.add_argument("--level", default="hard", choices=LEVELS)
    bench.set_defaults(handler=cmd_benchmark)

    train = sub.add_parser("train", help="train an AI (small default settings)")
    train.add_argument("target", choices=TRAIN_TARGETS)
    train.add_argument("--full", action="store_true", help="full-length training settings")
    train.add_argument("--epochs", type=int)
    train.add_argument("--episodes", type=int)
    train.add_argument("--generations", type=int)
    train.add_argument("--games", type=int)
    train.add_argument("--steps", type=int)
    train.add_argument("--count", type=int)
    train.add_argument("--seed", type=int)
    train.add_argument("--resume", action="store_true")
    train.add_argument("--no-filter", action="store_true")
    train.add_argument("--language", default="both", choices=["de", "en", "both"])
    train.set_defaults(handler=cmd_train)

    experiment = sub.add_parser("experiment", help="run hyperparameter experiments")
    experiment.add_argument("configs", nargs="+", type=Path)
    experiment.set_defaults(handler=cmd_experiment)

    poisoning = sub.add_parser("poisoning", help="data poisoning experiment and defense")
    poisoning.add_argument("--games", type=int, default=14)
    poisoning.add_argument("--seed", type=int)
    poisoning.set_defaults(handler=cmd_poisoning)

    tournament = sub.add_parser("tournament", help="round robin tournament")
    tournament.add_argument(
        "--agents", default="random,minimax:easy,minimax:medium,minimax:hard,numpy_mlp,torch_cnn"
    )
    tournament.add_argument("--games", type=int, default=4)
    tournament.add_argument("--level", default="hard", choices=LEVELS)
    tournament.add_argument("--opening-depth", type=int, default=1)
    tournament.add_argument("--save", type=Path)
    tournament.add_argument("--update-elo", action="store_true")
    tournament.add_argument("--seed", type=int)
    tournament.add_argument("--verbose", action="store_true")
    tournament.set_defaults(handler=cmd_tournament)

    elo = sub.add_parser("elo", help="show saved Elo ratings")
    elo.add_argument("--plot", type=Path)
    elo.set_defaults(handler=cmd_elo)

    openings = sub.add_parser("openings", help="opening statistics")
    openings.add_argument("--games-file", type=Path)
    openings.add_argument("--depth", type=int, default=2)
    openings.add_argument("--plot", type=Path)
    openings.set_defaults(handler=cmd_openings)

    lineage = sub.add_parser("lineage", help="AlphaZero family tree")
    lineage.add_argument("--plot", type=Path)
    lineage.set_defaults(handler=cmd_lineage)

    timelapse = sub.add_parser("timelapse", help="GIF of early vs late AlphaZero generations")
    timelapse.add_argument("--output", type=Path, default=Path("docs/images/timelapse.gif"))
    timelapse.add_argument("--simulations", type=int, default=48)
    timelapse.set_defaults(handler=cmd_timelapse)

    plots = sub.add_parser("plots", help="training graphs for every run")
    plots.add_argument("--output", type=Path)
    plots.set_defaults(handler=cmd_plots)

    export = sub.add_parser("export-onnx", help="export torch models for the web app")
    export.set_defaults(handler=cmd_export_onnx)

    serve = sub.add_parser("serve", help="LAN, bot arena or distributed self-play server")
    add_network_arguments(serve, host="0.0.0.0")
    serve.add_argument("--mode", default="lan", choices=["lan", "arena", "selfplay"])
    serve.add_argument("--house-agent", default="minimax")
    serve.add_argument("--level", default="medium", choices=LEVELS)
    serve.add_argument("--games-per-update", type=int, default=20)
    serve.add_argument("--simulations", type=int, default=40)
    serve.add_argument("--model", type=Path)
    serve.set_defaults(handler=cmd_serve)

    connect = sub.add_parser("connect", help="join a LAN game as a human")
    add_network_arguments(connect)
    connect.add_argument("--name", default="player")
    connect.set_defaults(handler=cmd_connect)

    bot = sub.add_parser("bot", help="connect a bot to an arena server")
    add_network_arguments(bot)
    bot.add_argument("--agent", default="minimax")
    bot.add_argument("--level", default="medium", choices=LEVELS)
    bot.add_argument("--name", default="my-bot")
    bot.add_argument("--games", type=int, default=5)
    bot.add_argument("--seed", type=int)
    bot.set_defaults(handler=cmd_bot)

    worker = sub.add_parser("worker", help="generate self-play games for a trainer")
    add_network_arguments(worker)
    worker.add_argument("--name", default="worker")
    worker.add_argument("--games", type=int, default=20)
    worker.add_argument("--seed", type=int)
    worker.set_defaults(handler=cmd_worker)

    dashboard = sub.add_parser("dashboard", help="live training dashboard in the browser")
    dashboard.add_argument("--host", default="127.0.0.1")
    dashboard.add_argument("--port", type=int, default=8050)
    dashboard.set_defaults(handler=cmd_dashboard)

    leaderboard = sub.add_parser("leaderboard", help="leaderboard backend for the web app")
    leaderboard.add_argument("--host", default="127.0.0.1")
    leaderboard.add_argument("--port", type=int, default=8000)
    leaderboard.add_argument("--database", type=Path)
    leaderboard.add_argument("--origins", default="")
    leaderboard.set_defaults(handler=cmd_leaderboard)

    vision = sub.add_parser("vision", help="play on a real board through the webcam")
    vision.add_argument("--agent", default="minimax")
    vision.add_argument("--level", default="hard", choices=LEVELS)
    vision.add_argument("--ai-player", type=int, default=2, choices=[1, 2])
    vision.add_argument("--camera", type=int, default=0)
    vision.add_argument("--calibrate", action="store_true")
    vision.add_argument("--demo", action="store_true", help="simulated board, no camera needed")
    vision.add_argument("--seed", type=int)
    vision.set_defaults(handler=cmd_vision)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    handler: Handler = args.handler
    return handler(args)


if __name__ == "__main__":
    raise SystemExit(main())
