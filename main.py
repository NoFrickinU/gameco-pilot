import argparse
import asyncio
import sys
import yaml
from rich.console import Console
from rich.prompt import Prompt
from core.engine import CopilotEngine
from games.super_auto_pets import SuperAutoPetsPlugin
from games.assetto_corsa import AssettoCorsaPlugin
from games.expansions import ChessPlugin, PhasmophobiaPlugin, DeadlockPlugin, ForzaPlugin

console = Console()

PLUGIN_REGISTRY = {
    "super_auto_pets": SuperAutoPetsPlugin,
    "chess": ChessPlugin,
    "phasmophobia": PhasmophobiaPlugin,
    "deadlock": DeadlockPlugin,
    "forza": ForzaPlugin,
    "assetto_corsa": AssettoCorsaPlugin,
}


def select_game_interactively() -> str:
    keys = list(PLUGIN_REGISTRY.keys())
    console.print("[bold cyan]=== Local Ollama Game Co-Pilot ===[/]")
    for idx, key in enumerate(keys, start=1):
        console.print(f"  [bold]{idx}.[/] {PLUGIN_REGISTRY[key].name} ([dim]{key}[/])")

    choice = Prompt.ask(
        "\nSelect a game number or name",
        default="1",
    ).strip().lower()

    if choice.isdigit() and 1 <= int(choice) <= len(keys):
        return keys[int(choice) - 1]
    if choice in PLUGIN_REGISTRY:
        return choice
    console.print(f"[yellow]Unknown selection '{choice}', defaulting to super_auto_pets.[/]")
    return "super_auto_pets"


def main():
    parser = argparse.ArgumentParser(description="Local Ollama Multimodal Game Co-Pilot")
    parser.add_argument(
        "--game",
        default=None,
        choices=list(PLUGIN_REGISTRY.keys()),
        help="Select which game plugin to launch (omit for interactive menu)",
    )
    parser.add_argument(
        "--backend",
        default=None,
        choices=["obs", "wgc"],
        help="Override capture backend from config.yaml ('obs' or 'wgc')",
    )
    parser.add_argument("--config", default="config.yaml", help="Path to YAML configuration")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        full_cfg = yaml.safe_load(f)

    if args.backend:
        full_cfg["capture"]["backend"] = args.backend

    game_key = args.game or select_game_interactively()
    game_cfg = full_cfg["games"][game_key]
    plugin_cls = PLUGIN_REGISTRY[game_key]
    plugin = plugin_cls(pack=game_cfg.get("pack", "turtle")) if game_key == "super_auto_pets" else plugin_cls()

    engine = CopilotEngine(plugin=plugin, game_cfg=game_cfg, global_cfg=full_cfg)
    try:
        asyncio.run(engine.run())
    except KeyboardInterrupt:
        console.print("\n[yellow]Co-Pilot stopped.[/]")
        sys.exit(0)


if __name__ == "__main__":
    main()
