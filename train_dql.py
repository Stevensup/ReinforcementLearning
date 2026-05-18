#!/usr/bin/env python3
"""
🚀 CyberBattleSim - Entrenamiento Rápido con Refuerzo (DQL)

Este script entrena un agente Deep Q-Learning para el entorno CyberBattle.
Objetivo: entrenar hasta epsilon=0.1, luego evaluar con epsilon=0 (explotación pura).

===============================================
CONFIGURACIONES RECOMENDADAS:
===============================================

RÁPIDA (pruebas, ~5-10 min):
  python train_dql.py --train --both --episodes 30 --iterations 5000 --chain_size 6

MEDIA (balance, ~15-20 min):
  python train_dql.py --train --both --episodes 50 --iterations 5000 --chain_size 8

COMPLETA (mejor convergencia, ~30-40 min):
  python train_dql.py --train --both --episodes 80 --iterations 6000 --chain_size 10

SÓLO EVALUAR (sin entrenar):
  python train_dql.py --evaluate --episodes 10 --iterations 5000 --chain_size 10
"""

import argparse
import math
import sys
import logging
import time

import numpy as np
import torch
import gymnasium as gym

import cyberbattle._env.cyberbattle_env as cyberbattle_env
from cyberbattle.agents.baseline.agent_wrapper import (
    EnvironmentBounds,
    Verbosity,
)
import cyberbattle.agents.baseline.agent_dql as dqla
from cyberbattle.agents.baseline.learner import epsilon_greedy_search

import matplotlib.pyplot as plt


def parse_args():
    parser = argparse.ArgumentParser(description="CyberBattleSim DQL Trainer")

    parser.add_argument("--train", action="store_true", help="Entrenar el modelo")
    parser.add_argument("--evaluate", action="store_true", help="Evaluar el modelo")
    parser.add_argument("--both", action="store_true", help="Entrenar y evaluar")

    # Parámetros principales
    parser.add_argument("--episodes", type=int, default=50, help="Número de episodios")
    parser.add_argument("--iterations", type=int, default=5000, help="Iteraciones por episodio")
    parser.add_argument("--chain_size", type=int, default=8, help="Tamaño de la cadena")

    # Parámetros DQL
    parser.add_argument("--gamma", type=float, default=0.015)
    parser.add_argument("--learning_rate", type=float, default=0.01)
    parser.add_argument("--replay_memory", type=int, default=10000)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--target_update", type=int, default=10)

    # Epsilon
    parser.add_argument("--epsilon_start", type=float, default=0.90)
    parser.add_argument("--epsilon_min", type=float, default=0.10)
    parser.add_argument("--epsilon_decay", type=int, default=4000)

    parser.add_argument("--eval_epsilon", type=float, default=0.0)

    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--no_render", action="store_true")

    return parser.parse_args()


class DQLTrainer:
    def __init__(
        self,
        chain_size: int = 8,
        gamma: float = 0.015,
        learning_rate: float = 0.01,
        replay_memory: int = 10000,
        batch_size: int = 512,
        target_update: int = 10,
        epsilon_start: float = 0.90,
        epsilon_min: float = 0.10,
        epsilon_decay: int = 4000,
    ):
        self.chain_size = chain_size
        self.gamma = gamma
        self.learning_rate = learning_rate
        self.replay_memory = replay_memory
        self.batch_size = batch_size
        self.target_update = target_update
        self.epsilon_start = epsilon_start
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay

        self.env = gym.make("CyberBattleChain-v0", size=chain_size, attacker_goal=cyberbattle_env.AttackerGoal(own_atleast_percent=1.0, reward=0))

        self.ep = EnvironmentBounds.of_identifiers(maximum_total_credentials=22, maximum_node_count=22, identifiers=self.env.identifiers)

        self.learner = dqla.DeepQLearnerPolicy(ep=self.ep, gamma=gamma, replay_memory_size=replay_memory, target_update=target_update, batch_size=batch_size, learning_rate=learning_rate)

        self.training_rewards = []
        self.training_lengths = []
        self.episode_rewards = []

    def train(self, episode_count: int, iteration_count: int, render: bool = True, quiet: bool = False):
        start_time = time.time()

        print(f"\n{'=' * 60}")
        print(f"🎯 ENTRENAMIENTO DQL - Chain: {self.chain_size}")
        print(f"{'=' * 60}")
        print(f"Episodios: {episode_count} | Iteraciones: {iteration_count}")
        print(f"Epsilon: {self.epsilon_start} → {self.epsilon_min} (decay={self.epsilon_decay})")
        print(f"Gamma={self.gamma} | LR={self.learning_rate} | Batch={self.batch_size}")
        print(f"{'=' * 60}\n")

        result = epsilon_greedy_search(
            cyberbattle_gym_env=self.env,
            environment_properties=self.ep,
            learner=self.learner,
            title="DQL",
            episode_count=episode_count,
            iteration_count=iteration_count,
            epsilon=self.epsilon_start,
            epsilon_minimum=self.epsilon_min,
            epsilon_exponential_decay=self.epsilon_decay,
            render=render,
            verbosity=Verbosity.Quiet if quiet else Verbosity.Normal,
            plot_episodes_length=False,
        )

        self.training_rewards = result["all_episodes_rewards"]
        self.training_lengths = [len(ep) for ep in result["all_episodes_rewards"]]
        self.episode_rewards = [sum(ep) for ep in result["all_episodes_rewards"]]

        elapsed = time.time() - start_time
        print(f"\n⏱️  Tiempo: {elapsed / 60:.1f} min ({elapsed:.0f}s)")

        return result

    def evaluate(self, episode_count: int, iteration_count: int, epsilon: float = 0.0, render: bool = False):
        print(f"\n{'=' * 60}")
        print(f"🧪 EVALUACIÓN (epsilon={epsilon})")
        print(f"{'=' * 60}\n")

        result = epsilon_greedy_search(
            cyberbattle_gym_env=self.env,
            environment_properties=self.ep,
            learner=self.learner,
            title="Eval",
            episode_count=episode_count,
            iteration_count=iteration_count,
            epsilon=epsilon,
            epsilon_minimum=epsilon,
            render=render,
            verbosity=Verbosity.Quiet,
            plot_episodes_length=False,
        )

        return result

    def plot_results(self, eval_result=None):
        print("\n" + "=" * 60)
        print("📈 GRÁFICOS")
        print("=" * 60)

        try:
            fig, axes = plt.subplots(2, 2, figsize=(14, 10))
            fig.suptitle(f"CyberBattleSim DQL | Chain: {self.chain_size} | ε: {self.epsilon_start}→{self.epsilon_min}", fontsize=14, fontweight="bold")

            # Recompensa por episodio
            if self.episode_rewards:
                axes[0, 0].plot(self.episode_rewards, "r-", alpha=0.6, label="Recompensa")
                if len(self.episode_rewards) > 5:
                    window = min(5, len(self.episode_rewards) // 2)
                    ma = np.convolve(self.episode_rewards, np.ones(window) / window, mode="valid")
                    axes[0, 0].plot(range(window - 1, len(self.episode_rewards)), ma, "b-", lw=2, label=f"Media({window})")
                axes[0, 0].set_title("Recompensa por Episodio")
                axes[0, 0].set_xlabel("Episodio")
                axes[0, 0].set_ylabel("Recompensa")
                axes[0, 0].grid(True, alpha=0.3)
                axes[0, 0].legend()

            # Duración
            if self.training_lengths:
                axes[0, 1].plot(self.training_lengths, "g-", lw=1.5)
                axes[0, 1].axhline(y=np.mean(self.training_lengths), color="r", ls="--", label=f"Media: {np.mean(self.training_lengths):.0f}")
                axes[0, 1].set_title("Duración de Episodios")
                axes[0, 1].set_xlabel("Episodio")
                axes[0, 1].set_ylabel("Steps")
                axes[0, 1].grid(True, alpha=0.3)
                axes[0, 1].legend()

            # Epsilon decay
            if self.episode_rewards:
                epsilons = []
                for i in range(len(self.episode_rewards)):
                    steps = sum(self.training_lengths[: i + 1])
                    eps = self.epsilon_min + (self.epsilon_start - self.epsilon_min) * math.exp(-steps / self.epsilon_decay)
                    epsilons.append(eps)

                ax3 = axes[1, 0]
                ax3_twin = ax3.twinx()
                ax3.plot(epsilons, "b-", lw=2, label="ε")
                ax3.set_ylabel("Epsilon", color="b")
                ax3.tick_params(axis="y", labelcolor="b")
                ax3_twin.plot(self.episode_rewards, "r-", alpha=0.7, label="Recompensa")
                ax3_twin.set_ylabel("Recompensa", color="r")
                ax3_twin.tick_params(axis="y", labelcolor="r")
                ax3.set_title("Epsilon Decay")
                ax3.set_xlabel("Episodio")
                ax3.grid(True, alpha=0.3)
                ax3.axhline(y=0.1, color="g", ls=":", alpha=0.7)
                ax3.text(len(epsilons) * 0.7, 0.12, "ε=0.1", fontsize=9, color="g")

            # Comparación
            ax4 = axes[1, 1]
            if self.episode_rewards:
                ax4.plot(self.episode_rewards, "r-", alpha=0.5, lw=1, label="Entrenamiento")
                if eval_result:
                    er = [sum(ep) for ep in eval_result["all_episodes_rewards"]]
                    ax4.plot(range(len(self.episode_rewards), len(self.episode_rewards) + len(er)), er, "g-", lw=2, label=f"Evaluación (ε={self.epsilon_min})")
                    print(f"\n📊 EVALUACIÓN: avg={np.mean(er):.0f}, best={max(er):.0f}")
                ax4.set_title("Entrenamiento vs Evaluación")
                ax4.set_xlabel("Episodio")
                ax4.set_ylabel("Recompensa")
                ax4.grid(True, alpha=0.3)
                ax4.legend()

            plt.tight_layout()
            plt.savefig("training_results.png", dpi=150, bbox_inches="tight")
            print("\n✅ Guardado: training_results.png")
            plt.close()

        except Exception as e:
            print(f"Nota: matplotlib error: {e}")

        print("\n" + "=" * 60)
        print("📋 RESUMEN")
        print("=" * 60)
        if self.episode_rewards:
            total_steps = sum(self.training_lengths)
            final_eps = self.epsilon_min + (self.epsilon_start - self.epsilon_min) * math.exp(-total_steps / self.epsilon_decay)

            print(f"✅ Episodios: {len(self.episode_rewards)}")
            print(f"✅ Steps totales: {total_steps}")
            print(f"✅ Mejor recompensa: {max(self.episode_rewards):.0f}")
            print(f"✅ Última recompensa: {self.episode_rewards[-1]:.0f}")
            print(f"✅ Media últimos 10: {np.mean(self.episode_rewards[-10:]):.0f}")
            print(f"🎯 Epsilon final: {final_eps:.4f}")

            if final_eps <= 0.15:
                print("\n✅✓ OBJETIVO: Epsilon ≤ 0.15")


def main():
    args = parse_args()

    logging.basicConfig(stream=sys.stdout, level=logging.ERROR if args.quiet else logging.INFO, format="%(levelname)s: %(message)s")

    print(f"GPU: {torch.cuda.is_available()} | PyTorch: {torch.__version__}")

    trainer = DQLTrainer(
        chain_size=args.chain_size,
        gamma=args.gamma,
        learning_rate=args.learning_rate,
        replay_memory=args.replay_memory,
        batch_size=args.batch_size,
        target_update=args.target_update,
        epsilon_start=args.epsilon_start,
        epsilon_min=args.epsilon_min,
        epsilon_decay=args.epsilon_decay,
    )

    eval_result = None

    if args.train or args.both:
        trainer.train(args.episodes, args.iterations, render=not args.no_render, quiet=args.quiet)

    if args.evaluate or args.both:
        eval_result = trainer.evaluate(args.episodes // 3 if args.both else args.episodes, args.iterations, epsilon=args.eval_epsilon, render=False)

    trainer.plot_results(eval_result)

    print("\n" + "=" * 60)
    print("✅ ¡COMPLETADO!")
    print("=" * 60)


if __name__ == "__main__":
    main()
