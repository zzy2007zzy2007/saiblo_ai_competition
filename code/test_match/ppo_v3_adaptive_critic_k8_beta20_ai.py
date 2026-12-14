"""SDK entry point for the adaptive critic K8 beta=20 mirror arm."""

import os

os.environ["AZAI_ADAPTIVE_BETA_TEST"] = "20"
from ppo_v3_adaptive_critic_k8_ai import main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(main())
