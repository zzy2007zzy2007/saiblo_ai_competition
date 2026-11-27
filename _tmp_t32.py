import sys
sys.path.insert(0, r"D:\2026智能体大赛_新2_distill")
sys.path.insert(0, r"D:\2026智能体大赛_新2_distill\code")
sys.path.insert(0, r"D:\2026智能体大赛_新2_distill\Ant-Game")
from SDK.utils.constants import TowerType
for t in (31, 32, 33, 21, 22, 23):
    print(t, TowerType(t).name)
print()
from my_ai.az_intent.ppo_v3_pos import CLASS_SHORT
print("类名:", [(i, CLASS_SHORT[i]) for i in (10, 11, 12)])
