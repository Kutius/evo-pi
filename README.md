# evo

用遗传算法逼近圆周率的小实验。

## What

定义一组系数，通过线性组合和三角函数映射后输出一个值，用遗传算法不断进化系数，使输出逼近 `math.pi`。

流程：初始化种群 → 计算适应度 → 选择 → 交叉 → 变异 → 迭代。

## Run

```bash
python evolving_pi.py
```

## Files

- `evolving_pi.py` — 核心逻辑（Individual、EvolvingPI、进化主循环）
- `evolution_results.json` — 运行后生成的进化记录
