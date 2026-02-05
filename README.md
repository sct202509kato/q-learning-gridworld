# 強化学習（Q学習）グリッドワールド可視化（Python）

| Before（50 episodes） | After（2000 episodes） |
|---|---|
| ![](before.png) | ![](after.png) |

Pythonで実装した、4×4グリッド環境における Q学習（強化学習）のサンプルです。  
学習回数による 状態価値（V値）の変化をヒートマップで可視化します。

## 概要
- 状態：グリッド上のマス
- 行動：上下左右への移動
- 学習方法：Q-learning（ε-greedy）
- 可視化：状態価値（V値）のヒートマップ

## 実行方法
```bash
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install matplotlib
python qlearn_grid_4x4_min.py
```

## 学習結果の比較

学習前（50エピソード）

学習後（2000エピソード）

学習が進むにつれて、ゴールに向かう経路全体の価値が高くなっていることが確認できます。

## 使用技術

Python

matplotlib

## 補足

職業訓練で学んだ強化学習の理解を深める目的で作成しました。
