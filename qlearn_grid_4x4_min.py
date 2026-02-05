# qlearn_grid_4x4_min.py
import random
import matplotlib.pyplot as plt


def show_heatmap(values, title="", save_as=None):
    plt.imshow(values, cmap="hot")
    plt.colorbar()
    plt.title(title)

    if save_as:
        plt.savefig(save_as, bbox_inches="tight")

    plt.show()


# 0: 通路, 1: 壁, 9: ゴール
GRID = [
    [0, 0, 0, 0],
    [0, 1, 0, 1],
    [0, 0, 0, 0],
    [1, 0, 1, 9],
]
H, W = 4, 4
START = (0, 0)

ACTIONS = [(0, 1), (1, 0), (0, -1), (-1, 0)]  # R, D, L, U


def is_wall(r, c):
    return GRID[r][c] == 1


def is_goal(r, c):
    return GRID[r][c] == 9


def step(state, action):
    r, c = state
    dr, dc = action
    nr, nc = r + dr, c + dc

    # 盤外 or 壁ならその場に留まる（軽いペナルティ）
    if not (0 <= nr < H and 0 <= nc < W) or is_wall(nr, nc):
        return (r, c), -0.2, False

    # ゴール
    if is_goal(nr, nc):
        return (nr, nc), 1.0, True

    # 通常移動（小さなコスト）
    return (nr, nc), -0.01, False


def argmax_index(values):
    m = max(values)
    # 同値最大が複数あればランダムに選ぶ（偏り防止）
    idxs = [i for i, v in enumerate(values) if v == m]
    return random.choice(idxs)


def train(episodes=2000, alpha=0.2, gamma=0.9, epsilon=0.2, max_steps=50, seed=0):
    random.seed(seed)
    Q = [[[0.0 for _ in ACTIONS] for _ in range(W)] for _ in range(H)]

    for ep in range(episodes):
        s = START
        for _ in range(max_steps):
            r, c = s

            # ε-greedy：探索 or 活用
            if random.random() < epsilon:
                a_idx = random.randrange(len(ACTIONS))
            else:
                a_idx = argmax_index(Q[r][c])

            s2, reward, done = step(s, ACTIONS[a_idx])
            r2, c2 = s2

            # Q学習の更新
            best_next = max(Q[r2][c2])
            Q[r][c][a_idx] += alpha * (reward + gamma * best_next - Q[r][c][a_idx])

            s = s2
            if done:
                break

        # 探索率を少しずつ下げる（任意：学習後半は活用寄り）
        epsilon = max(0.01, epsilon * 0.995)

    return Q


def greedy_path(Q, max_steps=50):
    s = START
    path = [s]
    for _ in range(max_steps):
        r, c = s
        a_idx = argmax_index(Q[r][c])
        s2, _, done = step(s, ACTIONS[a_idx])
        path.append(s2)
        s = s2
        if done:
            break
    return path


def print_grid_with_path(path):
    path_set = set(path)
    for r in range(H):
        row = []
        for c in range(W):
            if (r, c) == START:
                row.append("S")
            elif GRID[r][c] == 1:
                row.append("#")
            elif GRID[r][c] == 9:
                row.append("G")
            elif (r, c) in path_set:
                row.append("*")
            else:
                row.append(".")
        print(" ".join(row))


if __name__ == "__main__":
    # Before（学習少なめ）
    Q_before = train(episodes=50)
    V_before = [[max(Q_before[r][c]) for c in range(W)] for r in range(H)]
    show_heatmap(V_before, title="Before (50 episodes)", save_as="before.png")

    # After（学習十分）
    Q_after = train(episodes=2000)
    V_after = [[max(Q_after[r][c]) for c in range(W)] for r in range(H)]
    show_heatmap(V_after, title="After (2000 episodes)", save_as="after.png")
