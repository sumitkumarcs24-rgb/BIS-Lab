import numpy as np

print("-----1BF24CS305(Sumit_Kumar_Mahato)-----")


def grey_wolf_building(total_wolves=30, max_iterations=100, n_rooms=10,
                       min_temp=18, max_temp=28, min_fan=1, max_fan=5, seed=7):
    rng = np.random.default_rng(seed)
    occupancy = rng.integers(0, 10, n_rooms)        # simulated sensors
    current_temp = rng.uniform(20, 32, n_rooms)
    comfort_lo, comfort_hi = 22, 26

    def fitness(wolf):  # wolf shape: (n_rooms, 2) -> [temperature, fan]; lower is better
        temp, fan = wolf[:, 0], wolf[:, 1]
        energy = (fan ** 1.5) * 0.8 + np.abs(current_temp - temp) * (1 + 0.1 * occupancy)
        penalty = np.where((temp < comfort_lo) | (temp > comfort_hi),
                           np.minimum(np.abs(temp - comfort_lo),
                                      np.abs(temp - comfort_hi)) * 5, 0)
        return float((energy + penalty * (occupancy > 0)).sum())

    lo = np.array([min_temp, min_fan])
    hi = np.array([max_temp, max_fan])

    # Initialize wolf population
    wolves = lo + rng.random((total_wolves, n_rooms, 2)) * (hi - lo)

    for it in range(1, max_iterations + 1):
        scores = np.array([fitness(w) for w in wolves])
        order = np.argsort(scores)  # sort ascending
        wolves, scores = wolves[order], scores[order]
        alpha, beta, delta = wolves[0].copy(), wolves[1].copy(), wolves[2].copy()

        a = 2 - 2 * it / max_iterations
        for i in range(3, total_wolves):  # update omega wolves
            new_pos = np.zeros_like(wolves[i])
            for leader in (alpha, beta, delta):
                A = 2 * a * rng.random(wolves[i].shape) - a
                C = 2 * rng.random(wolves[i].shape)
                D = np.abs(C * leader - wolves[i])
                new_pos += leader - A * D
            wolves[i] = np.clip(new_pos / 3, lo, hi)  # handle boundaries

        if it == 1 or it % 10 == 0 or it == max_iterations:
            print(f"Iteration {it:>3} | Best fitness (alpha): {scores[0]:.4f}")

    scores = np.array([fitness(w) for w in wolves])
    best = wolves[scores.argmin()]

    print("\nBuilding energy optimization completed")
    print(f"Best configuration: Alpha wolf   Best fitness: {scores.min():.4f}\n")
    for room, (temp, fan) in enumerate(best, start=1):
        print(f"Room {room:>2} -> Target Temp: {temp:.2f}°C | Fan Speed: {fan:.2f}")


if __name__ == "__main__":
    grey_wolf_building()