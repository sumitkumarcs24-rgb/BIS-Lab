import math
import random
import numpy as np
print("-----1BF24CS305(Sumit_Kumar_Mahato)-----")

def ant_colony_tsp(n_cities=25, n_ants=20, n_iterations=100, alpha=1.0, beta=3.0,
                  rho=0.5, Q=100, tau0=1.0, patience=30, seed=1):
   rng = random.Random(seed)
   cities = [(rng.uniform(0, 100), rng.uniform(0, 100)) for _ in range(n_cities)]
   dist = np.array([[math.dist(a, b) for b in cities] for a in cities])
   eta = np.where(dist > 0, 1.0 / np.where(dist > 0, dist, 1), 0.0)
   tau = np.full((n_cities, n_cities), tau0)

   best_tour, best_len, stall = None, float("inf"), 0

   for it in range(1, n_iterations + 1):
       all_tours = []
       improved = False
       for _ in range(n_ants):
           start = random.randrange(n_cities)
           tour, unvisited = [start], set(range(n_cities)) - {start}
           while unvisited:
               cur = tour[-1]
               cand = list(unvisited)
               weight = np.array([(tau[cur][j] ** alpha) * (eta[cur][j] ** beta)
                                  for j in cand])
               prob = weight / weight.sum()
               nxt = random.choices(cand, weights=prob)[0]
               tour.append(nxt)
               unvisited.remove(nxt)
           length = sum(dist[tour[i]][tour[(i + 1) % n_cities]] for i in range(n_cities))
           all_tours.append((tour, length))
           if length < best_len:
               best_len, best_tour, improved = length, tour[:], True

       stall = 0 if improved else stall + 1
       tau *= (1 - rho)  # evaporation
       for tour, length in all_tours:  # deposit pheromone
           for i in range(n_cities):
               a, b = tour[i], tour[(i + 1) % n_cities]
               tau[a][b] += Q / length
               tau[b][a] += Q / length
       if stall >= patience:
           print(f"Converged at iteration {it}")
           break

   print("Best tour  :", best_tour)
   print(f"Best length: {best_len:.2f}")
   return best_tour, best_len

if __name__ == "__main__":
   ant_colony_tsp()
