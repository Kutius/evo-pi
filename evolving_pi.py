import json
import math
import random
from dataclasses import dataclass
from typing import List, Optional, Tuple


@dataclass
class Individual:
    coefficients: List[float]
    fitness: float = 0.0
    generation: int = 0
    id: str = ""

    def __post_init__(self):
        if not self.id:
            self.id = f"ind_{random.randint(100000, 999999)}"

    def copy(self) -> "Individual":
        return Individual(
            coefficients=self.coefficients.copy(),
            fitness=self.fitness,
            generation=self.generation,
            id=self.id,
        )


class EvolvingPI:
    def __init__(
        self,
        population_size: int = 50,
        num_coefficients: int = 10,
        elite_ratio: float = 0.1,
        mutation_rate: float = 0.15,
        crossover_rate: float = 0.8,
        target_precision: float = 1e-10,
        max_generations: int = 1000,
    ):
        self.population_size = population_size
        self.num_coefficients = num_coefficients
        self.elite_ratio = elite_ratio
        self.mutation_rate = mutation_rate
        self.crossover_rate = crossover_rate
        self.target_precision = target_precision
        self.max_generations = max_generations

        self.population: List[Individual] = []
        self.generation = 0
        self.best_individual: Optional[Individual] = None
        self.history: List[dict] = []
        self.true_pi = math.pi

    def compile_parameters(self, individual: Individual) -> float:
        coefficients = individual.coefficients
        n = len(coefficients)
        result = 0.0
        result += coefficients[0] if n > 0 else 0
        if n > 1:
            result += coefficients[1] * 0.5
        for i in range(2, min(n, 6)):
            result += coefficients[i] * (0.1 ** (i - 1))
        if n > 6:
            result += coefficients[6] * math.sin(1.0) + coefficients[7] * math.cos(1.0)
        if n > 8:
            result += (
                coefficients[8] * math.sin(2.0) * 0.1
                + coefficients[9] * math.cos(2.0) * 0.1
            )
        result = abs(result)
        return result

    def calculate_fitness(self, individual: Individual) -> float:
        computed_pi = self.compile_parameters(individual)
        relative_error = abs(computed_pi - self.true_pi) / self.true_pi
        if relative_error == 0:
            fitness = 20.0
        else:
            fitness = -math.log10(relative_error)

        individual.fitness = fitness
        return fitness

    def initialize_population(self) -> List[Individual]:
        population = []
        known_approximations = [
            [3.0] + [0.0] * (self.num_coefficients - 1),
            [3.14159] + [0.0] * (self.num_coefficients - 1),
            [2.0, 1.0, 0.1, 0.05, 0.01] + [0.0] * (self.num_coefficients - 5),
        ]

        for approx in known_approximations:
            individual = Individual(
                coefficients=approx[: self.num_coefficients].copy(), generation=0
            )
            self.calculate_fitness(individual)
            population.append(individual)

        for _ in range(self.population_size - len(known_approximations)):
            coefficients = [
                random.uniform(0, 4)
                if i == 0
                else random.uniform(-1, 1)
                if i < 6
                else random.uniform(-0.5, 0.5)
                for i in range(self.num_coefficients)
            ]

            individual = Individual(coefficients=coefficients, generation=0)
            self.calculate_fitness(individual)
            population.append(individual)

        return population

    def selection(self, population: List[Individual]) -> List[Individual]:
        selected = []
        tournament_size = 3

        for _ in range(len(population)):
            tournament = random.sample(
                population, min(tournament_size, len(population))
            )
            winner = max(tournament, key=lambda x: x.fitness)
            selected.append(winner)

        return selected

    def crossover(
        self, parent1: Individual, parent2: Individual
    ) -> Tuple[Individual, Individual]:
        if random.random() > self.crossover_rate:
            return parent1, parent2
        child1_coeffs = []
        child2_coeffs = []

        for c1, c2 in zip(parent1.coefficients, parent2.coefficients):
            if random.random() < 0.5:
                child1_coeffs.append(c1)
                child2_coeffs.append(c2)
            else:
                child1_coeffs.append(c2)
                child2_coeffs.append(c1)

        child1 = Individual(coefficients=child1_coeffs, generation=self.generation)
        child2 = Individual(coefficients=child2_coeffs, generation=self.generation)

        return child1, child2

    def mutate(self, individual: Individual) -> Individual:
        mutated_coeffs = []

        for i, coeff in enumerate(individual.coefficients):
            if random.random() < self.mutation_rate:
                if i == 0:
                    mutation_strength = 0.5
                elif i < 6:
                    mutation_strength = 0.2
                else:
                    mutation_strength = 0.1
                mutated = coeff + random.gauss(0, mutation_strength)
                mutated_coeffs.append(mutated)
            else:
                mutated_coeffs.append(coeff)

        individual.coefficients = mutated_coeffs
        return individual

    def evolve(self) -> Optional[Individual]:
        self.population = self.initialize_population()
        self.generation = 0
        self.record_history()
        for gen in range(1, self.max_generations + 1):
            self.generation = gen
            for ind in self.population:
                self.calculate_fitness(ind)
            current_best = max(self.population, key=lambda x: x.fitness)

            if (
                self.best_individual is None
                or current_best.fitness > self.best_individual.fitness
            ):
                self.best_individual = current_best

            computed_pi = self.compile_parameters(current_best)
            error = abs(computed_pi - self.true_pi)

            print(
                f"Gen {gen:4d} | "
                f"Best π ≈ {computed_pi:12.10f} | "
                f"Error: {error:.2e} | "
                f"Precision: {current_best.fitness:.2f} digits"
            )

            if error < self.target_precision:
                print(f"\n✓ 达到目标精度 {self.target_precision}!")
                break
            selected = self.selection(self.population)
            num_elites = int(self.population_size * self.elite_ratio)
            sorted_pop = sorted(self.population, key=lambda x: x.fitness, reverse=True)
            new_population = [ind.copy() for ind in sorted_pop[:num_elites]]
            while len(new_population) < self.population_size:
                parent1, parent2 = random.sample(selected, 2)
                child1, child2 = self.crossover(parent1, parent2)
                child1 = self.mutate(child1)
                child2 = self.mutate(child2)

                new_population.append(child1)
                if len(new_population) < self.population_size:
                    new_population.append(child2)

            self.population = new_population
            self.record_history()

        return self.best_individual

    def record_history(self):
        if self.population:
            best = max(self.population, key=lambda x: x.fitness)
            avg_fitness = sum(ind.fitness for ind in self.population) / len(
                self.population
            )

            self.history.append(
                {
                    "generation": self.generation,
                    "best_fitness": best.fitness,
                    "avg_fitness": avg_fitness,
                    "best_pi": self.compile_parameters(best),
                    "best_coefficients": best.coefficients.copy(),
                }
            )

    def save_results(self, filename: str = "evolution_results.json"):
        if self.best_individual is None:
            print("警告：没有进化结果可保存")
            return

        computed_pi = self.compile_parameters(self.best_individual)

        results = {
            "parameters": {
                "population_size": self.population_size,
                "num_coefficients": self.num_coefficients,
                "elite_ratio": self.elite_ratio,
                "mutation_rate": self.mutation_rate,
                "crossover_rate": self.crossover_rate,
                "target_precision": self.target_precision,
                "max_generations": self.max_generations,
            },
            "final_result": {
                "computed_pi": computed_pi,
                "true_pi": self.true_pi,
                "absolute_error": abs(computed_pi - self.true_pi),
                "relative_error": abs(computed_pi - self.true_pi) / self.true_pi,
                "precision_digits": self.best_individual.fitness,
                "coefficients": self.best_individual.coefficients,
                "generations": self.generation,
            },
            "history": self.history,
        }

        with open(filename, "w") as f:
            json.dump(results, f, indent=2)

        print(f"\n结果已保存到 {filename}")


def demonstrate_convergence():
    print("=" * 60)
    print("自我进化的圆周率计算器")
    print("目标：通过遗传算法进化出更高精度的π近似值")
    print("=" * 60)

    evo = EvolvingPI(
        population_size=50,
        num_coefficients=10,
        elite_ratio=0.1,
        mutation_rate=0.15,
        crossover_rate=0.8,
        target_precision=1e-6,
        max_generations=500,
    )

    print(f"\n真实 π 值: {math.pi:.15f}")
    print(f"目标精度: {evo.target_precision}")
    print(f"种群大小: {evo.population_size}")
    print(f"最大迭代: {evo.max_generations}")
    print("-" * 60)
    best = evo.evolve()

    if best is None:
        print("进化失败！")
        return evo

    print("\n" + "=" * 60)
    print("进化完成!")
    print("=" * 60)

    computed_pi = evo.compile_parameters(best)
    print(f"\n最终结果:")
    print(f"  计算的 π ≈ {computed_pi:.15f}")
    print(f"  真实 π     = {math.pi:.15f}")
    print(f"  绝对误差   = {abs(computed_pi - math.pi):.2e}")
    print(f"  相对误差   = {abs(computed_pi - math.pi) / math.pi:.2e}")
    print(f"  十进制精度 = {best.fitness:.2f} 位")
    print(f"  进化代数   = {evo.generation}")

    print(f"\n最优系数: {best.coefficients}")

    evo.save_results()

    return evo


if __name__ == "__main__":
    demonstrate_convergence()
