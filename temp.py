from SetCoveringProblemCreator import *
import numpy as np
import random
import matplotlib.pyplot as plt
import time


# Hyperparameters
population_size = 100
generations = 100
mutate_prob = 0.01
elitism_rate = 0.06
sideways_moves_threshold = 1000
num_crossovers = 2

# Main execution
def main():
    scp = SetCoveringProblemCreator()
    universe_size = 100
    universe = set(range(1, universe_size + 1))

    # Evaluate performance for different culling rates
    culling_rates = [0.0, 0.2, 0.4, 0.6, 0.8]
    subset_size = 250

    average_fitness_values = []

    for culling_rate in culling_rates:
        print(f"Running SCP instance with culling rate {culling_rate}...")
        start_time = time.time()

        subsets = scp.Create(usize=universe_size, totalSets=subset_size)

        # Get the best fitness and the corresponding solution
        avg_fitness, _, _ = genetic_algorithm(subsets, universe, culling_rate)
        time_taken = time.time() - start_time

        average_fitness_values.append(avg_fitness)
        
        print(f"Culling Rate: {culling_rate}, Average Fitness: {avg_fitness}")
        print(f"Time taken : {time_taken:.2f} seconds\n")

    # Plotting the variation of average fitness value across culling rates
    plot_fitness_vs_culling_rate(culling_rates, average_fitness_values)

def plot_fitness_vs_culling_rate(culling_rates, average_fitness_values):
    plt.figure(figsize=(10, 5))
    plt.plot(culling_rates, average_fitness_values, marker='o', linestyle='-', color='b', label='Average Fitness vs Culling Rate')

    plt.xlabel('Culling Rate')
    plt.ylabel('Average Fitness')
    plt.title('Variation of Average Fitness Value Across Varying Culling Rates')
    plt.grid(True)
    plt.legend()
    plt.show()

# Create initial population
def create_population(m, population_size):
    return [np.random.randint(2, size=m) for _ in range(population_size)]

def calculate_fitness(individual, subsets, universe, alpha=1, beta=0.01):
    covered = set()
    num_subsets_used = 0
    for i, include in enumerate(individual):
        if include:
            for element in subsets[i]:
                covered.add(element)
            num_subsets_used += 1

    return alpha*len(covered) - beta*num_subsets_used

# Select parents based on fitness
def select_random_parents(population, fitness_scores):
    total_fitness = sum(fitness_scores)
    if total_fitness == 0:
        selection_probs = [1 / len(population)] * len(population)
    else:
        selection_probs = [score / total_fitness for score in fitness_scores]

    population_array = np.array(population)
    parent_indices = np.random.choice(len(population_array), size=2, p=selection_probs)
    return population[parent_indices[0]], population[parent_indices[1]]

# Perform k-point crossover
def k_points_crossover_reproduce(parent1, parent2, k=2):
    points = sorted(random.sample(range(1, len(parent1)), k))
    child = np.copy(parent1)
    
    for i in range(len(points)-1):
        if i % 2 == 1:
            child[points[i]:points[i+1]] = parent2[points[i]:points[i+1]]
    
    return child

# Mutation
def mutate(child, mutate_prob):
    for i in range(len(child)):
        if random.random() < mutate_prob:
            child[i] = 1 - child[i]

# Genetic algorithm
def genetic_algorithm(subsets, universe, culling_rate):
    start_time = time.time()
    
    m = len(subsets)
    population = create_population(m, population_size)
    best_fitness = -np.inf
    best_solution = None
    fitness_history = []
    no_improvement_generations = 0
    
    for gen in range(generations):
        fitness_scores = [calculate_fitness(ind, subsets, universe) for ind in population]
        fitness_history.append(np.mean(fitness_scores))  # Track average fitness for this generation
        
        # Elitism
        elite_count = int(elitism_rate * population_size)
        elites = [population[i] for i in np.argsort(fitness_scores)[-elite_count:]]
        
        # Select parents and generate new offspring
        new_population = elites.copy()
        
        while len(new_population) < population_size:
            parent1, parent2 = select_random_parents(population, fitness_scores)
            child = k_points_crossover_reproduce(parent1, parent2)
            mutate(child, mutate_prob)
            new_population.append(child)
        
        # Update population and track best fitness
        population = new_population
        current_best_fitness = np.max(fitness_scores)
        current_best_solution = population[np.argmax(fitness_scores)]  # Get the best individual
        
        if current_best_fitness > best_fitness:
            best_fitness = current_best_fitness
            best_solution = current_best_solution
            no_improvement_generations = 0
        else:
            no_improvement_generations += 1
        
        if no_improvement_generations >= sideways_moves_threshold or time.time() - start_time > 45:
            break

    avg_fitness = np.mean(fitness_history)  # Calculate the average fitness across generations
    return avg_fitness, best_solution, fitness_history

if __name__ == '__main__':
    main()
