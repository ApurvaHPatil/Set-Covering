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
# culling_rate = 0.6
num_crossovers = 2

# Main execution
def main():
    scp = SetCoveringProblemCreator()
    universe_size = 100
    universe = set(range(1, universe_size + 1))

    # Evaluate performance for different collection sizes
    subset_sizes = [50, 150, 250, 350]
    
    mean_fitness_values = []
    std_dev_fitness_values = []
    best_fitness_per_generation = []

    for subset_size in subset_sizes:
        best_fitness_values = []
        best_overall_solution = None
        best_overall_fitness = -np.inf
        best_overall_time = 0

        best_fitness_gen_list = []  # To store best fitness per generation for each subset size
        
        for i in range(10):  # Run 10 SCPs
            # print(f"Running SCP instance {i+1} with {subset_size} subsets...")
            start_time = time.time()

            subsets = scp.Create(usize=universe_size, totalSets=subset_size)

            # Get the best fitness and the corresponding solution
            best_fitness, best_solution, fitness_per_generation = genetic_algorithm(subsets, universe)
            time_taken = time.time() - start_time

            # Track the best solution across all iterations
            if best_fitness > best_overall_fitness:
                best_overall_fitness = best_fitness
                best_overall_solution = best_solution
                best_overall_time = time_taken

            best_fitness_values.append(best_fitness)
            best_fitness_gen_list.append(fitness_per_generation)  # Save fitness per generation

            # Check if time exceeds 45 seconds
            if time_taken > 45:
                print("Termination due to time limit of 45 seconds.")
                break

        # Once all iterations are complete, print the best solution
        covered_subsets = sum(best_overall_solution)
        print(f"\nRoll no : 2021A7PS2068G")
        print(f"Number of subsets in scp_test.json file : {subset_size}")
        print(f"Solution :")
        for i, subset in enumerate(best_overall_solution):
            print(f"{i}:{subset}", end=", ")
        print(f"\nFitness value of best state : {best_overall_fitness}")
        print(f"Minimum number of subsets that can cover the Universe-set : {covered_subsets}")
        print(f"Time taken : {best_overall_time:.2f} seconds\n")

        # Calculate and store mean and std deviation for plotting
        mean_fitness_values.append(np.mean(best_fitness_values))
        std_dev_fitness_values.append(np.std(best_fitness_values))

        # For each subset size, compute the best fitness for every generation across iterations
        avg_fitness_per_generation = np.mean(best_fitness_gen_list, axis=0)
        best_fitness_per_generation.append(avg_fitness_per_generation)

        # Display mean and standard deviation for this subset size
        print(f"Subset Size: {subset_size}, Mean Fitness: {np.mean(best_fitness_values)}, Std Dev: {np.std(best_fitness_values)}")
        print("=" * 150)

    
    
# Create initial population
def create_population(m, population_size):
    return [np.random.randint(2, size=m) for _ in range(population_size)]


def calculate_fitness(individual, subsets, universe , alpha = 1 , beta = 0.01):
    covered = set()
    num_subsets_used = 0
    for i, include in enumerate(individual):
        if include:
            for element in subsets[i]:
                covered.add(element)
            num_subsets_used += 1 
   
    return alpha*len(covered)-beta*num_subsets_used  



# Select parents based on fitness
def select_random_parents(population, fitness_scores):
    total_fitness = sum(fitness_scores)
    # Normalize fitness scores to create selection probabilities
    if total_fitness == 0:
        selection_probs = [1 / len(population)] * len(population)  # Uniform probability if all fitnesses are 0
    else:
        selection_probs = [score / total_fitness for score in fitness_scores]
    
    # Ensure population and selection_probs are 1-dimensional and matching in length
    population_array = np.array(population)
    
    # Randomly select two parents based on probabilities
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



# Uniform crossover
def uniform_crossover_reproduce(parent1, parent2):
    return np.array([parent1[i] if random.random() < 0.5 else parent2[i] for i in range(len(parent1))])

# Mutation
def mutate(child, mutate_prob):
    for i in range(len(child)):
        if random.random() < mutate_prob:
            child[i] = 1 - child[i]

# Genetic algorithm
def genetic_algorithm(subsets, universe):
    start_time = time.time()
    
    # Create initial population
    m = len(subsets)
    population = create_population(m, population_size)
    best_fitness = -np.inf
    best_solution = None  # Track the best solution (individual)
    fitness_history = []  # Keep track of fitness over generations
    no_improvement_generations = 0
    
    for gen in range(generations):
        fitness_scores = [calculate_fitness(ind, subsets, universe) for ind in population]
        fitness_history.append(max(fitness_scores))  # Track best fitness for this generation
        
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
        current_best_fitness = max(fitness_scores)
        current_best_solution = population[np.argmax(fitness_scores)]  # Get the best individual
        
        if current_best_fitness > best_fitness:
            best_fitness = current_best_fitness
            best_solution = current_best_solution  # Update the best solution
            no_improvement_generations = 0
        else:
            no_improvement_generations += 1
        
        # Check termination conditions
        if no_improvement_generations >= sideways_moves_threshold or time.time() - start_time > 45:
            break

    return best_fitness, best_solution, fitness_history  # Return fitness history as well



if __name__ == '__main__':
    main()


