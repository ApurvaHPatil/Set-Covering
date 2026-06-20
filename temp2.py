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
culling_rate = 0.6
num_crossovers = 2
num_crossovers_list = [1, 5, 10, 15, 20]  # Different crossover points to test

# Main execution
# def main():
#     scp = SetCoveringProblemCreator()
#     universe_size = 100
#     universe = set(range(1, universe_size + 1))

#     # Evaluate performance for different collection sizes
#     subset_sizes = [50, 150, 250, 350]
    
#     mean_fitness_values = []
#     std_dev_fitness_values = []
#     best_fitness_per_generation = []

#     for subset_size in subset_sizes:
#         best_fitness_values = []
#         best_overall_solution = None
#         best_overall_fitness = -np.inf
#         best_overall_time = 0

#         best_fitness_gen_list = []  # To store best fitness per generation for each subset size
        
#         for i in range(10):  # Run 10 SCPs
#             print(f"Running SCP instance {i+1} with {subset_size} subsets...")
#             start_time = time.time()

#             subsets = scp.Create(usize=universe_size, totalSets=subset_size)

#             # Get the best fitness and the corresponding solution
#             best_fitness, best_solution, fitness_per_generation = genetic_algorithm(subsets, universe)
#             time_taken = time.time() - start_time

#             # Track the best solution across all iterations
#             if best_fitness > best_overall_fitness:
#                 best_overall_fitness = best_fitness
#                 best_overall_solution = best_solution
#                 best_overall_time = time_taken

#             best_fitness_values.append(best_fitness)
#             best_fitness_gen_list.append(fitness_per_generation)  # Save fitness per generation

#             # Check if time exceeds 45 seconds
#             if time_taken > 45:
#                 print("Termination due to time limit of 45 seconds.")
#                 break

#         # Once all iterations are complete, print the best solution
#         covered_subsets = sum(best_overall_solution)

#         print(f"\nNumber of subsets in scp_test.json file : {subset_size}")
#         print(f"Solution :")
#         for i, subset in enumerate(best_overall_solution):
#             print(f"{i}:{subset}", end=", ")
#         print(f"\nFitness value of best state : {best_overall_fitness}")
#         print(f"Minimum number of subsets that can cover the Universe-set : {covered_subsets}")
#         print(f"Time taken : {best_overall_time:.2f} seconds\n")

#         # Calculate and store mean and std deviation for plotting
#         mean_fitness_values.append(np.mean(best_fitness_values))
#         std_dev_fitness_values.append(np.std(best_fitness_values))

#         # For each subset size, compute the best fitness for every generation across iterations
#         avg_fitness_per_generation = np.mean(best_fitness_gen_list, axis=0)
#         best_fitness_per_generation.append(avg_fitness_per_generation)

#         # Display mean and standard deviation for this subset size
#         print(f"Subset Size: {subset_size}, Mean Fitness: {np.mean(best_fitness_values)}, Std Dev: {np.std(best_fitness_values)}")
#         print("=" * 150)

#     # Plotting graphs after all the experiments
#     plot_fitness_mean_std(subset_sizes, mean_fitness_values, std_dev_fitness_values)
#     plot_best_fitness_generations(subset_sizes, best_fitness_per_generation)
    
    
mutation_probs = [0.01, 0.05, 0.1, 0.15, 0.2]  # Different mutation probabilities to test

def main():
    scp = SetCoveringProblemCreator()
    universe_size = 100
    universe = set(range(1, universe_size + 1))
    
    # Evaluate performance for different subset sizes
    subset_sizes = [50, 150, 250, 350]

    avg_fitness_for_mutation_prob = {mp: [] for mp in mutation_probs}

    for subset_size in subset_sizes:
        print(f"Running SCP instances for subset size {subset_size}...")
        
        for mutate_prob in mutation_probs:
            avg_fitness_values = []
            
            for k in num_crossovers_list:
                print(f"Running SCP instance with {subset_size} subsets, k={k}, mutation probability={mutate_prob}...")
                start_time = time.time()

                subsets = scp.Create(usize=universe_size, totalSets=subset_size)
                best_fitness, _, _ = genetic_algorithm(subsets, universe, k, mutate_prob)
                time_taken = time.time() - start_time

                avg_fitness_values.append(best_fitness)

                # Check if time exceeds 45 seconds
                if time_taken > 45:
                    print("Termination due to time limit of 45 seconds.")
                    break

            # Calculate and store the average fitness for this mutation probability
            avg_fitness_for_mutation_prob[mutate_prob].append(np.mean(avg_fitness_values))

            # Display average fitness for this mutation probability
            print(f"Subset Size: {subset_size}, Mutation Probability: {mutate_prob}, Average Fitness: {np.mean(avg_fitness_values)}")
            print("=" * 150)

    # Plotting average fitness value against mutation probability
    plot_avg_fitness_vs_mutation_prob(subset_sizes, avg_fitness_for_mutation_prob)

def plot_avg_fitness_vs_mutation_prob(subset_sizes, avg_fitness_for_mutation_prob):
    plt.figure(figsize=(12, 6))
    
    for mutate_prob in mutation_probs:
        plt.plot(subset_sizes, avg_fitness_for_mutation_prob[mutate_prob], linestyle=':', marker='o', label=f'Mutation Prob={mutate_prob}')

    plt.xlabel('Subset Sizes')
    plt.ylabel('Average Fitness Value')
    plt.title('Variation of Average Fitness Value vs. Mutation Probability')
    plt.grid(True)
    plt.legend()
    plt.show()



def plot_avg_fitness_vs_mutation_prob(subset_sizes, avg_fitness_for_mutation_prob):
    plt.figure(figsize=(12, 6))
    
    for mutate_prob in mutation_probs:
        plt.plot(subset_sizes, avg_fitness_for_mutation_prob[mutate_prob], linestyle=':', marker='o', label=f'Mutation Prob={mutate_prob}')

    plt.xlabel('Subset Sizes')
    plt.ylabel('Average Fitness Value')
    plt.title('Variation of Average Fitness Value vs. Mutation Probability')
    plt.grid(True)
    plt.legend()
    plt.show()
    
def genetic_algorithm(subsets, universe, k, mutate_prob):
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
            child = k_points_crossover_reproduce(parent1, parent2, k)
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

    return best_fitness, best_solution, fitness_history


    
    

def plot_fitness_mean_std(subset_sizes, mean_fitness, std_dev_fitness):
    plt.figure(figsize=(10, 5))
    plt.errorbar(subset_sizes, mean_fitness, yerr=std_dev_fitness, fmt='-o', capsize=5, label='Fitness Mean ± Std Dev')
    plt.xlabel('Subset Sizes')
    plt.ylabel('Mean Fitness')
    plt.title('Mean and Standard Deviation of Fitness for Different Subset Sizes')
    plt.grid(True)
    plt.legend()
    plt.show()

def plot_best_fitness_generations(subset_sizes, best_fitness_per_generation):
    plt.figure(figsize=(10, 5))
    for i, subset_size in enumerate(subset_sizes):
        plt.plot(best_fitness_per_generation[i], label=f'Subset Size {subset_size}')
    plt.xlabel('Generations')
    plt.ylabel('Best Fitness Score')
    plt.title('Best Fitness Score Over 100 Generations')
    plt.grid(True)
    plt.legend()
    plt.show()

        
        

# Create initial population
def create_population(m, population_size):
    return [np.random.randint(2, size=m) for _ in range(population_size)]

# # Calculate the fitness of an individual
# def calculate_fitness(individual, subsets, universe_size):
#     selected_subsets = [subsets[i] for i in range(len(individual)) if individual[i] == 1]
#     covered_elements = set().union(*selected_subsets)  # Elements covered by selected subsets
#     uncovered_elements = universe_size - len(covered_elements)  # Elements still uncovered
    
#     # Fitness function: the more elements covered with fewer subsets, the better
#     if uncovered_elements > 0:
#         return 0  # If not all elements are covered, this is an invalid solution (fitness = 0)
#     else:
#         return universe_size / (1 + len(selected_subsets))  # Prefer fewer subsets
    

def calculate_fitness(individual, subsets, universe , alpha = 1 , beta = 0.01):
    covered = set()
    num_subsets_used = 0
    for i, include in enumerate(individual):
        # if include:
        #     covered.update(subsets[i])
        #     num_subsets_used += 1
        if include:
            for element in subsets[i]:
                covered.add(element)
            num_subsets_used += 1
    
    # coverage = len(covered) / len(universe)
    # return 100*(coverage - (num_subsets_used / len(subsets)))  # Penalize using too many subsets
   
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
# def genetic_algorithm(subsets, universe_size):
#     start_time = time.time()
    
#     # Create initial population
#     m = len(subsets)
#     population = create_population(m, population_size)
#     best_fitness = -np.inf
#     no_improvement_generations = 0
    
#     for gen in range(generations):
#         fitness_scores = [calculate_fitness(ind, subsets, universe_size) for ind in population]
        
#         # Elitism
#         elite_count = int(elitism_rate * population_size)
#         elites = [population[i] for i in np.argsort(fitness_scores)[-elite_count:]]
        
#         # Select parents and generate new offspring
#         new_population = elites.copy()
        
#         while len(new_population) < population_size:
#             parent1, parent2 = select_random_parents(population, fitness_scores)
#             child = k_points_crossover_reproduce(parent1, parent2)
#             mutate(child, mutate_prob)
#             new_population.append(child)
        
#         # Update population and track best fitness
#         population = new_population
#         current_best_fitness = max(fitness_scores)
        
#         if current_best_fitness > best_fitness:
#             best_fitness = current_best_fitness
#             no_improvement_generations = 0
#         else:
#             no_improvement_generations += 1
        
#         if no_improvement_generations >= sideways_moves_threshold or time.time() - start_time > 45:
#             break

#     return best_fitness


# def genetic_algorithm(subsets, universe_size):
#     start_time = time.time()
    
#     # Create initial population
#     m = len(subsets)
#     population = create_population(m, population_size)
#     best_fitness = -np.inf
#     best_solution = None  # Track the best solution (individual)
#     no_improvement_generations = 0
    
#     for gen in range(generations):
#         fitness_scores = [calculate_fitness(ind, subsets, universe_size) for ind in population]
        
#         # Elitism
#         elite_count = int(elitism_rate * population_size)
#         elites = [population[i] for i in np.argsort(fitness_scores)[-elite_count:]]
        
#         # Select parents and generate new offspring
#         new_population = elites.copy()
        
#         while len(new_population) < population_size:
#             parent1, parent2 = select_random_parents(population, fitness_scores)
#             child = k_points_crossover_reproduce(parent1, parent2)
#             mutate(child, mutate_prob)
#             new_population.append(child)
        
#         # Update population and track best fitness
#         population = new_population
#         current_best_fitness = max(fitness_scores)
#         current_best_solution = population[np.argmax(fitness_scores)]  # Get the best individual
        
#         if current_best_fitness > best_fitness:
#             best_fitness = current_best_fitness
#             best_solution = current_best_solution  # Update the best solution
#             no_improvement_generations = 0
#         else:
#             no_improvement_generations += 1
        
#         # Check termination conditions
#         if no_improvement_generations >= sideways_moves_threshold or time.time() - start_time > 45:
#             break

#     return best_fitness, best_solution  # Return both the best fitness and the best solution (individual)


# def genetic_algorithm(subsets, universe_size):
#     start_time = time.time()
    
#     # Create initial population
#     m = len(subsets)
#     population = create_population(m, population_size)
#     best_fitness = -np.inf
#     best_solution = None  # Track the best solution (individual)
#     no_improvement_generations = 0
    
#     fitness_history = []  # To track the best fitness value for each generation
    
#     for gen in range(generations):
#         fitness_scores = [calculate_fitness(ind, subsets, universe_size) for ind in population]
        
#         # Elitism
#         elite_count = int(elitism_rate * population_size)
#         elites = [population[i] for i in np.argsort(fitness_scores)[-elite_count:]]
        
#         # Select parents and generate new offspring
#         new_population = elites.copy()
        
#         while len(new_population) < population_size:
#             parent1, parent2 = select_random_parents(population, fitness_scores)
#             child = k_points_crossover_reproduce(parent1, parent2)
#             mutate(child, mutate_prob)
#             new_population.append(child)
        
#         # Update population and track best fitness
#         population = new_population
#         current_best_fitness = max(fitness_scores)
#         current_best_solution = population[np.argmax(fitness_scores)]  # Get the best individual
        
#         # Append the best fitness for this generation to fitness history
#         fitness_history.append(current_best_fitness)
        
#         if current_best_fitness > best_fitness:
#             best_fitness = current_best_fitness
#             best_solution = current_best_solution  # Update the best solution
#             no_improvement_generations = 0
#         else:
#             no_improvement_generations += 1
        
#         # Check termination conditions
#         if no_improvement_generations >= sideways_moves_threshold or time.time() - start_time > 45:
#             break

#     return best_fitness, best_solution, fitness_history  # Return the best fitness, best solution, and fitness history

# def genetic_algorithm(subsets, universe):
#     start_time = time.time()
    
#     # Create initial population
#     m = len(subsets)
#     population = create_population(m, population_size)
#     best_fitness = -np.inf
#     best_solution = None  # Track the best solution (individual)
#     fitness_history = []  # Keep track of fitness over generations
#     no_improvement_generations = 0
    
#     for gen in range(generations):
#         fitness_scores = [calculate_fitness(ind, subsets, universe) for ind in population]
#         fitness_history.append(max(fitness_scores))  # Track best fitness for this generation
        
#         # Elitism
#         elite_count = int(elitism_rate * population_size)
#         elites = [population[i] for i in np.argsort(fitness_scores)[-elite_count:]]
        
#         # Select parents and generate new offspring
#         new_population = elites.copy()
        
#         while len(new_population) < population_size:
#             parent1, parent2 = select_random_parents(population, fitness_scores)
#             child = k_points_crossover_reproduce(parent1, parent2)
#             mutate(child, mutate_prob)
#             new_population.append(child)
        
#         # Update population and track best fitness
#         population = new_population
#         current_best_fitness = max(fitness_scores)
#         current_best_solution = population[np.argmax(fitness_scores)]  # Get the best individual
        
#         if current_best_fitness > best_fitness:
#             best_fitness = current_best_fitness
#             best_solution = current_best_solution  # Update the best solution
#             no_improvement_generations = 0
#         else:
#             no_improvement_generations += 1
        
#         # Check termination conditions
#         if no_improvement_generations >= sideways_moves_threshold or time.time() - start_time > 45:
#             break

#     return best_fitness, best_solution, fitness_history  # Return fitness history as well






if __name__ == '__main__':
    main()


